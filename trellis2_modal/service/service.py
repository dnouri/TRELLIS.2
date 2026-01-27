"""
Modal service for TRELLIS.2 3D generation.

This module defines the Modal classes for 3D generation:
- HealthCheckService: CPU-only health endpoint (no GPU needed)
- TRELLIS2Service: GPU-accelerated generation endpoints

Usage:
    modal run -m trellis2_modal.service.service              # Test health check
    modal deploy -m trellis2_modal.service.service           # Deploy with snapshots

Endpoints:
    GET  /health       - Health check (no auth, CPU-only, no GPU allocation)
    POST /generate     - Image → 3D state + video (Modal Proxy Auth required)
    POST /extract_glb  - State → GLB mesh (Modal Proxy Auth required)

Authentication:
    POST endpoints use Modal Proxy Auth Tokens. Clients must provide:
    - Modal-Key: <your-key>
    - Modal-Secret: <your-secret>
    Create tokens in the Modal dashboard.

Scaling:
    max_containers=1 limits GPU container count to prevent quota exhaustion.
    Retry policy handles transient OOM failures with exponential backoff.
"""

from __future__ import annotations

import base64
import logging
import secrets
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

# Note: torch and trellis2_modal.client.compression are imported inside methods
# because they may not be available during Modal image builds or in test environments.

import modal
from fastapi import Request

from .auth import mask_api_key  # Only needed for logging
from .config import (
    DEFAULT_DECIMATION_TARGET,
    DEFAULT_PIPELINE_TYPE,
    DEFAULT_REMESH,
    DEFAULT_REMESH_BAND,
    DEFAULT_REMESH_PROJECT,
    DEFAULT_SEED,
    DEFAULT_SHAPE_SLAT_GUIDANCE_STRENGTH,
    DEFAULT_SHAPE_SLAT_SAMPLING_STEPS,
    DEFAULT_SS_GUIDANCE_STRENGTH,
    DEFAULT_SS_SAMPLING_STEPS,
    DEFAULT_TEX_SLAT_GUIDANCE_STRENGTH,
    DEFAULT_TEX_SLAT_SAMPLING_STEPS,
    DEFAULT_TEXTURE_SIZE,
    GPU_MEMORY_SNAPSHOT,
    GPU_TYPE,
    HF_CACHE_PATH,
    MAX_IMAGE_DIMENSION,
    MAX_IMAGE_PAYLOAD_SIZE,
)
from .generator import TRELLIS2Generator
from .image import app, hf_cache_volume, hf_secret, trellis2_image

logger = logging.getLogger(__name__)

# Valid pipeline types
VALID_PIPELINE_TYPES = frozenset({"512", "1024", "1024_cascade", "1536_cascade"})

# Valid texture sizes
VALID_TEXTURE_SIZES = frozenset({512, 1024, 2048, 4096})

if TYPE_CHECKING:
    from PIL import Image


def generate_request_id() -> str:
    """Generate a unique request ID for tracing."""
    return f"req_{secrets.token_hex(8)}"


class ValidationError(Exception):
    """Raised when request validation fails."""

    def __init__(self, message: str) -> None:
        self.message = message
        super().__init__(message)


@dataclass
class GPUOperationResult:
    """Result of a GPU operation, either success with value or failure with error."""

    value: Any = None
    error_code: str | None = None
    error_message: str | None = None

    @property
    def ok(self) -> bool:
        return self.error_code is None

    @staticmethod
    def success(value: Any) -> "GPUOperationResult":
        return GPUOperationResult(value=value)

    @staticmethod
    def oom(message: str) -> "GPUOperationResult":
        return GPUOperationResult(error_code="cuda_oom", error_message=message)

    @staticmethod
    def error(code: str, message: str) -> "GPUOperationResult":
        return GPUOperationResult(error_code=code, error_message=message)


def _run_gpu_operation(
    operation_name: str,
    func: callable,
    oom_message: str,
) -> GPUOperationResult:
    """
    Execute a GPU operation with proper OOM handling.

    The OOM pattern catches exceptions outside the try scope to allow
    Python to release tensor references before calling empty_cache().

    Args:
        operation_name: Name for error messages (e.g., "generation", "rendering")
        func: Callable that performs the GPU operation
        oom_message: User-friendly message for OOM errors

    Returns:
        GPUOperationResult with value on success or error details on failure
    """
    oom = False
    error = None
    result = None

    try:
        result = func()
    except Exception as e:
        # Check for CUDA OOM by class name to avoid importing torch in tests
        if type(e).__name__ == "OutOfMemoryError" and "cuda" in type(e).__module__:
            oom = True
        else:
            error = e

    # Handle errors outside try block so exception frame releases tensor references
    if oom:
        try:
            import torch
            torch.cuda.empty_cache()
        except ImportError:
            pass  # torch not available (test environment)
        return GPUOperationResult.oom(oom_message)

    if error is not None:
        logger.exception("%s failed: %s", operation_name.capitalize(), error)
        return GPUOperationResult.error(
            f"{operation_name}_error",
            f"{operation_name.capitalize()} failed: {error}",
        )

    return GPUOperationResult.success(result)


@dataclass
class GenerateParams:
    """Validated parameters for the generate endpoint."""

    image: Image.Image
    seed: int
    pipeline_type: str
    ss_sampling_steps: int
    ss_guidance_strength: float
    shape_slat_sampling_steps: int
    shape_slat_guidance_strength: float
    tex_slat_sampling_steps: int
    tex_slat_guidance_strength: float


@dataclass
class ExtractGLBParams:
    """Validated parameters for the extract_glb endpoint."""

    state: dict[str, Any]
    decimation_target: int
    texture_size: int
    remesh: bool
    remesh_band: float
    remesh_project: float


def _error_response(code: str, message: str) -> dict:
    """Create a standardized error response."""
    return {"error": {"code": code, "message": message}}


def _log_request(
    endpoint: str,
    api_key: str | None,
    duration_ms: float,
    status: str,
    error_code: str | None = None,
    request_id: str | None = None,
    extra_metrics: dict[str, Any] | None = None,
) -> None:
    """Log structured request completion."""
    log_data: dict[str, Any] = {
        "endpoint": endpoint,
        "api_key": mask_api_key(api_key),
        "duration_ms": round(duration_ms, 2),
        "status": status,
    }
    if request_id:
        log_data["request_id"] = request_id
    if error_code:
        log_data["error_code"] = error_code
    if extra_metrics:
        log_data.update(extra_metrics)

    if status == "success":
        logger.info("Request completed: %s", log_data)
    else:
        logger.warning("Request failed: %s", log_data)


def _parse_generate_request(request: dict) -> GenerateParams:
    """
    Parse and validate a generate request.

    Args:
        request: Request dict with image and optional parameters.

    Returns:
        GenerateParams with validated parameters.

    Raises:
        ValidationError: If request is invalid.
    """
    import base64
    from io import BytesIO

    from PIL import Image

    if not isinstance(request, dict):
        raise ValidationError("Request must be JSON object")

    # Required field
    image_b64 = request.get("image")
    if not image_b64:
        raise ValidationError("Missing 'image' field")

    # Check payload size
    estimated_size = len(image_b64) * 3 // 4
    if estimated_size > MAX_IMAGE_PAYLOAD_SIZE:
        raise ValidationError(
            f"Image size exceeds limit ({estimated_size // (1024 * 1024)}MB > "
            f"{MAX_IMAGE_PAYLOAD_SIZE // (1024 * 1024)}MB)"
        )

    # Parse parameters with defaults
    try:
        seed = int(request.get("seed", DEFAULT_SEED))
        pipeline_type = str(request.get("pipeline_type", DEFAULT_PIPELINE_TYPE))
        ss_sampling_steps = int(
            request.get("ss_sampling_steps", DEFAULT_SS_SAMPLING_STEPS)
        )
        ss_guidance_strength = float(
            request.get("ss_guidance_strength", DEFAULT_SS_GUIDANCE_STRENGTH)
        )
        shape_slat_sampling_steps = int(
            request.get("shape_slat_sampling_steps", DEFAULT_SHAPE_SLAT_SAMPLING_STEPS)
        )
        shape_slat_guidance_strength = float(
            request.get(
                "shape_slat_guidance_strength", DEFAULT_SHAPE_SLAT_GUIDANCE_STRENGTH
            )
        )
        tex_slat_sampling_steps = int(
            request.get("tex_slat_sampling_steps", DEFAULT_TEX_SLAT_SAMPLING_STEPS)
        )
        tex_slat_guidance_strength = float(
            request.get(
                "tex_slat_guidance_strength", DEFAULT_TEX_SLAT_GUIDANCE_STRENGTH
            )
        )
    except (TypeError, ValueError) as e:
        raise ValidationError(f"Invalid parameter: {e}") from e

    # Validate pipeline_type
    if pipeline_type not in VALID_PIPELINE_TYPES:
        raise ValidationError(
            f"Invalid pipeline_type '{pipeline_type}'. "
            f"Must be one of: {', '.join(sorted(VALID_PIPELINE_TYPES))}"
        )

    # Decode image
    try:
        image_bytes = base64.b64decode(image_b64)
        image = Image.open(BytesIO(image_bytes))
    except Exception as e:
        raise ValidationError(f"Invalid image: {e}") from e

    # Validate image dimensions
    width, height = image.size
    if width > MAX_IMAGE_DIMENSION or height > MAX_IMAGE_DIMENSION:
        raise ValidationError(
            f"Image dimensions exceed limit "
            f"({width}x{height} > {MAX_IMAGE_DIMENSION}x{MAX_IMAGE_DIMENSION})"
        )

    return GenerateParams(
        image=image,
        seed=seed,
        pipeline_type=pipeline_type,
        ss_sampling_steps=ss_sampling_steps,
        ss_guidance_strength=ss_guidance_strength,
        shape_slat_sampling_steps=shape_slat_sampling_steps,
        shape_slat_guidance_strength=shape_slat_guidance_strength,
        tex_slat_sampling_steps=tex_slat_sampling_steps,
        tex_slat_guidance_strength=tex_slat_guidance_strength,
    )


def _parse_extract_glb_request(request: dict) -> ExtractGLBParams:
    """
    Parse and validate an extract_glb request.

    Args:
        request: Request dict with state and optional parameters.

    Returns:
        ExtractGLBParams with validated parameters.

    Raises:
        ValidationError: If request is invalid.
    """
    import base64

    from trellis2_modal.client.compression import decompress_state

    if not isinstance(request, dict):
        raise ValidationError("Request must be JSON object")

    state_b64 = request.get("state")
    if not state_b64:
        raise ValidationError("Missing 'state' field")

    # Parse parameters with defaults
    try:
        decimation_target = int(
            request.get("decimation_target", DEFAULT_DECIMATION_TARGET)
        )
        texture_size = int(request.get("texture_size", DEFAULT_TEXTURE_SIZE))
        remesh = bool(request.get("remesh", DEFAULT_REMESH))
        remesh_band = float(request.get("remesh_band", DEFAULT_REMESH_BAND))
        remesh_project = float(request.get("remesh_project", DEFAULT_REMESH_PROJECT))
    except (TypeError, ValueError) as e:
        raise ValidationError(f"Invalid parameter: {e}") from e

    # Validate ranges
    if decimation_target < 1000:
        raise ValidationError("decimation_target must be at least 1000")
    if texture_size not in VALID_TEXTURE_SIZES:
        raise ValidationError(
            f"texture_size must be one of: {', '.join(map(str, sorted(VALID_TEXTURE_SIZES)))}"
        )

    # Decode and decompress state
    try:
        compressed_state = base64.b64decode(state_b64)
        state = decompress_state(compressed_state)
    except Exception as e:
        raise ValidationError(f"Invalid state: {e}") from e

    return ExtractGLBParams(
        state=state,
        decimation_target=decimation_target,
        texture_size=texture_size,
        remesh=remesh,
        remesh_band=remesh_band,
        remesh_project=remesh_project,
    )


# CPU-only health check class - prevents health checks from spinning up GPU containers
# This uses a minimal image and no GPU, so health probes are fast and cheap
# Note: No min_containers - scales to zero when idle to minimize cost.
# Cold start for this lightweight container is ~1-2 seconds.
@app.cls(
    image=modal.Image.debian_slim().pip_install("fastapi[standard]"),
    cpu=1.0,
)
class HealthCheckService:
    """
    Lightweight CPU-only health check service.

    Separated from GPU service to prevent load balancer health probes
    from consuming expensive GPU resources. This class can handle
    thousands of health checks per hour at minimal cost.
    """

    @modal.fastapi_endpoint(method="GET")
    def health(self) -> dict:
        """GET /health - Health check for load balancers. No auth required."""
        return {"status": "ok", "service": "trellis2-api"}


@app.cls(
    image=trellis2_image,
    gpu=GPU_TYPE,
    secrets=[hf_secret],
    volumes={HF_CACHE_PATH: hf_cache_volume},
    timeout=600,
    scaledown_window=300,
    enable_memory_snapshot=GPU_MEMORY_SNAPSHOT,
    max_containers=1,  # Limit GPU container count to prevent quota exhaustion
    retries=modal.Retries(
        max_retries=2,
        initial_delay=5.0,
        backoff_coefficient=2.0,
    ),
)
class TRELLIS2Service:
    """
    Modal class wrapping TRELLIS2Generator.

    Uses composition to separate Modal infrastructure from domain logic.

    Note: CPU memory snapshots are not supported because TRELLIS.2 dependencies
    (flex_gemm, Triton) require GPU access during import. Model loading happens
    entirely in the GPU phase.
    """

    @modal.enter()
    def load_model(self) -> None:
        """Load model to GPU. Called once when container starts."""
        import torch

        self._load_start = time.time()
        self.generator = TRELLIS2Generator()

        logger.info("Loading model to GPU...")
        logger.info("GPU: %s", torch.cuda.get_device_name(0))

        self.generator.load_model()

        logger.info("Model loaded: %.2fs", self.generator.load_time)
        logger.info("VRAM: %.2f GB", torch.cuda.memory_allocated() / 1e9)

    @modal.method()
    def health_check(self) -> dict:
        """Return health status and diagnostic information."""
        import torch

        return {
            "status": "healthy" if self.generator.is_ready else "unhealthy",
            "gpu": torch.cuda.get_device_name(0),
            "vram_allocated_gb": round(torch.cuda.memory_allocated() / 1e9, 2),
            "vram_total_gb": round(
                torch.cuda.get_device_properties(0).total_memory / 1e9, 2
            ),
            "load_time_seconds": round(self.generator.load_time, 2),
        }

    @modal.fastapi_endpoint(method="POST", requires_proxy_auth=True)
    def generate(self, http_request: Request, request: dict) -> dict:
        """
        POST /generate - Generate 3D model from image.

        Requires Modal Proxy Auth (Modal-Key/Modal-Secret headers).
        Create tokens in the Modal dashboard.

        Args:
            http_request: FastAPI Request for header access
            request: Dict with image (base64), seed, pipeline_type, sampler params

        Returns:
            Dict with state (compressed, base64), video (base64), request_id
        """
        from trellis2_modal.client.compression import compress_state

        request_id = generate_request_id()
        start_time = time.perf_counter()
        api_key = http_request.headers.get("Modal-Key", "proxy-auth")

        # Helper to log errors and return error response
        def fail(error_code: str, message: str) -> dict:
            duration_ms = (time.perf_counter() - start_time) * 1000
            _log_request("generate", api_key, duration_ms, "error", error_code, request_id)
            return _error_response(error_code, message)

        # Parse and validate request
        try:
            params = _parse_generate_request(request)
        except ValidationError as e:
            return fail("validation_error", e.message)

        # Build sampler param dicts
        ss_params = {
            "steps": params.ss_sampling_steps,
            "guidance_strength": params.ss_guidance_strength,
        }
        shape_params = {
            "steps": params.shape_slat_sampling_steps,
            "guidance_strength": params.shape_slat_guidance_strength,
        }
        tex_params = {
            "steps": params.tex_slat_sampling_steps,
            "guidance_strength": params.tex_slat_guidance_strength,
        }

        # Generate 3D
        gen_result = _run_gpu_operation(
            "generation",
            lambda: self.generator.generate(
                image=params.image,
                seed=params.seed,
                pipeline_type=params.pipeline_type,
                ss_params=ss_params,
                shape_params=shape_params,
                tex_params=tex_params,
            ),
            "GPU out of memory. Try a smaller image or lower resolution pipeline.",
        )
        if not gen_result.ok:
            return fail(gen_result.error_code, gen_result.error_message)
        state = gen_result.value

        # Render preview video
        video_result = _run_gpu_operation(
            "rendering",
            lambda: self.generator.render_preview_video(state),
            "GPU out of memory during video rendering.",
        )
        if not video_result.ok:
            return fail(video_result.error_code, video_result.error_message)
        video_bytes = video_result.value
        video_b64 = base64.b64encode(video_bytes).decode("utf-8")

        # Compress state
        try:
            compressed_state = compress_state(state)
            state_b64 = base64.b64encode(compressed_state).decode("utf-8")
        except Exception as e:
            return fail("compression_error", f"State compression failed: {e}")

        # Success
        duration_ms = (time.perf_counter() - start_time) * 1000
        _log_request(
            "generate",
            api_key,
            duration_ms,
            "success",
            request_id=request_id,
            extra_metrics={
                "state_size_bytes": len(compressed_state),
                "video_size_bytes": len(video_bytes),
            },
        )
        return {
            "state": state_b64,
            "video": video_b64,
            "request_id": request_id,
        }

    @modal.fastapi_endpoint(method="POST", requires_proxy_auth=True)
    def extract_glb(self, http_request: Request, request: dict) -> dict:
        """
        POST /extract_glb - Extract GLB mesh from generation state.

        Requires Modal Proxy Auth (Modal-Key/Modal-Secret headers).
        Create tokens in the Modal dashboard.

        Args:
            http_request: FastAPI Request for header access
            request: Dict with state (base64), decimation params

        Returns:
            Dict with glb (base64), request_id
        """
        request_id = generate_request_id()
        start_time = time.perf_counter()
        api_key = http_request.headers.get("Modal-Key", "proxy-auth")

        # Helper to log errors and return error response
        def fail(error_code: str, message: str) -> dict:
            duration_ms = (time.perf_counter() - start_time) * 1000
            _log_request("extract_glb", api_key, duration_ms, "error", error_code, request_id)
            return _error_response(error_code, message)

        # Parse and validate request
        try:
            params = _parse_extract_glb_request(request)
        except ValidationError as e:
            return fail("validation_error", e.message)

        # Extract GLB
        glb_result = _run_gpu_operation(
            "extraction",
            lambda: self.generator.extract_glb(
                state=params.state,
                decimation_target=params.decimation_target,
                texture_size=params.texture_size,
                remesh=params.remesh,
                remesh_band=params.remesh_band,
                remesh_project=params.remesh_project,
            ),
            "GPU out of memory during GLB extraction. Try reducing texture size.",
        )
        if not glb_result.ok:
            return fail(glb_result.error_code, glb_result.error_message)

        glb_b64 = base64.b64encode(glb_result.value).decode("utf-8")

        # Success
        duration_ms = (time.perf_counter() - start_time) * 1000
        _log_request(
            "extract_glb",
            api_key,
            duration_ms,
            "success",
            request_id=request_id,
            extra_metrics={"glb_size_bytes": len(glb_result.value)},
        )
        return {"glb": glb_b64, "request_id": request_id}


@app.local_entrypoint()
def test_service():
    """Test the service with a health check."""
    import json

    print("\n" + "=" * 60)
    print("TRELLIS.2 Modal Service - Health Check")
    print("=" * 60 + "\n")

    service = TRELLIS2Service()

    print("Starting first call (cold start)...")
    start = time.time()
    result = service.health_check.remote()
    first_call_time = time.time() - start

    print(f"\nFirst call completed in {first_call_time:.2f}s")
    print(f"Result: {json.dumps(result, indent=2)}")

    print("\nStarting second call (warm container)...")
    start = time.time()
    result = service.health_check.remote()
    second_call_time = time.time() - start

    print(f"\nSecond call completed in {second_call_time:.2f}s")

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Cold start:     {first_call_time:.2f}s")
    print(f"Warm container: {second_call_time:.2f}s")
    print(f"Speedup:        {first_call_time / second_call_time:.1f}x")
    print(f"Model load:     {result.get('load_time_seconds', 'N/A')}s")
