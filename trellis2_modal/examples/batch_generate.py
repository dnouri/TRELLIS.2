#!/usr/bin/env python3
"""
Batch generate 3D assets from images using TRELLIS.2 on Modal.

This script processes multiple images from a folder and outputs GLB files.
It's designed for batch asset generation workflows (game assets, etc.).

Setup:
    1. Deploy TRELLIS.2 to Modal (see trellis2_modal/README.md)
    2. Create ~/.trellis2_modal_secrets.json with your Modal Proxy Auth credentials:
       {
           "modal_key": "wk-xxxxx",
           "modal_secret": "ws-xxxxx"
       }
    3. Set TRELLIS2_API_URL environment variable or use --api-url flag

Usage:
    # Process all PNGs in a folder
    python -m trellis2_modal.examples.batch_generate ./input_images/ ./output_models/

    # Process with custom settings for mobile games
    python -m trellis2_modal.examples.batch_generate ./images/ ./models/ \\
        --decimation 5000 --texture-size 512

    # Use specific API URL
    python -m trellis2_modal.examples.batch_generate ./images/ ./models/ \\
        --api-url https://yourname--trellis2-3d-trellis2service-generate.modal.run

Presets (--preset):
    high-quality : 100K triangles, 2048 textures (~5MB files)
    game         : 10K triangles, 1024 textures (~2MB files)  [default]
    mobile       : 5K triangles, 512 textures (~500KB files)
    low-poly     : 2K triangles, 512 textures (~200KB files)

IMPORTANT - Cold Start Warning:
    The first request after the Modal container has been idle will take 3-6 minutes
    (cold start). Subsequent requests are much faster (~30-90s depending on settings).
    Plan for this when batch processing!

Example output:
    $ python -m trellis2_modal.examples.batch_generate ./fish/ ./models/ --preset mobile
    
    [09:30:00] Starting batch generation
    [09:30:00] Input:  ./fish/ (3 images)
    [09:30:00] Output: ./models/
    [09:30:00] Preset: mobile (decimation=5000, texture=512)
    
    [1/3] GoldenCarp.png
          ⏳ Generating... (this may take 3-6 min on cold start)
          ✅ Generated in 245.3s (cold start)
          ⏳ Extracting GLB...
          ✅ GoldenCarp.glb (487 KB) in 28.4s
    
    [2/3] MuddyMinnow.png
          ⏳ Generating...
          ✅ Generated in 31.2s
          ...
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import datetime
from pathlib import Path

# Ensure unbuffered output for progress visibility
sys.stdout.reconfigure(line_buffering=True)  # type: ignore[attr-defined]
sys.stderr.reconfigure(line_buffering=True)  # type: ignore[attr-defined]


def log(msg: str) -> None:
    """Print with timestamp."""
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def log_indent(msg: str) -> None:
    """Print indented message."""
    print(f"       {msg}", flush=True)


# Quality presets
PRESETS = {
    "high-quality": {"decimation_target": 100_000, "texture_size": 2048},
    "game": {"decimation_target": 10_000, "texture_size": 1024},
    "mobile": {"decimation_target": 5_000, "texture_size": 512},
    "low-poly": {"decimation_target": 2_000, "texture_size": 512},
}

# Supported image extensions
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}


def find_images(input_path: Path) -> list[Path]:
    """Find all supported images in a path (file or directory)."""
    if input_path.is_file():
        if input_path.suffix.lower() in IMAGE_EXTENSIONS:
            return [input_path]
        return []
    
    images = []
    for ext in IMAGE_EXTENSIONS:
        images.extend(input_path.glob(f"*{ext}"))
        images.extend(input_path.glob(f"*{ext.upper()}"))
    return sorted(set(images))


def process_image(
    client,  # TRELLIS2APIClient
    input_path: Path,
    output_path: Path,
    pipeline: str,
    decimation_target: int,
    texture_size: int,
    seed: int,
    index: int,
    total: int,
) -> tuple[bool, str, float]:
    """
    Process a single image.
    
    Returns: (success, message, file_size_kb)
    """
    from trellis2_modal.client import APIError
    
    print(f"\n[{index}/{total}] {input_path.name}", flush=True)
    
    # Step 1: Generate
    log_indent("⏳ Generating... (may take 3-6 min on cold start)")
    gen_start = time.time()
    
    try:
        result = client.generate(
            image_path=str(input_path),
            pipeline_type=pipeline,
            seed=seed,
        )
        gen_time = time.time() - gen_start
        cold_note = " (cold start)" if client.was_cold_start() else ""
        log_indent(f"✅ Generated in {gen_time:.1f}s{cold_note}")
        
    except APIError as e:
        return False, f"Generation failed: {e.code} - {e.message}", 0
    except Exception as e:
        return False, f"Generation failed: {e}", 0
    
    # Step 2: Extract GLB
    log_indent(f"⏳ Extracting GLB (triangles={decimation_target}, tex={texture_size})...")
    extract_start = time.time()
    
    try:
        client.extract_glb(
            state=result["state"],
            output_path=str(output_path),
            decimation_target=decimation_target,
            texture_size=texture_size,
            remesh=True,
        )
        extract_time = time.time() - extract_start
        
        file_size_kb = output_path.stat().st_size / 1024
        log_indent(f"✅ {output_path.name} ({file_size_kb:.0f} KB) in {extract_time:.1f}s")
        
        return True, "OK", file_size_kb
        
    except APIError as e:
        return False, f"Extraction failed: {e.code} - {e.message}", 0
    except Exception as e:
        return False, f"Extraction failed: {e}", 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Batch generate 3D assets from images using TRELLIS.2 on Modal.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Presets:
  high-quality   100K triangles, 2048 texture (~5MB files)
  game           10K triangles, 1024 texture (~2MB files)  [default]
  mobile         5K triangles, 512 texture (~500KB files)
  low-poly       2K triangles, 512 texture (~200KB files)

Examples:
  %(prog)s ./images/ ./models/
  %(prog)s ./images/ ./models/ --preset mobile
  %(prog)s ./images/ ./models/ --decimation 3000 --texture-size 512
        """,
    )
    
    parser.add_argument(
        "input",
        type=Path,
        help="Input image file or directory containing images",
    )
    parser.add_argument(
        "output",
        type=Path,
        help="Output directory for GLB files",
    )
    parser.add_argument(
        "--api-url",
        type=str,
        default=os.environ.get("TRELLIS2_API_URL"),
        help="Modal API URL (or set TRELLIS2_API_URL env var)",
    )
    parser.add_argument(
        "--preset",
        choices=list(PRESETS.keys()),
        default="game",
        help="Quality preset (default: game)",
    )
    parser.add_argument(
        "--decimation",
        type=int,
        default=None,
        help="Override preset decimation target (triangle count)",
    )
    parser.add_argument(
        "--texture-size",
        type=int,
        choices=[512, 1024, 2048, 4096],
        default=None,
        help="Override preset texture size",
    )
    parser.add_argument(
        "--pipeline",
        choices=["512", "1024_cascade", "1536_cascade"],
        default="1024_cascade",
        help="Generation pipeline (default: 1024_cascade)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)",
    )
    
    args = parser.parse_args()
    
    # Validate API URL
    if not args.api_url:
        print("Error: No API URL provided.", file=sys.stderr)
        print("", file=sys.stderr)
        print("Set TRELLIS2_API_URL environment variable:", file=sys.stderr)
        print("  export TRELLIS2_API_URL=https://yourname--trellis2-3d-trellis2service-generate.modal.run", file=sys.stderr)
        print("", file=sys.stderr)
        print("Or use --api-url flag.", file=sys.stderr)
        return 1
    
    # Resolve settings from preset + overrides
    settings = PRESETS[args.preset].copy()
    if args.decimation is not None:
        settings["decimation_target"] = args.decimation
    if args.texture_size is not None:
        settings["texture_size"] = args.texture_size
    
    # Find images
    images = find_images(args.input)
    if not images:
        print(f"Error: No images found in {args.input}", file=sys.stderr)
        print(f"Supported formats: {', '.join(IMAGE_EXTENSIONS)}", file=sys.stderr)
        return 1
    
    # Create output directory
    args.output.mkdir(parents=True, exist_ok=True)
    
    # Print configuration
    log("Starting batch generation")
    log(f"Input:    {args.input} ({len(images)} images)")
    log(f"Output:   {args.output}")
    log(f"Preset:   {args.preset} (decimation={settings['decimation_target']}, texture={settings['texture_size']})")
    log(f"Pipeline: {args.pipeline}")
    log(f"Seed:     {args.seed}")
    
    # Initialize client
    try:
        from trellis2_modal.client import TRELLIS2APIClient
        client = TRELLIS2APIClient(base_url=args.api_url)
    except ValueError as e:
        print(f"\nError: {e}", file=sys.stderr)
        return 1
    
    # Process images
    results = []
    total_start = time.time()
    
    for i, image_path in enumerate(images, 1):
        output_path = args.output / f"{image_path.stem}.glb"
        
        success, message, file_size = process_image(
            client=client,
            input_path=image_path,
            output_path=output_path,
            pipeline=args.pipeline,
            decimation_target=settings["decimation_target"],
            texture_size=settings["texture_size"],
            seed=args.seed,
            index=i,
            total=len(images),
        )
        
        results.append((image_path.name, success, message, file_size))
    
    # Summary
    total_time = time.time() - total_start
    successful = sum(1 for _, success, _, _ in results if success)
    total_size = sum(size for _, success, _, size in results if success)
    
    print(f"\n{'='*60}", flush=True)
    log("Summary")
    print(f"{'='*60}", flush=True)
    
    for name, success, message, size in results:
        status = "✅" if success else "❌"
        detail = f"{size:.0f} KB" if success else message
        print(f"  {status} {name}: {detail}", flush=True)
    
    print(flush=True)
    log(f"Completed: {successful}/{len(images)} succeeded")
    log(f"Total size: {total_size/1024:.1f} MB")
    log(f"Total time: {total_time:.1f}s ({total_time/60:.1f} min)")
    
    if successful > 0:
        print(f"\nOutput files in: {args.output}/", flush=True)
    
    return 0 if successful == len(images) else 1


if __name__ == "__main__":
    sys.exit(main())
