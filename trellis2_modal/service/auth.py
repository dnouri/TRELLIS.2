"""
API key utilities for logging.

Provides safe masking of API keys for log output.
"""

from __future__ import annotations


def mask_api_key(key: str | None) -> str:
    """
    Mask an API key for safe logging.

    Shows first 7 chars (sk_xxx_ or wk-xxx) and last 4 chars, masks the middle.

    Args:
        key: API key to mask

    Returns:
        Masked key like 'sk_dev_...abcd' or '<none>' if None
    """
    if not key:
        return "<none>"
    if len(key) <= 11:
        return key[:7] + "..."
    return key[:7] + "..." + key[-4:]
