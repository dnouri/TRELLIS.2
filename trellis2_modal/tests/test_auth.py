"""Tests for auth utilities."""

import pytest

from trellis2_modal.service.auth import mask_api_key


class TestMaskApiKey:
    """Tests for mask_api_key function."""

    def test_none_returns_none_marker(self):
        """None key returns '<none>'."""
        assert mask_api_key(None) == "<none>"

    def test_empty_string_returns_none_marker(self):
        """Empty string returns '<none>'."""
        assert mask_api_key("") == "<none>"

    def test_short_key_shows_prefix_only(self):
        """Keys <= 11 chars show first 7 + ellipsis."""
        assert mask_api_key("sk_dev_abc") == "sk_dev_..."

    def test_normal_key_shows_prefix_and_suffix(self):
        """Normal keys show first 7 + ellipsis + last 4."""
        result = mask_api_key("sk_dev_a1b2c3d4e5f6g7h8")
        assert result == "sk_dev_...g7h8"
        assert "a1b2c3d4e5f6" not in result

    def test_modal_key_format(self):
        """Modal wk-xxx keys are also masked properly."""
        result = mask_api_key("wk-abc123def456xyz")
        assert result.startswith("wk-abc1")
        assert result.endswith("...6xyz")
