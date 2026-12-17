"""Shared pytest configuration and hardware gating for Vulkan tests."""

from __future__ import annotations

import pytest


def _has_vulkan_device() -> bool:
    try:
        import pahoe

        with pahoe.Device(0):
            return True
    except Exception:
        return False


_HAS_VULKAN = _has_vulkan_device()


def pytest_collection_modifyitems(config, items):
    if _HAS_VULKAN:
        return
    skip_vk = pytest.mark.skip(reason="No Vulkan compute device available (install Mesa Lavapipe or a Vulkan ICD)")
    for item in items:
        if "vulkan" in item.keywords:
            item.add_marker(skip_vk)
