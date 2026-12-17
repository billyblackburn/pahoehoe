"""Shared pytest configuration and hardware gating for Vulkan tests."""

from __future__ import annotations

import os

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
    if os.environ.get("PAHOE_REQUIRE_VULKAN") in ("1", "true", "TRUE"):
        raise pytest.UsageError(
            "PAHOE_REQUIRE_VULKAN=1 is set, but no Vulkan compute device is available. "
            "Install mesa-lavapipe (or a GPU Vulkan ICD) and/or set VK_DRIVER_FILES."
        )
    skip_vk = pytest.mark.skip(
        reason="No Vulkan compute device available (install Mesa Lavapipe or set VK_DRIVER_FILES)"
    )
    for item in items:
        if "vulkan" in item.keywords:
            item.add_marker(skip_vk)


@pytest.fixture(scope="module")
def device():
    import pahoe

    with pahoe.Device(0) as dev:
        yield dev
