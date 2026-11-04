"""GPU memory readings for run metadata, via NVIDIA's NVML (phase 2.1).

NVML ships with the NVIDIA driver (``nvml.dll`` on Windows, ``libnvidia-ml.so.1`` on Linux) and
is called through ``ctypes``: no extra dependency, and no CUDA context in this process (a torch
CUDA context would itself take VRAM away from Ollama). Readings are informational: if NVML is
not available, :func:`vram_info` returns None and the caller records that.
"""

from __future__ import annotations

import ctypes
import sys

NVML_SUCCESS = 0
MIB = 1024 * 1024


class _Memory(ctypes.Structure):
    _fields_ = (
        ("total", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    )


def _library() -> ctypes.CDLL | None:
    name = "nvml.dll" if sys.platform == "win32" else "libnvidia-ml.so.1"
    try:
        return ctypes.CDLL(name)
    except OSError:
        return None


def vram_info(device: int = 0) -> dict[str, int | str] | None:
    """{gpu, total_mib, used_mib, free_mib} for one GPU, or None if NVML is unavailable."""
    nvml = _library()
    if nvml is None or nvml.nvmlInit_v2() != NVML_SUCCESS:
        return None
    try:
        handle = ctypes.c_void_p()
        if nvml.nvmlDeviceGetHandleByIndex_v2(device, ctypes.byref(handle)) != NVML_SUCCESS:
            return None
        memory = _Memory()
        if nvml.nvmlDeviceGetMemoryInfo(handle, ctypes.byref(memory)) != NVML_SUCCESS:
            return None
        name = ctypes.create_string_buffer(96)
        nvml.nvmlDeviceGetName(handle, name, len(name))
        return {
            "gpu": name.value.decode("utf-8", "replace"),
            "total_mib": memory.total // MIB,
            "used_mib": memory.used // MIB,
            "free_mib": memory.free // MIB,
        }
    finally:
        nvml.nvmlShutdown()
