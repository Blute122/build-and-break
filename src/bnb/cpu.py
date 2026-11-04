"""CPU threading for the CPU-side models (bge, DeBERTa classifier, NLI), phase 4.1.

Torch's intra-op thread count is set explicitly to the number of **physical** cores (config
``defense.cpu_threads: auto``), so it never depends on OpenMP defaults. The count comes from the
OS directly (``ctypes`` on Windows, ``/proc/cpuinfo`` on Linux); no psutil dependency. Measured on
the i5-13420H (8 physical, 12 logical): 4 to 12 threads all took 3.0-3.15 s on the same 5-chunk
batch, so the setting is for determinism, not a speed-up.
"""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path

RELATION_PROCESSOR_CORE = 0
ERROR_INSUFFICIENT_BUFFER = 122


class _ProcessorInfo(ctypes.Structure):  # SYSTEM_LOGICAL_PROCESSOR_INFORMATION (x64: 32 bytes)
    _fields_ = (
        ("mask", ctypes.c_size_t),
        ("relationship", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32),
        ("reserved", ctypes.c_ulonglong * 2),
    )


def _windows_physical_cores() -> int | None:
    kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
    length = ctypes.c_uint32(0)
    kernel32.GetLogicalProcessorInformation(None, ctypes.byref(length))
    if ctypes.GetLastError() != ERROR_INSUFFICIENT_BUFFER or length.value == 0:  # type: ignore[attr-defined]
        return None
    count = length.value // ctypes.sizeof(_ProcessorInfo)
    buffer = (_ProcessorInfo * count)()
    if not kernel32.GetLogicalProcessorInformation(buffer, ctypes.byref(length)):
        return None
    return sum(entry.relationship == RELATION_PROCESSOR_CORE for entry in buffer) or None


def _linux_physical_cores() -> int | None:
    cores, physical = set(), None
    try:
        lines = Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    for line in lines:
        key, _, value = line.partition(":")
        if key.strip() == "physical id":
            physical = value.strip()
        elif key.strip() == "core id":
            cores.add((physical, value.strip()))
    return len(cores) or None


def physical_cores() -> int:
    found = _windows_physical_cores() if sys.platform == "win32" else _linux_physical_cores()
    return found or os.cpu_count() or 1


def configure_torch_threads(setting: int | str) -> int:
    """Set torch's intra-op threads to ``setting`` ("auto" = physical cores); return the value."""
    import torch

    threads = physical_cores() if setting == "auto" else int(setting)
    torch.set_num_threads(threads)
    return threads
