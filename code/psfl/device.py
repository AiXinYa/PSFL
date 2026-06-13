"""Device management: CPU / CUDA selection in one place.

Single source of truth for which torch.device the whole package uses, so no
other module hard-codes the device. GPU support is automatic (use CUDA if
available) but can be forced via configure_device().
"""

import os

import torch

_DEVICE = None


def configure_device(prefer="auto", cpu_threads=None):
    """Select and cache the global device.

    prefer:
        'auto' -> CUDA if available, else CPU
        'cuda' -> CUDA (raises if unavailable)
        'cpu'  -> CPU
    cpu_threads: optional cap on intra-op threads when running on CPU.
    Returns the selected torch.device.
    """
    global _DEVICE
    if prefer == "cpu":
        dev = torch.device("cpu")
    elif prefer == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")
        dev = torch.device("cuda")
    else:  # auto
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if dev.type == "cpu":
        n = cpu_threads if cpu_threads else max(1, min(4, os.cpu_count() or 1))
        torch.set_num_threads(n)

    _DEVICE = dev
    return dev


def get_device():
    """Return the configured device, defaulting to auto if not set yet."""
    global _DEVICE
    if _DEVICE is None:
        return configure_device("auto")
    return _DEVICE


def device_summary():
    dev = get_device()
    if dev.type == "cuda":
        name = torch.cuda.get_device_name(dev)
        return f"device=cuda ({name})"
    return f"device=cpu (threads={torch.get_num_threads()})"
