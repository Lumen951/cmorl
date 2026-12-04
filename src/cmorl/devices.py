"""Explicit compute backends, synchronization and isolated accelerator RNG state."""

from contextlib import contextmanager
import os

import torch


DEVICE_CHOICES = ("cpu", "mps", "cuda", "auto")


def resolve_device(requested):
    if requested not in DEVICE_CHOICES:
        raise ValueError(f"Device must be one of {DEVICE_CHOICES}")
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable; select an available device")
    if requested == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS requested but unavailable; select an available device")
    return torch.device(requested)


def device_metadata(requested):
    device = resolve_device(requested)
    name = torch.cuda.get_device_name(device) if device.type == "cuda" else "Apple GPU via MPS" if device.type == "mps" else "CPU"
    return {"requested_device": requested, "device": str(device), "device_name": name,
            "mps_fallback_enabled": os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1"}


def synchronize(device):
    device = torch.device(device)
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def accelerator_rng_state(device):
    device = torch.device(device)
    if device.type == "mps":
        return torch.mps.get_rng_state()
    if device.type == "cuda":
        return torch.cuda.get_rng_state(device)
    return None


def set_accelerator_rng_state(device, state):
    if state is None:
        return
    device = torch.device(device)
    if device.type == "mps":
        torch.mps.set_rng_state(state.cpu())
    elif device.type == "cuda":
        torch.cuda.set_rng_state(state.cpu(), device)


@contextmanager
def isolated_rng(device, seed):
    """Do not change the caller's CPU or selected accelerator random stream."""
    device = torch.device(device)
    saved = accelerator_rng_state(device)
    try:
        with torch.random.fork_rng(devices=[]):
            # Model/head initialization and replacement draws stay on CPU.
            torch.random.default_generator.manual_seed(seed)
            if device.type == "mps":
                torch.mps.manual_seed(seed)
            elif device.type == "cuda":
                torch.cuda.manual_seed(seed)
            yield
    finally:
        set_accelerator_rng_state(device, saved)
