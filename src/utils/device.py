"""Device helper with fallback: CUDA -> AMD DirectML -> CPU / JAX CPU.

Usage:
    from src.utils.device import get_torch_device, get_jax_info

No hard dependency: torch / jax / torch_directml are all optional.
"""
from __future__ import annotations


def get_torch_device() -> str:
    """Return best torch device string with multi-machine fallback."""
    try:
        import torch

        # 1. NVIDIA CUDA
        if hasattr(torch, "cuda") and torch.cuda.is_available():
            return "cuda"
        # 2. AMD DirectML via torch-directml (torch_directml)
        try:
            import torch_directml  # type: ignore

            if hasattr(torch_directml, "device_count") and torch_directml.device_count() > 0:
                return "privateuseone"  # torch-directml maps to privateuseone
            # older API
            return "dml"
        except ImportError:
            pass
        # 3. MPS (Apple) fallback
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


def get_jax_info() -> str:
    """Return JAX device info, fallback to cpu if no GPU/TPU."""
    try:
        import jax

        devs = jax.devices()
        return f"jax:{devs[0].platform}:{len(devs)} device(s)"
    except Exception as e:
        return f"jax unavailable ({e}) -> cpu fallback"


def describe() -> dict:
    return {"torch_device": get_torch_device(), "jax": get_jax_info()}


if __name__ == "__main__":
    import json

    print(json.dumps(describe(), indent=2))
