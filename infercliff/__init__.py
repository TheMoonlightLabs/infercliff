"""InferCliff: Zero-GPU LLM Inference Roofline & Spec-Decode Cliff Benchmarker."""

from .model import (
    HardwareSpec,
    ModelSpec,
    RooflineResult,
    SpecDecodeResult,
    compute_roofline,
    compute_spec_decode_cliff,
)

__all__ = [
    "HardwareSpec",
    "ModelSpec",
    "RooflineResult",
    "SpecDecodeResult",
    "compute_roofline",
    "compute_spec_decode_cliff",
]
__version__ = "0.1.0"
