from Reference.fastKAN import FastKAN, FastKANLayer, AttentionWithFastKANTransform
from Reference.pure_pytorch_mamba import PurePyTorchMamba
from Reference.mamba_wrapper import MambaBlock

try:
    from Reference.mamba3 import Mamba3
except Exception:
    Mamba3 = PurePyTorchMamba

__all__ = [
    "FastKAN",
    "FastKANLayer",
    "AttentionWithFastKANTransform",
    "Mamba3",
    "MambaBlock",
    "PurePyTorchMamba",
]
