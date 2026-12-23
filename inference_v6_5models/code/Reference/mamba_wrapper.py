import torch
import torch.nn as nn
import logging

logger = logging.getLogger(__name__)

# Try importing the hardware-accelerated Triton/CUDA Mamba3 kernel
_MAMBA3_AVAILABLE = False
try:
    from Reference.mamba3 import Mamba3 as OfficialMamba3
    _MAMBA3_AVAILABLE = True
except Exception as e:
    _MAMBA3_AVAILABLE = False
    logger.debug(f"Official Mamba3 kernel not available ({e}). Using PurePyTorchMamba fallback.")

from Reference.pure_pytorch_mamba import PurePyTorchMamba

class MambaBlock(nn.Module):
    """
    Unified Mamba State Space Model block.
    Automatically uses the official Mamba3 CUDA/Triton implementation when installed
    (Linux/cluster environments), and seamlessly falls back to PurePyTorchMamba
    for native Windows and environments without Triton.
    """
    def __init__(
        self,
        d_model: int,
        d_state: int = 64,
        expand: int = 2,
        force_native: bool = False,
        **kwargs
    ):
        super().__init__()
        self.d_model = d_model
        
        if _MAMBA3_AVAILABLE and not force_native and torch.cuda.is_available():
            try:
                self.impl = OfficialMamba3(d_model=d_model, d_state=d_state, expand=expand, **kwargs)
                self.backend = "official_mamba3"
            except Exception as e:
                logger.warning(f"Failed to initialize official Mamba3 ({e}). Falling back to PurePyTorchMamba.")
                self.impl = PurePyTorchMamba(d_model=d_model, d_state=d_state, expand=expand, **kwargs)
                self.backend = "pure_pytorch"
        else:
            self.impl = PurePyTorchMamba(d_model=d_model, d_state=d_state, expand=expand, **kwargs)
            self.backend = "pure_pytorch"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (Batch, Seq_len, d_model)
        Returns: (Batch, Seq_len, d_model)
        """
        return self.impl(x)
