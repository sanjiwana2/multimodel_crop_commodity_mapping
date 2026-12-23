import math
import torch
import torch.nn as nn
import torch.nn.functional as F

def heavy_tail_activation(x: torch.Tensor) -> torch.Tensor:
    """Heavy-tail activation for data-dependent A."""
    neg = x.clamp_max(0)
    pos = x.clamp_min(0)
    return pos + torch.reciprocal(1 - neg)

class PurePyTorchMamba(nn.Module):
    """
    Pure PyTorch implementation of the Selective State Space Model (Mamba / Mamba-3 architecture).
    Provides 100% native PyTorch compatibility without requiring Triton or C++ CUDA extensions.
    Ideal for local development on Windows and CPU/GPU testing.
    """
    def __init__(
        self,
        d_model: int,
        d_state: int = 64,
        expand: int = 2,
        dt_min: float = 0.001,
        dt_max: float = 0.1,
        A_floor: float = 1e-4,
        dropout: float = 0.0,
        **kwargs
    ):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)
        self.A_floor = A_floor

        # Project input to z, x, B, C, dt, A_delta
        self.in_proj = nn.Linear(self.d_model, 2 * self.d_inner + 2 * self.d_state + 2 * self.d_inner, bias=False)

        # Initialize A parameter (diagonal state space)
        A = torch.arange(1, self.d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.A_log._no_weight_decay = True

        # D skip connection parameter
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.D._no_weight_decay = True

        # dt_bias parameterization
        dt = torch.exp(
            torch.rand(self.d_inner) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)
        )
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
        self.dt_bias._no_weight_decay = True

        # Norms
        self.norm = nn.LayerNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=False)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        """
        u: (Batch, Seq_len, d_model)
        Returns: (Batch, Seq_len, d_model)
        """
        batch, seqlen, _ = u.shape

        # in_proj: split into z, x, B, C, dt, A_delta
        proj = self.in_proj(u)
        z, x, B, C, dt_proj, A_proj = torch.split(
            proj,
            [self.d_inner, self.d_inner, self.d_state, self.d_state, self.d_inner, self.d_inner],
            dim=-1
        )

        # Activation on input branch x
        x_act = F.silu(x)

        # Compute dt and A
        dt = F.softplus(dt_proj + self.dt_bias)  # (B, L, D_inner)
        A = -torch.exp(self.A_log.float())       # (D_inner, D_state)

        # Discretize continuous state matrices
        # delta_A: (B, L, D_inner, D_state)
        delta_A = torch.exp(torch.einsum("bld,dn->bldn", dt, A))
        
        # delta_B: (B, L, D_inner, D_state)
        delta_B = torch.einsum("bld,bln->bldn", dt, B)

        # Recurrent scan over sequence length (T=12 is very fast in PyTorch)
        h = torch.zeros(batch, self.d_inner, self.d_state, device=u.device, dtype=u.dtype)
        ys = []
        for t in range(seqlen):
            h = delta_A[:, t] * h + delta_B[:, t] * x_act[:, t, :, None]
            # y_t = C_t * h_t (sum over state dimension N)
            y_t = torch.einsum("bdn,bn->bd", h, C[:, t])
            ys.append(y_t)

        y = torch.stack(ys, dim=1)  # (B, L, D_inner)
        
        # Add D skip connection
        y = y + x_act * self.D

        # Gated multiplicative branch with z
        y = self.norm(y) * F.silu(z)
        
        out = self.out_proj(y)
        return self.dropout(out)
