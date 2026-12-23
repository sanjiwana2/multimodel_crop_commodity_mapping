import torch
import torch.nn as nn
from models.tri_modal_kan_mamba import (
    FastKANLayer,
    CalendarPositionalEncoding,
    MambaBlock,
    MacroClimaticTopoBranch,
    SpatialEnvRouter,
)


class CompactGeoMoE208Model(nn.Module):
    """
    CompactGeoMoE extended with a dedicated FastKAN branch for the 47 static
    physical phenology features (total 208 predictors: 161 raw + 47 phenology).
    """

    def __init__(
        self,
        num_classes: int = 4,
        d_rad: int = 64,
        d_pheno: int = 64,
        d_env: int = 32,
        d_skip: int = 32,
        d_phys: int = 32,
        pheno_dim: int = 47,
        num_experts: int = 4,
        top_k: int = 2,
        use_coords: bool = True,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.num_experts = num_experts

        # 1. Compact Radiometric branch
        self.rad_kan = FastKANLayer(input_dim=12, output_dim=d_rad, num_grids=8)
        self.rad_pool = nn.Linear(d_rad, 1)

        # 2. Compact Phenology branch
        self.pheno_proj = nn.Linear(13, d_pheno)
        self.calendar_enc = CalendarPositionalEncoding(d_pheno)
        self.pheno_mamba = MambaBlock(d_model=d_pheno, d_state=16, d_conv=4, expand=2)
        self.pheno_norm = nn.LayerNorm(d_pheno)
        self.pheno_pool = nn.Linear(d_pheno, 1)

        # 3. Environmental-Spatial branch
        self.env_branch = MacroClimaticTopoBranch(
            d_env=d_env, use_coords=use_coords, num_coord_freqs=4
        )

        # 4. Tabular residual skip branch (161 raw -> 32d)
        self.tabular_skip = nn.Sequential(
            nn.LayerNorm(161),
            nn.Linear(161, d_skip),
            nn.SiLU(),
            nn.Dropout(0.1),
        )

        # 5. Physical Phenology FastKAN Branch (47 -> 32d)
        self.phys_proj = nn.Sequential(
            nn.LayerNorm(pheno_dim),
            FastKANLayer(input_dim=pheno_dim, output_dim=d_phys, num_grids=6),
            nn.LayerNorm(d_phys),
            nn.SiLU(),
            nn.Dropout(0.15),
        )

        # 6. SpatialEnvRouter & 4 Experts
        self.geo_router = SpatialEnvRouter(d_env=d_env, num_experts=num_experts, top_k=top_k)
        d_fused = d_rad + d_pheno + d_env + d_skip + d_phys  # 224
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_fused, 64),
                nn.LayerNorm(64),
                nn.SiLU(),
                nn.Dropout(0.2),
                nn.Linear(64, num_classes),
            )
            for _ in range(num_experts)
        ])

    def forward(self, x_optical, x_sar, x_temp, coords, topo, chirps, x_phys, monthly_optical_quality=None):
        rad_in = torch.cat([x_optical, x_sar], dim=-1)
        if monthly_optical_quality is not None:
            rad_in = rad_in.clone()
            rad_in[:, :, :10] = rad_in[:, :, :10] * monthly_optical_quality.clamp(min=0.1)
        B, T, _ = rad_in.shape
        rad_tok = self.rad_kan(rad_in.reshape(B * T, 12)).reshape(B, T, -1)
        w_rad = torch.softmax(self.rad_pool(rad_tok), dim=1)
        h_rad = (rad_tok * w_rad).sum(dim=1)

        temp_tok = self.pheno_proj(x_temp) + self.calendar_enc(T)
        temp_tok = self.pheno_norm(self.pheno_mamba(temp_tok))
        w_pheno = torch.softmax(self.pheno_pool(temp_tok), dim=1)
        h_pheno = (temp_tok * w_pheno).sum(dim=1)

        h_env = self.env_branch(coords, topo, chirps)

        x_raw_161 = torch.cat([
            x_optical.reshape(B, -1),
            x_sar.reshape(B, -1),
            chirps.reshape(B, -1),
            topo,
            coords,
        ], dim=-1)
        h_skip = self.tabular_skip(x_raw_161)
        h_phys = self.phys_proj(x_phys)

        z = torch.cat([h_rad, h_pheno, h_env, h_skip, h_phys], dim=-1)
        expert_weights, router_probs, balance_loss = self.geo_router(h_env, monthly_optical_quality)
        expert_logits = torch.stack([exp(z) for exp in self.experts], dim=1)
        logits = torch.sum(expert_weights.unsqueeze(-1) * expert_logits, dim=1)

        return {
            "logits": logits,
            "preds": logits.argmax(dim=-1),
            "expert_weights": expert_weights,
            "router_probs": router_probs,
            "balance_loss": balance_loss,
            "z": z,
        }
