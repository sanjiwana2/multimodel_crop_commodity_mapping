import math
from typing import Dict, Tuple, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

from Reference.fastKAN import FastKANLayer, AttentionWithFastKANTransform
from Reference.mamba_wrapper import MambaBlock


class CalendarPositionalEncoding(nn.Module):
    """
    Circular Calendar Positional Encoding for 12-month remote sensing sequences.
    Ensures the model explicitly recognizes calendar months (Jan-Dec) and the
    annual cyclic seasonality (Month 12 is adjacent to Month 1).
    """
    def __init__(self, d_model: int):
        super().__init__()
        # Precompute circular harmonic month representations
        months = torch.arange(1, 13, dtype=torch.float32)
        sin_m = torch.sin(2.0 * math.pi * months / 12.0).unsqueeze(1)  # (12, 1)
        cos_m = torch.cos(2.0 * math.pi * months / 12.0).unsqueeze(1)  # (12, 1)
        harmonics = torch.cat([sin_m, cos_m], dim=-1)                   # (12, 2)
        self.register_buffer("harmonics", harmonics)
        self.proj = nn.Linear(2, d_model)

    def forward(self, seq_len: int = 12) -> torch.Tensor:
        """Returns: (1, 12, d_model) positional bias tensor"""
        return self.proj(self.harmonics[:seq_len]).unsqueeze(0)


class BoundedFourierCoordinateEncoding(nn.Module):
    """
    Standardized Fourier Coordinate Encoding with progressive frequency scaling.
    Prevents spatial memorization (Issue 4) by using smooth, lower-frequency harmonics
    scaled over bounded [-1, 1] normalized coordinates.
    """
    def __init__(self, num_frequencies: int = 4):
        super().__init__()
        self.num_frequencies = num_frequencies
        # Use lower, gentle frequency powers (2^0 to 2^(L-1)) to capture regional agro-climatic zones
        # rather than pixel-level memorization
        freq_bands = 2.0 ** torch.arange(num_frequencies, dtype=torch.float32) * math.pi
        self.register_buffer("freq_bands", freq_bands)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        """
        coords: (Batch, 2) normalized to [-1, 1]
        Returns: (Batch, 4 * num_frequencies)
        """
        # (Batch, 2, 1) * (1, 1, num_freq) -> (Batch, 2, num_freq)
        angles = coords.unsqueeze(-1) * self.freq_bands.view(1, 1, -1)
        sin_part = torch.sin(angles)
        cos_part = torch.cos(angles)
        emb = torch.cat([sin_part, cos_part], dim=-1)  # (Batch, 2, 2 * num_freq)
        return emb.view(coords.size(0), -1)


class DecoupledRadiometricBranch(nn.Module):
    """
    Refactored Radiometric Branch (Addresses Issue 2):
    Decouples Optical bands (cloud-vulnerable) from Sentinel-1 SAR (cloud-penetrating).
    Applies per-month optical quality weighting so that cloudy optical months are down-weighted
    without suppressing cloud-penetrating SAR backscatter!
    """
    def __init__(
        self,
        optical_channels: int = 10,   # B2..B8A, NDVI, NDWI
        sar_channels: int = 2,        # VV, VH
        d_model: int = 64,
        num_heads: int = 4,
        head_dim: int = 16,
    ):
        super().__init__()
        self.d_model = d_model

        # FastKAN for non-linear optical transformations (discovering synthetic indices)
        self.optical_kan = FastKANLayer(input_dim=optical_channels, output_dim=d_model // 2, num_grids=8)
        # Linear/FastKAN for SAR dual-polarization
        self.sar_proj = nn.Linear(sar_channels, d_model // 2)

        # Joint projection
        self.joint_proj = nn.Linear(d_model, d_model)
        self.calendar_enc = CalendarPositionalEncoding(d_model)

        # Cross-month attention over radiometric states
        self.spectral_attn = AttentionWithFastKANTransform(
            q_dim=d_model,
            k_dim=d_model,
            v_dim=d_model,
            head_dim=head_dim,
            num_heads=num_heads,
            gating=True
        )

        self.norm = nn.LayerNorm(d_model)
        self.time_pool_attn = nn.Linear(d_model, 1)

    def forward(
        self,
        x_optical: torch.Tensor,               # (Batch, 12, 10)
        x_sar: torch.Tensor,                   # (Batch, 12, 2)
        monthly_optical_quality: Optional[torch.Tensor] = None  # (Batch, 12, 1) 1.0=clear, 0.0=cloud
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            h_rad: (Batch, d_model) - pooled radiometric embedding
            feat:  (Batch, 12, d_model) - monthly sequence
        """
        # 1. Optical non-linear representation
        opt_feat = self.optical_kan(x_optical)  # (Batch, 12, d_model // 2)

        # If monthly optical quality / cloud mask is provided, softly attenuate optical features per month
        if monthly_optical_quality is not None:
            opt_feat = opt_feat * monthly_optical_quality.clamp(min=0.1)

        # 2. SAR representation (unaffected by optical clouds)
        sar_feat = self.sar_proj(x_sar)         # (Batch, 12, d_model // 2)

        # 3. Combine optical and SAR
        combined = torch.cat([opt_feat, sar_feat], dim=-1)  # (Batch, 12, d_model)
        feat = self.joint_proj(combined) + self.calendar_enc(12)

        # 4. Attention over monthly signatures
        feat_att = self.spectral_attn(feat, feat, feat)
        feat = self.norm(feat + feat_att)

        # 5. Attention pooling across 12 months
        scores = self.time_pool_attn(feat).squeeze(-1)  # (Batch, 12)
        weights = F.softmax(scores, dim=1)
        h_rad = (feat * weights.unsqueeze(-1)).sum(dim=1)

        return h_rad, feat


class TemporalMambaBranch(nn.Module):
    """
    Temporal Branch:
    Models sequential phenology across the 12-month calendar using Mamba3 (Selective SSM).
    Equipped with calendar positional encodings and phenology attention pooling.
    """
    def __init__(
        self,
        in_channels: int = 13,       # 10 optical/indices + 2 SAR + 1 CHIRPS rainfall
        d_model: int = 64,
        d_state: int = 64,
        num_layers: int = 1,
    ):
        super().__init__()
        self.in_proj = nn.Linear(in_channels, d_model)
        self.calendar_enc = CalendarPositionalEncoding(d_model)

        self.layers = nn.ModuleList([
            MambaBlock(d_model=d_model, d_state=d_state)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

        self.temporal_att = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.Tanh(),
            nn.Linear(32, 1)
        )

    def forward(self, x_temp: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.in_proj(x_temp) + self.calendar_enc(12)

        for layer in self.layers:
            feat = feat + layer(feat)
        feat = self.norm(feat)

        att_weights = F.softmax(self.temporal_att(feat), dim=1)  # (Batch, 12, 1)
        h_temp = (feat * att_weights).sum(dim=1)                  # (Batch, d_model)
        return h_temp, feat


class MacroClimaticTopoBranch(nn.Module):
    """
    Refactored Environmental Branch (Addresses Issues 3 & 4):
    1. Coordinates are bounded and smoothly encoded with lower frequency bands.
    2. Allows complete coordinate ablation via `use_coords` flag.
    3. Replaces overlapping monthly CHIRPS with non-redundant static macro-climatic summaries:
       - Annual Cumulative Rainfall
       - Dry-Season Severity (min 3-month rainfall)
       - Rainfall Seasonality Variation (std / mean)
    """
    def __init__(
        self,
        d_env: int = 64,
        use_coords: bool = True,
        num_coord_freqs: int = 4
    ):
        super().__init__()
        self.d_env = d_env
        self.use_coords = use_coords

        if self.use_coords:
            self.coord_encoder = BoundedFourierCoordinateEncoding(num_frequencies=num_coord_freqs)
            coord_dim = 4 * num_coord_freqs
        else:
            coord_dim = 0

        # Topography MLP (DEM, Slope, Aspect_sin, Aspect_cos = 4 dims)
        self.topo_mlp = nn.Sequential(
            nn.Linear(4, 32),
            nn.SiLU(),
            nn.Linear(32, 32)
        )

        # Macro-climate summary processor (3 statistical indicators: Annual Sum, Min Dry Season, Seasonality CV)
        self.macro_climate_mlp = nn.Sequential(
            nn.Linear(3, 16),
            nn.SiLU(),
            nn.Linear(16, 16)
        )

        in_dim = coord_dim + 32 + 16
        self.fusion = nn.Sequential(
            nn.Linear(in_dim, d_env),
            nn.LayerNorm(d_env),
            nn.SiLU(),
            nn.Linear(d_env, d_env)
        )

    def forward(
        self,
        coords: torch.Tensor,      # (Batch, 2) normalized to [-1, 1]
        topo: torch.Tensor,        # (Batch, 3) [DEM, Slope, Aspect]
        chirps_12m: torch.Tensor   # (Batch, 12) monthly rainfall
    ) -> torch.Tensor:
        # 1. Topography
        dem = topo[:, 0:1]
        slope = topo[:, 1:2]
        aspect_rad = topo[:, 2:3] * (math.pi / 180.0)
        topo_feat = torch.cat([dem, slope, torch.sin(aspect_rad), torch.cos(aspect_rad)], dim=1)
        topo_emb = self.topo_mlp(topo_feat)

        # 2. Extract macro-climatic summary metrics (avoids raw overlap with temporal branch)
        annual_sum = chirps_12m.sum(dim=-1, keepdim=True)
        # Min consecutive 3-month rainfall (dry season intensity)
        padded = torch.cat([chirps_12m, chirps_12m[:, :2]], dim=-1)
        roll_3m = padded.unfold(dimension=-1, size=3, step=1).sum(dim=-1)
        dry_severity, _ = roll_3m.min(dim=-1, keepdim=True)
        seasonality = chirps_12m.std(dim=-1, keepdim=True) / (chirps_12m.mean(dim=-1, keepdim=True) + 1e-4)

        climate_stats = torch.cat([annual_sum, dry_severity, seasonality], dim=-1)
        climate_emb = self.macro_climate_mlp(climate_stats)

        # 3. Coordinates (if enabled)
        if self.use_coords:
            coord_emb = self.coord_encoder(coords)
            joint = torch.cat([coord_emb, topo_emb, climate_emb], dim=-1)
        else:
            joint = torch.cat([topo_emb, climate_emb], dim=-1)

        return self.fusion(joint)


class DisentangledAdaptiveGatingFusion(nn.Module):
    """
    Refactored Fusion Module (Addresses Issue 1):
    1. Applies separate, independent FiLM transformations to each branch:
       h'_s = (1 + Delta_gamma_s(h_e)) * h_s + beta_s(h_e)
       h'_t = (1 + Delta_gamma_t(h_e)) * h_t + beta_t(h_e)
       with parameters initialized near identity (Delta_gamma = 0, beta = 0).
    2. Adaptive gates act on clean, unmixed modulated streams.
    3. Learned modality gating handles sensor reliability gracefully.
    """
    def __init__(self, d_model: int, d_env: int, d_fused: int):
        super().__init__()
        self.d_model = d_model
        self.d_env = d_env
        self.d_fused = d_fused

        # Branch-specific FiLM generators
        self.film_gamma_s = nn.Linear(d_env, d_model)
        self.film_beta_s = nn.Linear(d_env, d_model)

        self.film_gamma_t = nn.Linear(d_env, d_model)
        self.film_beta_t = nn.Linear(d_env, d_model)

        # Stable identity initialization: gamma starts at 1.0, beta starts at 0.0
        nn.init.zeros_(self.film_gamma_s.weight); nn.init.zeros_(self.film_gamma_s.bias)
        nn.init.zeros_(self.film_beta_s.weight);  nn.init.zeros_(self.film_beta_s.bias)
        nn.init.zeros_(self.film_gamma_t.weight); nn.init.zeros_(self.film_gamma_t.bias)
        nn.init.zeros_(self.film_beta_t.weight);  nn.init.zeros_(self.film_beta_t.bias)

        # Adaptive Gating network
        self.gate_net = nn.Sequential(
            nn.Linear(2 * d_model + d_env, 64),
            nn.SiLU(),
            nn.Linear(64, 3),  # [g_spectral, g_temporal, g_env]
            nn.Softmax(dim=-1)
        )

        self.out_proj = nn.Sequential(
            nn.Linear(2 * d_model + d_env, d_fused),
            nn.LayerNorm(d_fused),
            nn.SiLU(),
            nn.Dropout(0.3)
        )

    def forward(
        self,
        h_spec: torch.Tensor,
        h_temp: torch.Tensor,
        h_env: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # 1. Independent branch-specific FiLM modulation with residual scaling (1 + delta)
        gamma_s = 1.0 + torch.tanh(self.film_gamma_s(h_env))
        beta_s = self.film_beta_s(h_env)
        h_spec_mod = gamma_s * h_spec + beta_s

        gamma_t = 1.0 + torch.tanh(self.film_gamma_t(h_env))
        beta_t = self.film_beta_t(h_env)
        h_temp_mod = gamma_t * h_temp + beta_t

        # 2. Calculate adaptive gates from modulated streams
        gate_input = torch.cat([h_spec_mod, h_temp_mod, h_env], dim=-1)
        gate_weights = self.gate_net(gate_input)  # (Batch, 3)

        w_s = gate_weights[:, 0:1]
        w_t = gate_weights[:, 1:2]
        w_e = gate_weights[:, 2:3]

        fused = torch.cat([w_s * h_spec_mod, w_t * h_temp_mod, w_e * h_env], dim=-1)
        z = self.out_proj(fused)

        return z, gate_weights


def compose_hierarchical_probabilities(stage1_logits: torch.Tensor, stage2_logits: torch.Tensor) -> torch.Tensor:
    """
    Addresses Issue 3:
    Formally composes Stage 1 and Stage 2 conditional probabilities into a coherent
    4-class probability distribution that mathematically sums to 1.0.
      P(paddy)     = p1
      P(corn)      = (1 - p1) * q_corn
      P(sugarcane) = (1 - p1) * q_sugarcane
      P(other)     = (1 - p1) * q_other
    Returns:
        probs_4class: (Batch, 4) in order [Padi, Jagung, Tebu, Lainnya]
    """
    # Stage 1: Padi (index 0) vs Others (index 1)
    s1_probs = F.softmax(stage1_logits, dim=-1)
    p_padi = s1_probs[:, 0:1]     # p1
    p_others = s1_probs[:, 1:2]   # (1 - p1)

    # Stage 2 conditional probabilities: [Jagung, Tebu, Lainnya] given Others
    q_stage2 = F.softmax(stage2_logits, dim=-1)  # (Batch, 3)
    p_upland = p_others * q_stage2               # (Batch, 3)

    # Coherent joint 4-class probabilities
    probs_4class = torch.cat([p_padi, p_upland], dim=-1)  # (Batch, 4)
    return probs_4class


class MultiTaskCommodityLoss(nn.Module):
    """
    Multi-Task Commodity Loss (Replaces 2-Stage Cascaded Loss):
    Directly optimizes the 4-class classification objective across all crops simultaneously,
    eliminating cascading gating errors while preserving the strong inductive bias of 
    paddy flooding through an auxiliary binary regularization head.

      L_total = L_4class(logits, y) + aux_weight * L_aux(aux_padi_logits, y_padi)

    Benefits:
      - 0% cascading error penalty: Non-padi crops (Jagung, Tebu) are never permanently
        gated or suppressed by a single mistake in Stage 1.
      - Calibrated probabilities across all 4 classes directly.
      - Auxiliary binary head acts as a regularizer for the shared latent representation.
    """
    def __init__(
        self,
        alpha_4c: Optional[torch.Tensor] = None,
        alpha_aux: Optional[torch.Tensor] = None,
        gamma: float = 1.5,
        aux_weight: float = 0.25
    ):
        super().__init__()
        self.alpha_4c = alpha_4c
        self.alpha_aux = alpha_aux
        self.gamma = gamma
        self.aux_weight = aux_weight

    def forward(
        self,
        logits_4class: torch.Tensor,
        aux_padi_logits: Optional[torch.Tensor],
        targets: torch.Tensor
    ) -> torch.Tensor:
        # 1. Primary 4-Class Multi-Class Focal Loss
        log_probs = F.log_softmax(logits_4class, dim=-1)
        probs = log_probs.exp()
        log_pt = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        focal_term = (1.0 - pt) ** self.gamma
        loss_4c = -focal_term * log_pt
        if self.alpha_4c is not None:
            loss_4c = loss_4c * self.alpha_4c.gather(0, targets)
        loss_primary = loss_4c.mean()

        # 2. Auxiliary Binary Focal Loss: Padi (0) vs. Others (1)
        if aux_padi_logits is not None and self.aux_weight > 0.0:
            targets_aux = (targets != 0).long()
            log_p_aux = F.log_softmax(aux_padi_logits, dim=-1)
            p_aux = log_p_aux.exp()
            log_pt_aux = log_p_aux.gather(1, targets_aux.unsqueeze(1)).squeeze(1)
            pt_aux = p_aux.gather(1, targets_aux.unsqueeze(1)).squeeze(1)
            focal_aux = (1.0 - pt_aux) ** self.gamma
            loss_aux_sample = -focal_aux * log_pt_aux
            if self.alpha_aux is not None:
                loss_aux_sample = loss_aux_sample * self.alpha_aux.gather(0, targets_aux)
            loss_aux = loss_aux_sample.mean()
            return loss_primary + self.aux_weight * loss_aux

        return loss_primary


class RefactoredTriModalModel(nn.Module):
    """
    Production-ready Refactored Tri-Modal Architecture for Agricultural Commodity Mapping.
    Revised to eliminate 2-Stage Cascaded Bottlenecks:
      1. Disentangled branch-specific FiLM modulation with residual identity init.
      2. Decoupled Optical vs SAR with per-month cloud quality weighting.
      3. Direct 4-Class Classification Head with Multi-Task Auxiliary Padi Regularization.
      4. Standardized Fourier coordinates with frequency dampening & coordinate ablation toggle.
      5. Non-overlapping macro-climatic summary statistics for the environmental branch.
    """
    def __init__(
        self,
        d_model: int = 64,
        d_env: int = 64,
        d_fused: int = 128,
        use_coords: bool = True,
        num_classes: int = 4,
        aux_padi_head: bool = True,
        hierarchical: bool = False  # Deprecated in favor of Direct Multi-Task Architecture
    ):
        super().__init__()
        self.num_classes = num_classes
        self.use_coords = use_coords
        self.aux_padi_head_enabled = aux_padi_head
        self.hierarchical = hierarchical

        # 1. Decoupled Radiometric Branch (Optical + SAR)
        self.radiometric_branch = DecoupledRadiometricBranch(
            optical_channels=10,
            sar_channels=2,
            d_model=d_model
        )

        # 2. Temporal Phenology Branch (Mamba3 / SSM)
        self.temporal_branch = TemporalMambaBranch(
            in_channels=13,
            d_model=d_model,
            d_state=64
        )

        # 3. Macro-Climatic Topography Branch (No redundant rainfall series)
        self.topo_climatic_branch = MacroClimaticTopoBranch(
            d_env=d_env,
            use_coords=use_coords,
            num_coord_freqs=4
        )

        # 4. Disentangled Adaptive Late Fusion
        self.fusion = DisentangledAdaptiveGatingFusion(
            d_model=d_model,
            d_env=d_env,
            d_fused=d_fused
        )

        # 5. Primary Direct 4-Class Classification Head (No Cascading Bottlenecks)
        self.multiclass_head = nn.Sequential(
            nn.Linear(d_fused, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes)
        )

        # 6. Auxiliary Binary Regularization Head (Padi vs Others)
        if self.aux_padi_head_enabled:
            self.aux_padi_head = nn.Sequential(
                nn.Linear(d_fused, 32),
                nn.SiLU(),
                nn.Linear(32, 2)
            )
        else:
            self.aux_padi_head = None

    def forward(
        self,
        x_optical: torch.Tensor,               # (Batch, 12, 10)
        x_sar: torch.Tensor,                   # (Batch, 12, 2)
        x_temp: torch.Tensor,                  # (Batch, 12, 13)
        coords: torch.Tensor,                  # (Batch, 2) normalized to [-1, 1]
        topo: torch.Tensor,                    # (Batch, 3) [DEM, Slope, Aspect]
        chirps_12m: torch.Tensor,              # (Batch, 12)
        monthly_optical_quality: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:

        # 1. Independent branch executions
        h_rad, _ = self.radiometric_branch(x_optical, x_sar, monthly_optical_quality)
        h_temp, _ = self.temporal_branch(x_temp)
        h_env = self.topo_climatic_branch(coords, topo, chirps_12m)

        # 2. Disentangled FiLM Modulation & Gating
        z, gate_weights = self.fusion(h_rad, h_temp, h_env)

        # 3. Direct Primary 4-Class Logits
        logits = self.multiclass_head(z)
        probs = F.softmax(logits, dim=-1)
        preds = logits.argmax(dim=-1)

        outputs = {
            "logits": logits,
            "probabilities": probs,
            "preds": preds,
            "z": z,
            "gate_weights": gate_weights,
            "h_rad": h_rad,
            "h_temp": h_temp,
            "h_env": h_env
        }

        # 4. Auxiliary Padi Regularization Head
        if self.aux_padi_head is not None:
            aux_logits = self.aux_padi_head(z)
            outputs["aux_padi_logits"] = aux_logits
            outputs["stage1_logits"] = aux_logits  # Backward compatibility
        else:
            outputs["aux_padi_logits"] = None

        # Backward compatibility for code expecting stage2_logits
        outputs["stage2_logits"] = logits[:, 1:]

        return outputs


# Maintain backward compatibility alias
TriModalKANMambaModel = RefactoredTriModalModel
