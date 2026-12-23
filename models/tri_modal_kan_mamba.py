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
    Prevents spatial memorization by using smooth, lower-frequency harmonics
    scaled over bounded [-1, 1] normalized coordinates.
    """
    def __init__(self, num_frequencies: int = 4):
        super().__init__()
        self.num_frequencies = num_frequencies
        freq_bands = 2.0 ** torch.arange(num_frequencies, dtype=torch.float32) * math.pi
        self.register_buffer("freq_bands", freq_bands)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        """
        coords: (Batch, 2) normalized to [-1, 1]
        Returns: (Batch, 4 * num_frequencies)
        """
        angles = coords.unsqueeze(-1) * self.freq_bands.view(1, 1, -1)
        sin_part = torch.sin(angles)
        cos_part = torch.cos(angles)
        emb = torch.cat([sin_part, cos_part], dim=-1)
        return emb.view(coords.size(0), -1)


class DecoupledRadiometricBranch(nn.Module):
    """
    Decoupled Radiometric Branch:
    Decouples Optical bands (cloud-vulnerable) from Sentinel-1 SAR (cloud-penetrating).
    Applies per-month optical quality weighting so that cloudy optical months are down-weighted
    without suppressing cloud-penetrating SAR backscatter.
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
        # Linear projection for SAR dual-polarization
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
        x_optical: torch.Tensor,                                # (Batch, 12, 10)
        x_sar: torch.Tensor,                                    # (Batch, 12, 2)
        monthly_optical_quality: Optional[torch.Tensor] = None  # (Batch, 12, 1) 1.0=clear, 0.0=cloud
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            h_rad: (Batch, d_model) - pooled radiometric embedding
            feat:  (Batch, 12, d_model) - monthly sequence of radiometric tokens
        """
        # 1. Optical non-linear representation
        opt_feat = self.optical_kan(x_optical)  # (Batch, 12, d_model // 2)

        # Attenuate cloud-contaminated optical observations
        if monthly_optical_quality is not None:
            opt_feat = opt_feat * monthly_optical_quality.clamp(min=0.1)

        # 2. SAR representation (unaffected by clouds)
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
    Temporal Phenology Branch using Mamba3 (Selective SSM).
    
    Addresses Issue A:
    Eliminates redundant duplication of optical and SAR inputs by:
    1) 'shared_tokens': Ingests the 12-month representation tokens extracted by the radiometric branch
       (concatenated with CHIRPS monthly rainfall). This eliminates re-encoding optical/SAR bands.
    2) 'raw': Fallback for standalone temporal ablation ingesting raw 13 features.
    """
    def __init__(
        self,
        in_channels: int = 65,       # d_model (64) + 1 (rainfall) by default in shared_tokens mode
        d_model: int = 64,
        d_state: int = 64,
        num_layers: int = 1,
        mode: str = "shared_tokens"  # "shared_tokens" or "raw"
    ):
        super().__init__()
        self.mode = mode
        self.d_model = d_model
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

    def forward(
        self,
        seq_input: torch.Tensor,
        chirps_12m: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.mode == "shared_tokens" and chirps_12m is not None:
            if chirps_12m.dim() == 2:
                chirps_12m = chirps_12m.unsqueeze(-1)  # (Batch, 12, 1)
            # Concatenate monthly rainfall to radiometric token representation
            seq_input = torch.cat([seq_input, chirps_12m], dim=-1)

        feat = self.in_proj(seq_input) + self.calendar_enc(12)

        for layer in self.layers:
            feat = feat + layer(feat)
        feat = self.norm(feat)

        att_weights = F.softmax(self.temporal_att(feat), dim=1)  # (Batch, 12, 1)
        h_temp = (feat * att_weights).sum(dim=1)                  # (Batch, d_model)
        return h_temp, feat


class MacroClimaticTopoBranch(nn.Module):
    """
    Environmental Branch (Addresses Issue C):
    1. Coordinates are bounded and smoothly encoded with lower frequency bands.
    2. Allows complete coordinate ablation via `use_coords=False`.
    3. Replaces overlapping monthly CHIRPS with non-redundant static macro-climatic summaries:
       - Annual Cumulative Rainfall
       - Dry-Season Severity (min consecutive 3-month rainfall)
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
            self.coord_encoder = None
            coord_dim = 0

        # Topography MLP (DEM, Slope, Aspect_sin, Aspect_cos = 4 dims)
        self.topo_mlp = nn.Sequential(
            nn.Linear(4, 32),
            nn.SiLU(),
            nn.Linear(32, 32)
        )

        # Macro-climate summary processor (3 statistical indicators)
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

        # 2. Extract macro-climatic summary metrics
        annual_sum = chirps_12m.sum(dim=-1, keepdim=True)
        padded = torch.cat([chirps_12m, chirps_12m[:, :2]], dim=-1)
        roll_3m = padded.unfold(dimension=-1, size=3, step=1).sum(dim=-1)
        dry_severity, _ = roll_3m.min(dim=-1, keepdim=True)
        seasonality = chirps_12m.std(dim=-1, keepdim=True) / (chirps_12m.mean(dim=-1, keepdim=True) + 1e-4)

        climate_stats = torch.cat([annual_sum, dry_severity, seasonality], dim=-1)
        climate_emb = self.macro_climate_mlp(climate_stats)

        # 3. Coordinates (if enabled)
        if self.use_coords and self.coord_encoder is not None:
            coord_emb = self.coord_encoder(coords)
            joint = torch.cat([coord_emb, topo_emb, climate_emb], dim=-1)
        else:
            joint = torch.cat([topo_emb, climate_emb], dim=-1)

        return self.fusion(joint)


class DisentangledAdaptiveGatingFusion(nn.Module):
    """
    Fusion Module (Addresses Issue A):
    1. Independent FiLM transformations for active branches.
    2. Adaptive gate network dynamically weights active branches.
    3. Supports 'both', 'radiometric_only', and 'temporal_only' branch configurations.
    """
    def __init__(self, d_model: int, d_env: int, d_fused: int, branch_mode: str = "both"):
        super().__init__()
        self.d_model = d_model
        self.d_env = d_env
        self.d_fused = d_fused
        self.branch_mode = branch_mode

        if self.branch_mode in ["both", "radiometric_only"]:
            self.film_gamma_s = nn.Linear(d_env, d_model)
            self.film_beta_s = nn.Linear(d_env, d_model)
            nn.init.zeros_(self.film_gamma_s.weight); nn.init.zeros_(self.film_gamma_s.bias)
            nn.init.zeros_(self.film_beta_s.weight);  nn.init.zeros_(self.film_beta_s.bias)

        if self.branch_mode in ["both", "temporal_only"]:
            self.film_gamma_t = nn.Linear(d_env, d_model)
            self.film_beta_t = nn.Linear(d_env, d_model)
            nn.init.zeros_(self.film_gamma_t.weight); nn.init.zeros_(self.film_gamma_t.bias)
            nn.init.zeros_(self.film_beta_t.weight);  nn.init.zeros_(self.film_beta_t.bias)

        n_branches = 2 if self.branch_mode == "both" else 1
        self.gate_net = nn.Sequential(
            nn.Linear(n_branches * d_model + d_env, 64),
            nn.SiLU(),
            nn.Linear(64, n_branches + 1),
            nn.Softmax(dim=-1)
        )

        self.out_proj = nn.Sequential(
            nn.Linear(n_branches * d_model + d_env, d_fused),
            nn.LayerNorm(d_fused),
            nn.SiLU(),
            nn.Dropout(0.3)
        )

    def forward(
        self,
        h_spec: Optional[torch.Tensor],
        h_temp: Optional[torch.Tensor],
        h_env: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.branch_mode == "both":
            assert h_spec is not None and h_temp is not None
            gamma_s = 1.0 + torch.tanh(self.film_gamma_s(h_env))
            beta_s = self.film_beta_s(h_env)
            h_spec_mod = gamma_s * h_spec + beta_s

            gamma_t = 1.0 + torch.tanh(self.film_gamma_t(h_env))
            beta_t = self.film_beta_t(h_env)
            h_temp_mod = gamma_t * h_temp + beta_t

            gate_input = torch.cat([h_spec_mod, h_temp_mod, h_env], dim=-1)
            gate_weights = self.gate_net(gate_input)  # (Batch, 3)

            w_s = gate_weights[:, 0:1]
            w_t = gate_weights[:, 1:2]
            w_e = gate_weights[:, 2:3]

            fused = torch.cat([w_s * h_spec_mod, w_t * h_temp_mod, w_e * h_env], dim=-1)
            z = self.out_proj(fused)
            return z, gate_weights

        elif self.branch_mode == "radiometric_only":
            assert h_spec is not None
            gamma_s = 1.0 + torch.tanh(self.film_gamma_s(h_env))
            beta_s = self.film_beta_s(h_env)
            h_spec_mod = gamma_s * h_spec + beta_s

            gate_input = torch.cat([h_spec_mod, h_env], dim=-1)
            gate_weights = self.gate_net(gate_input)  # (Batch, 2)
            w_s = gate_weights[:, 0:1]
            w_e = gate_weights[:, 1:2]

            fused = torch.cat([w_s * h_spec_mod, w_e * h_env], dim=-1)
            z = self.out_proj(fused)
            return z, gate_weights

        elif self.branch_mode == "temporal_only":
            assert h_temp is not None
            gamma_t = 1.0 + torch.tanh(self.film_gamma_t(h_env))
            beta_t = self.film_beta_t(h_env)
            h_temp_mod = gamma_t * h_temp + beta_t

            gate_input = torch.cat([h_temp_mod, h_env], dim=-1)
            gate_weights = self.gate_net(gate_input)  # (Batch, 2)
            w_t = gate_weights[:, 0:1]
            w_e = gate_weights[:, 1:2]

            fused = torch.cat([w_t * h_temp_mod, w_e * h_env], dim=-1)
            z = self.out_proj(fused)
            return z, gate_weights
        else:
            raise ValueError(f"Unknown branch_mode: {self.branch_mode}")


class CommodityLoss(nn.Module):
    """
    Addresses Issue B:
    Focal loss and auxiliary loss are not automatically better than standard Cross-Entropy.
    This loss module allows clean experimentation with:
      - loss_type='ce': Standard unweighted Cross-Entropy loss on 4 classes.
      - loss_type='weighted_ce': Cross-Entropy with balanced class weights.
      - loss_type='focal': Multi-class focal loss with focusing parameter gamma.
      - aux_weight=0.0: Disables auxiliary binary head, optimizing purely for 4-class accuracy.
      - aux_weight>0.0: Regularizes representation using auxiliary binary task (Padi vs Others).
    """
    def __init__(
        self,
        loss_type: str = "ce",                      # "ce", "weighted_ce", or "focal"
        alpha_4c: Optional[torch.Tensor] = None,
        alpha_aux: Optional[torch.Tensor] = None,
        gamma: float = 1.5,
        aux_weight: float = 0.0
    ):
        super().__init__()
        self.loss_type = loss_type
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
        # 1. Primary 4-Class Loss
        if self.loss_type == "ce":
            loss_primary = F.cross_entropy(logits_4class, targets)
        elif self.loss_type == "weighted_ce":
            loss_primary = F.cross_entropy(logits_4class, targets, weight=self.alpha_4c)
        elif self.loss_type == "focal":
            log_probs = F.log_softmax(logits_4class, dim=-1)
            probs = log_probs.exp()
            log_pt = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
            pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1)
            focal_term = (1.0 - pt) ** self.gamma
            loss_4c = -focal_term * log_pt
            if self.alpha_4c is not None:
                loss_4c = loss_4c * self.alpha_4c.gather(0, targets)
            loss_primary = loss_4c.mean()
        else:
            raise ValueError(f"Unknown loss_type: {self.loss_type}")

        # 2. Auxiliary Binary Loss: Padi (0) vs. Others (1)
        if aux_padi_logits is not None and self.aux_weight > 0.0:
            targets_aux = (targets != 0).long()
            if self.loss_type in ["ce", "weighted_ce"]:
                loss_aux = F.cross_entropy(aux_padi_logits, targets_aux, weight=self.alpha_aux)
            else:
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


def compose_hierarchical_probabilities(stage1_logits: torch.Tensor, stage2_logits: torch.Tensor) -> torch.Tensor:
    """Composes Stage 1 and Stage 2 conditional probabilities into joint 4-class probabilities."""
    s1_probs = F.softmax(stage1_logits, dim=-1)
    p_padi = s1_probs[:, 0:1]
    p_others = s1_probs[:, 1:2]
    q_stage2 = F.softmax(stage2_logits, dim=-1)
    p_upland = p_others * q_stage2
    return torch.cat([p_padi, p_upland], dim=-1)


# Backward compatibility alias
MultiTaskCommodityLoss = CommodityLoss


class RefactoredTriModalModel(nn.Module):
    """
    Production-ready Refactored Tri-Modal Architecture for Agricultural Commodity Mapping.
    Addresses:
      Issue A: Eliminates redundant duplication of radiometric features in the temporal branch.
               Supports 'both', 'radiometric_only', and 'temporal_only' branch configurations.
      Issue B: Uncoupled loss formulation, allowing clean Cross-Entropy baseline vs. Focal vs. Auxiliary.
      Issue C: Complete geographic coordinate ablation toggle (use_coords=False) to test spatial memorization.
    """
    def __init__(
        self,
        d_model: int = 64,
        d_env: int = 64,
        d_fused: int = 128,
        use_coords: bool = True,
        branch_mode: str = "both",                 # "both", "radiometric_only", "temporal_only"
        temporal_input_mode: str = "shared_tokens",# "shared_tokens", "raw"
        num_classes: int = 4,
        aux_padi_head: bool = False,               # Default False as recommended in Issue B
        hierarchical: bool = False
    ):
        super().__init__()
        self.num_classes = num_classes
        self.use_coords = use_coords
        self.branch_mode = branch_mode
        self.temporal_input_mode = temporal_input_mode
        self.aux_padi_head_enabled = aux_padi_head
        self.hierarchical = hierarchical

        # 1. Decoupled Radiometric Branch (Optical + SAR)
        if self.branch_mode in ["both", "radiometric_only"]:
            self.radiometric_branch = DecoupledRadiometricBranch(
                optical_channels=10,
                sar_channels=2,
                d_model=d_model
            )
        else:
            self.radiometric_branch = None

        # 2. Temporal Phenology Branch (Mamba3 / SSM) (Addresses Issue A)
        if self.branch_mode in ["both", "temporal_only"]:
            if self.branch_mode == "both" and self.temporal_input_mode == "shared_tokens":
                in_ch = d_model + 1  # Radiometric tokens (d_model) + monthly CHIRPS (1)
                mode = "shared_tokens"
            else:
                in_ch = 13  # Raw 10 optical + 2 SAR + 1 CHIRPS
                mode = "raw"

            self.temporal_branch = TemporalMambaBranch(
                in_channels=in_ch,
                d_model=d_model,
                d_state=64,
                mode=mode
            )
        else:
            self.temporal_branch = None

        # 3. Macro-Climatic Topography Branch (Addresses Issue C)
        self.topo_climatic_branch = MacroClimaticTopoBranch(
            d_env=d_env,
            use_coords=use_coords,
            num_coord_freqs=4
        )

        # 4. Disentangled Adaptive Late Fusion
        self.fusion = DisentangledAdaptiveGatingFusion(
            d_model=d_model,
            d_env=d_env,
            d_fused=d_fused,
            branch_mode=branch_mode
        )

        # 5. Primary Direct 4-Class Classification Head
        self.multiclass_head = nn.Sequential(
            nn.Linear(d_fused, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes)
        )

        # 6. Auxiliary Binary Regularization Head (Padi vs Others) (Issue B)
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

        h_rad, feat_rad = None, None
        h_temp, feat_temp = None, None

        # 1. Radiometric branch execution
        if self.radiometric_branch is not None:
            h_rad, feat_rad = self.radiometric_branch(x_optical, x_sar, monthly_optical_quality)

        # 2. Temporal branch execution (Non-redundant shared tokens)
        if self.temporal_branch is not None:
            if self.branch_mode == "both" and self.temporal_input_mode == "shared_tokens" and feat_rad is not None:
                h_temp, feat_temp = self.temporal_branch(feat_rad, chirps_12m)
            else:
                h_temp, feat_temp = self.temporal_branch(x_temp, None)

        # 3. Macro-climatic topography branch (Issue C)
        h_env = self.topo_climatic_branch(coords, topo, chirps_12m)

        # 4. Late Fusion
        z, gate_weights = self.fusion(h_rad, h_temp, h_env)

        # 5. Direct Primary 4-Class Logits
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

        # 6. Auxiliary Padi Regularization Head
        if self.aux_padi_head is not None:
            aux_logits = self.aux_padi_head(z)
            outputs["aux_padi_logits"] = aux_logits
            outputs["stage1_logits"] = aux_logits
        else:
            outputs["aux_padi_logits"] = None

        outputs["stage2_logits"] = logits[:, 1:]
        return outputs


# Maintain backward compatibility alias
TriModalKANMambaModel = RefactoredTriModalModel


class StreamlinedTriModalModel(nn.Module):
    """
    Streamlined Tri-Modal Architecture:
    1. Radiometric branch:
       Optical (10) + SAR (2) -> FastKAN -> 64-dimensional embedding
    2. Phenology branch:
       Monthly sequence (13) -> Mamba SSM -> 64-dimensional embedding
    3. Environmental branch:
       Fourier coordinates + terrain (DEM, Slope, Aspect) + climate summaries -> 32-dimensional embedding
    4. Concatenation:
       (64 + 64 + 32 = 160)
    5. One small classifier:
       (160 -> 64 -> 4) with Cross-Entropy loss
    """
    def __init__(
        self,
        d_rad: int = 64,
        d_pheno: int = 64,
        d_env: int = 32,
        num_classes: int = 4,
        use_coords: bool = True,
        num_coord_freqs: int = 4
    ):
        super().__init__()
        self.d_rad = d_rad
        self.d_pheno = d_pheno
        self.d_env = d_env
        self.use_coords = use_coords

        # ── 1. Radiometric branch: Optical + SAR -> FastKAN -> 64d ──
        # Optical (10) + SAR (2) = 12 channels
        self.rad_kan = FastKANLayer(input_dim=12, output_dim=d_rad, num_grids=8)
        self.rad_pool = nn.Linear(d_rad, 1)  # Attention pooling across 12 months

        # ── 2. Phenology branch: Monthly sequence -> Mamba -> 64d ──
        # Monthly sequence of 13 features (10 optical + 2 SAR + 1 CHIRPS rainfall)
        self.pheno_proj = nn.Linear(13, d_pheno)
        self.calendar_enc = CalendarPositionalEncoding(d_pheno)
        self.pheno_mamba = MambaBlock(d_model=d_pheno, d_state=d_pheno)
        self.pheno_norm = nn.LayerNorm(d_pheno)
        self.pheno_pool = nn.Linear(d_pheno, 1)

        # ── 3. Environmental branch: Coords + terrain + climate -> 32d ──
        if self.use_coords:
            self.coord_encoder = BoundedFourierCoordinateEncoding(num_frequencies=num_coord_freqs)
            coord_dim = 4 * num_coord_freqs
        else:
            self.coord_encoder = None
            coord_dim = 0

        # Terrain: DEM, Slope, sin(aspect), cos(aspect) = 4 dims
        # Climate summaries: Annual sum, Dry season min, Seasonality CV = 3 dims
        env_in_dim = coord_dim + 4 + 3
        self.env_mlp = nn.Sequential(
            nn.Linear(env_in_dim, d_env),
            nn.LayerNorm(d_env),
            nn.SiLU(),
            nn.Linear(d_env, d_env)
        )

        # ── 4 & 5. Concatenation (64 + 64 + 32 = 160) -> Small Classifier (160 -> 64 -> 4) ──
        fused_dim = d_rad + d_pheno + d_env  # 64 + 64 + 32 = 160
        self.classifier = nn.Sequential(
            nn.Linear(fused_dim, 64),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes)
        )

    def forward(
        self,
        x_optical: torch.Tensor,               # (Batch, 12, 10)
        x_sar: torch.Tensor,                   # (Batch, 12, 2)
        x_temp: torch.Tensor,                  # (Batch, 12, 13)
        coords: torch.Tensor,                  # (Batch, 2)
        topo: torch.Tensor,                    # (Batch, 3)
        chirps_12m: torch.Tensor,              # (Batch, 12)
        monthly_optical_quality: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:

        # 1. Radiometric branch: Optical + SAR -> FastKAN -> 64d
        rad_input = torch.cat([x_optical, x_sar], dim=-1)  # (Batch, 12, 12)
        if monthly_optical_quality is not None:
            rad_input[:, :, :10] = rad_input[:, :, :10] * monthly_optical_quality.clamp(min=0.1)

        rad_seq = self.rad_kan(rad_input)  # (Batch, 12, 64)
        rad_weights = F.softmax(self.rad_pool(rad_seq), dim=1)  # (Batch, 12, 1)
        h_rad = (rad_seq * rad_weights).sum(dim=1)              # (Batch, 64)

        # 2. Phenology branch: Monthly sequence -> Mamba -> 64d
        pheno_seq = self.pheno_proj(x_temp) + self.calendar_enc(12)  # (Batch, 12, 64)
        pheno_seq = self.pheno_norm(pheno_seq + self.pheno_mamba(pheno_seq))
        pheno_weights = F.softmax(self.pheno_pool(pheno_seq), dim=1)  # (Batch, 12, 1)
        h_pheno = (pheno_seq * pheno_weights).sum(dim=1)              # (Batch, 64)

        # 3. Environmental branch: Coords + terrain + climate -> 32d
        dem = topo[:, 0:1]
        slope = topo[:, 1:2]
        aspect_rad = topo[:, 2:3] * (math.pi / 180.0)
        topo_feat = torch.cat([dem, slope, torch.sin(aspect_rad), torch.cos(aspect_rad)], dim=1)

        annual_sum = chirps_12m.sum(dim=-1, keepdim=True)
        padded = torch.cat([chirps_12m, chirps_12m[:, :2]], dim=-1)
        roll_3m = padded.unfold(dimension=-1, size=3, step=1).sum(dim=-1)
        dry_severity, _ = roll_3m.min(dim=-1, keepdim=True)
        seasonality = chirps_12m.std(dim=-1, keepdim=True) / (chirps_12m.mean(dim=-1, keepdim=True) + 1e-4)
        climate_feat = torch.cat([annual_sum, dry_severity, seasonality], dim=1)

        if self.use_coords and self.coord_encoder is not None:
            coord_emb = self.coord_encoder(coords)
            env_input = torch.cat([coord_emb, topo_feat, climate_feat], dim=-1)
        else:
            env_input = torch.cat([topo_feat, climate_feat], dim=-1)

        h_env = self.env_mlp(env_input)  # (Batch, 32)

        # 4. Concatenation: 64 + 64 + 32 = 160
        fused = torch.cat([h_rad, h_pheno, h_env], dim=-1)  # (Batch, 160)

        # 5. One small classifier: 160 -> 64 -> 4
        logits = self.classifier(fused)  # (Batch, 4)
        probs = F.softmax(logits, dim=-1)
        preds = logits.argmax(dim=-1)

        return {
            "logits": logits,
            "probabilities": probs,
            "preds": preds,
            "fused": fused,
            "h_rad": h_rad,
            "h_pheno": h_pheno,
            "h_env": h_env,
            "aux_padi_logits": None
        }


# Compact alias
CompactTriModalKANMamba = StreamlinedTriModalModel


class SpatialEnvRouter(nn.Module):
    """
    Spatial-Environmental Router for Geographic Mixture-of-Experts.
    Routes samples using smooth environmental-spatial embeddings (h_env)
    and optional optical quality summary statistics (defaults to constants when omitted).
    """
    def __init__(self, d_env: int = 64, num_experts: int = 4, top_k: int = 2):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.net = nn.Sequential(
            nn.LayerNorm(d_env + 3),
            nn.Linear(d_env + 3, 32),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(32, num_experts)
        )

    def forward(
        self,
        h_env: torch.Tensor,
        monthly_optical_quality: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if monthly_optical_quality is None:
            q_mean = torch.ones(h_env.size(0), 1, device=h_env.device, dtype=h_env.dtype)
            q_min = q_mean
            q_std = torch.zeros_like(q_mean)
        else:
            q = monthly_optical_quality.squeeze(-1)  # (B, 12)
            q_mean = q.mean(dim=1, keepdim=True)
            q_min = q.min(dim=1, keepdim=True).values
            q_std = q.std(dim=1, unbiased=False, keepdim=True)

        router_in = torch.cat([h_env, q_mean, q_min, q_std], dim=-1)  # (B, d_env + 3)
        logits = self.net(router_in)  # (B, K)

        if self.training:
            logits = logits + 0.1 * torch.randn_like(logits)

        probs_full = F.softmax(logits, dim=-1)  # (B, K)

        # Top-k sparse gating
        top_vals, top_idx = torch.topk(logits, k=self.top_k, dim=-1)
        top_weights = F.softmax(top_vals, dim=-1)  # (B, k)
        sparse_weights = torch.zeros_like(probs_full)
        sparse_weights.scatter_(1, top_idx, top_weights)

        # Switch-style load balancing loss: K * sum(f_i * P_i)
        dispatch_mask = torch.zeros_like(probs_full)
        dispatch_mask.scatter_(1, top_idx[:, :1], 1.0)
        f_i = dispatch_mask.mean(dim=0)
        p_i = probs_full.mean(dim=0)
        balance_loss = self.num_experts * torch.sum(f_i * p_i)

        return sparse_weights, probs_full, balance_loss


GeoCloudRouter = SpatialEnvRouter


class GeoMoETriModalModel(nn.Module):
    """
    Geographic Mixture-of-Experts Tri-Modal KAN-Mamba:
    Shared FastKAN + Mamba3 + Environmental-Spatial backbone feeding K=4
    specialized expert heads gated by an Agro-Climatic & Cloud-Aware Router.
    """
    def __init__(
        self,
        d_model: int = 64,
        d_env: int = 64,
        d_fused: int = 128,
        num_experts: int = 4,
        top_k: int = 2,
        num_classes: int = 4,
        use_coords: bool = True,
        aux_padi_head: bool = False
    ):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.radiometric_branch = DecoupledRadiometricBranch(
            optical_channels=10, sar_channels=2, d_model=d_model
        )
        self.temporal_branch = TemporalMambaBranch(
            in_channels=d_model + 1, d_model=d_model, d_state=64, num_layers=1, mode="shared_tokens"
        )
        self.topo_climatic_branch = MacroClimaticTopoBranch(
            d_env=d_env, use_coords=use_coords, num_coord_freqs=4
        )
        self.fusion = DisentangledAdaptiveGatingFusion(
            d_model=d_model, d_env=d_env, d_fused=d_fused, branch_mode="both"
        )
        self.geo_router = SpatialEnvRouter(d_env=d_env, num_experts=num_experts, top_k=top_k)
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_fused, d_fused // 2),
                nn.LayerNorm(d_fused // 2),
                nn.SiLU(),
                nn.Dropout(0.2),
                nn.Linear(d_fused // 2, num_classes)
            )
            for _ in range(num_experts)
        ])
        self.aux_padi_head = nn.Linear(d_fused, 2) if aux_padi_head else None

    def forward(
        self,
        x_optical: torch.Tensor,
        x_sar: torch.Tensor,
        x_temp: torch.Tensor,
        coords: torch.Tensor,
        topo: torch.Tensor,
        chirps_12m: torch.Tensor,
        monthly_optical_quality: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        h_rad, feat_rad = self.radiometric_branch(x_optical, x_sar, monthly_optical_quality)
        h_temp, _ = self.temporal_branch(feat_rad, chirps_12m)
        h_env = self.topo_climatic_branch(coords, topo, chirps_12m)
        z, gate_weights = self.fusion(h_rad, h_temp, h_env)

        expert_weights, router_probs, balance_loss = self.geo_router(h_env, monthly_optical_quality)
        expert_logits = torch.stack([exp(z) for exp in self.experts], dim=1)  # (B, K, C)
        logits = torch.sum(expert_weights.unsqueeze(-1) * expert_logits, dim=1)  # (B, C)

        probs = F.softmax(logits, dim=-1)
        preds = logits.argmax(dim=-1)

        return {
            "logits": logits,
            "probabilities": probs,
            "preds": preds,
            "z": z,
            "gate_weights": gate_weights,
            "expert_weights": expert_weights,
            "router_probs": router_probs,
            "balance_loss": balance_loss,
            "aux_padi_logits": self.aux_padi_head(z) if self.aux_padi_head is not None else None,
        }


class CompactGeoMoEModel(nn.Module):
    """
    Option B: Compact Geo-MoE + Tabular Residual Skip.
    Uses the lightweight StreamlinedTriModal backbone (FastKAN + Mamba + MacroClimaticTopo)
    plus a direct 161-feature tabular residual skip branch, gated by SpatialEnvRouter.
    """
    def __init__(
        self,
        d_rad: int = 64,
        d_pheno: int = 64,
        d_env: int = 32,
        d_skip: int = 32,
        num_experts: int = 4,
        top_k: int = 2,
        num_classes: int = 4,
        use_coords: bool = True,
    ):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k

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

        # 4. Tabular residual skip branch (161 flattened normalized features -> d_skip)
        self.tabular_skip = nn.Sequential(
            nn.LayerNorm(161),
            nn.Linear(161, d_skip),
            nn.SiLU(),
            nn.Dropout(0.1),
        )

        d_fused = d_rad + d_pheno + d_env + d_skip  # 192
        self.geo_router = SpatialEnvRouter(d_env=d_env, num_experts=num_experts, top_k=top_k)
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

    def forward(
        self,
        x_optical: torch.Tensor,
        x_sar: torch.Tensor,
        x_temp: torch.Tensor,
        coords: torch.Tensor,
        topo: torch.Tensor,
        chirps_12m: torch.Tensor,
        monthly_optical_quality: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        # Radiometric
        rad_in = torch.cat([x_optical, x_sar], dim=-1)
        if monthly_optical_quality is not None:
            rad_in = rad_in.clone()
            rad_in[:, :, :10] = rad_in[:, :, :10] * monthly_optical_quality.clamp(min=0.1)
        rad_seq = self.rad_kan(rad_in)
        rad_w = F.softmax(self.rad_pool(rad_seq), dim=1)
        h_rad = (rad_seq * rad_w).sum(dim=1)

        # Phenology
        pheno_seq = self.pheno_proj(x_temp) + self.calendar_enc(12)
        pheno_seq = self.pheno_norm(pheno_seq + self.pheno_mamba(pheno_seq))
        pheno_w = F.softmax(self.pheno_pool(pheno_seq), dim=1)
        h_pheno = (pheno_seq * pheno_w).sum(dim=1)

        # Environmental-Spatial
        h_env = self.env_branch(coords, topo, chirps_12m)

        # Tabular skip (161-D: optical 120 + sar 24 + chirps 12 + topo 3 + coords 2)
        x_flat = torch.cat([
            x_optical.reshape(x_optical.size(0), -1),
            x_sar.reshape(x_sar.size(0), -1),
            chirps_12m,
            topo,
            coords,
        ], dim=-1)
        h_skip = self.tabular_skip(x_flat)

        z = torch.cat([h_rad, h_pheno, h_env, h_skip], dim=-1)
        expert_weights, router_probs, balance_loss = self.geo_router(h_env, monthly_optical_quality)
        expert_logits = torch.stack([exp(z) for exp in self.experts], dim=1)
        logits = torch.sum(expert_weights.unsqueeze(-1) * expert_logits, dim=1)
        probs = F.softmax(logits, dim=-1)
        preds = logits.argmax(dim=-1)

        return {
            "logits": logits,
            "probabilities": probs,
            "preds": preds,
            "z": z,
            "expert_weights": expert_weights,
            "router_probs": router_probs,
            "balance_loss": balance_loss,
            "aux_padi_logits": None,
        }


class DifferentiableTreeExpert(nn.Module):
    """
    End-to-end differentiable Oblivious Decision Tree Ensemble (NODE-style) expert.
    Computes num_trees oblivious trees of depth `depth` in parallel over input z.
    """
    def __init__(self, in_dim: int = 192, num_trees: int = 8, depth: int = 4, num_classes: int = 4, dropout: float = 0.15):
        super().__init__()
        self.num_trees = num_trees
        self.depth = depth
        self.num_leaves = 2 ** depth
        self.norm = nn.LayerNorm(in_dim)
        self.drop = nn.Dropout(dropout)
        # Learnable split projections for (num_trees * depth) split nodes
        self.split_proj = nn.Linear(in_dim, num_trees * depth)
        self.log_temp = nn.Parameter(torch.zeros(num_trees * depth))
        # Learnable leaf class logits: (num_trees, num_leaves, num_classes)
        self.leaf_logits = nn.Parameter(torch.randn(num_trees, self.num_leaves, num_classes) * 0.02)
        self.tree_weights = nn.Parameter(torch.ones(num_trees) / num_trees)

        # Precompute binary leaf path mask: (num_leaves, depth) in {0, 1}
        bits = []
        for leaf in range(self.num_leaves):
            bits.append([(leaf >> d) & 1 for d in range(depth)])
        self.register_buffer("leaf_bits", torch.tensor(bits, dtype=torch.float32))  # (L, D)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        B = z.size(0)
        z_n = self.drop(self.norm(z))
        temp = torch.exp(self.log_temp).clamp(0.1, 5.0).view(1, -1)
        # p_right: (B, T, D)
        p_right = torch.sigmoid(self.split_proj(z_n) / temp).view(B, self.num_trees, self.depth)
        p_left = 1.0 - p_right

        # Compute leaf probabilities: prod_d (p_right^bit * p_left^(1-bit))
        # Expand to (B, T, L, D)
        bits = self.leaf_bits.view(1, 1, self.num_leaves, self.depth)
        pr = p_right.unsqueeze(2)
        pl = p_left.unsqueeze(2)
        node_probs = bits * pr + (1.0 - bits) * pl + 1e-8
        leaf_probs = torch.prod(node_probs, dim=-1)  # (B, T, L)

        # Tree outputs: (B, T, C)
        tree_out = torch.einsum("btl,tlc->btc", leaf_probs, self.leaf_logits)
        tw = F.softmax(self.tree_weights, dim=0).view(1, self.num_trees, 1)
        return (tree_out * tw).sum(dim=1)  # (B, C)


class CompactGeoMoESoftTreeModel(CompactGeoMoEModel):
    """
    Prototype #3: Single-stage end-to-end PyTorch Geo-MoE with Differentiable
    Oblivious Soft-Tree Ensemble Experts inside Stream 1.
    """
    def __init__(
        self,
        d_rad: int = 64,
        d_pheno: int = 64,
        d_env: int = 32,
        d_skip: int = 32,
        num_experts: int = 4,
        top_k: int = 2,
        num_trees: int = 8,
        tree_depth: int = 4,
        num_classes: int = 4,
        use_coords: bool = True,
    ):
        super().__init__(
            d_rad=d_rad, d_pheno=d_pheno, d_env=d_env, d_skip=d_skip,
            num_experts=num_experts, top_k=top_k, num_classes=num_classes, use_coords=use_coords
        )
        d_fused = d_rad + d_pheno + d_env + d_skip
        self.experts = nn.ModuleList([
            DifferentiableTreeExpert(
                in_dim=d_fused, num_trees=num_trees, depth=tree_depth, num_classes=num_classes
            )
            for _ in range(num_experts)
        ])


class MinimalGeoMoEModel(nn.Module):
    """
    Minimal Geo-MoE (Zero FiLM, Single Spatiotemporal Trunk):
    1. Spatiotemporal Trunk: FastKAN(13->64) + CalendarPosEnc + MambaBlock(64) + AttentionPool -> h_st (64d)
    2. Environmental-Spatial Context: MacroClimaticTopoBranch -> h_env (32d)
    3. Tabular Residual Skip: LayerNorm(161) -> Linear(32) -> SiLU -> h_skip (32d)
    4. SpatialEnvRouter(h_env) -> Top-2 over K=4 Experts (128 -> 64 -> 4)
    """
    def __init__(
        self,
        d_st: int = 64,
        d_env: int = 32,
        d_skip: int = 32,
        num_experts: int = 4,
        top_k: int = 2,
        num_classes: int = 4,
        use_coords: bool = True,
    ):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k

        # 1. Single Spatiotemporal Trunk (10 optical + 2 SAR + 1 CHIRPS = 13)
        self.st_kan = FastKANLayer(input_dim=13, output_dim=d_st, num_grids=8)
        self.calendar_enc = CalendarPositionalEncoding(d_st)
        self.st_mamba = MambaBlock(d_model=d_st, d_state=16, d_conv=4, expand=2)
        self.st_norm = nn.LayerNorm(d_st)
        self.st_pool = nn.Linear(d_st, 1)

        # 2. Environmental-Spatial Context
        self.env_branch = MacroClimaticTopoBranch(
            d_env=d_env, use_coords=use_coords, num_coord_freqs=4
        )

        # 3. Tabular Residual Skip
        self.tabular_skip = nn.Sequential(
            nn.LayerNorm(161),
            nn.Linear(161, d_skip),
            nn.SiLU(),
            nn.Dropout(0.1),
        )

        # 4. SpatialEnvRouter & 4 Lightweight Experts
        d_fused = d_st + d_env + d_skip  # 128
        self.geo_router = SpatialEnvRouter(d_env=d_env, num_experts=num_experts, top_k=top_k)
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

    def forward(
        self,
        x_optical: torch.Tensor,
        x_sar: torch.Tensor,
        x_temp: torch.Tensor,
        coords: torch.Tensor,
        topo: torch.Tensor,
        chirps_12m: torch.Tensor,
        monthly_optical_quality: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        # Down-weight cloudy optical channels inside x_temp (13 = 10 opt + 2 sar + 1 rain)
        st_in = x_temp
        if monthly_optical_quality is not None:
            st_in = x_temp.clone()
            st_in[:, :, :10] = st_in[:, :, :10] * monthly_optical_quality.clamp(min=0.1)

        st_seq = self.st_kan(st_in) + self.calendar_enc(12)
        st_seq = self.st_norm(st_seq + self.st_mamba(st_seq))
        st_w = F.softmax(self.st_pool(st_seq), dim=1)
        h_st = (st_seq * st_w).sum(dim=1)

        h_env = self.env_branch(coords, topo, chirps_12m)

        x_flat = torch.cat([
            x_optical.reshape(x_optical.size(0), -1),
            x_sar.reshape(x_sar.size(0), -1),
            chirps_12m,
            topo,
            coords,
        ], dim=-1)
        h_skip = self.tabular_skip(x_flat)

        z = torch.cat([h_st, h_env, h_skip], dim=-1)  # (B, 128)
        expert_weights, router_probs, balance_loss = self.geo_router(h_env, monthly_optical_quality)
        expert_logits = torch.stack([exp(z) for exp in self.experts], dim=1)
        logits = torch.sum(expert_weights.unsqueeze(-1) * expert_logits, dim=1)
        probs = F.softmax(logits, dim=-1)
        preds = logits.argmax(dim=-1)

        return {
            "logits": logits,
            "probabilities": probs,
            "preds": preds,
            "z": z,
            "expert_weights": expert_weights,
            "router_probs": router_probs,
            "balance_loss": balance_loss,
            "aux_padi_logits": None,
        }
