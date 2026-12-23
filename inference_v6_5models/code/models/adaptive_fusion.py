import torch
import torch.nn as nn


class TrainableProbabilityFusion(nn.Module):
    """L2: Global trainable scalar lambda constrained via sigmoid(theta)."""

    def __init__(self, initial_lambda: float = 0.10):
        super().__init__()
        init_t = torch.tensor(float(initial_lambda)).clamp(1e-4, 1.0 - 1e-4)
        self.theta = nn.Parameter(torch.logit(init_t))

    def forward(self, p_gb: torch.Tensor, p_moe: torch.Tensor):
        lam = torch.sigmoid(self.theta)
        p_final = (1.0 - lam) * p_gb + lam * p_moe
        return p_final, lam


class ClassAdaptiveFusion(nn.Module):
    """L3: Class-specific trainable lambda vector [lambda_0..lambda_{C-1}] with renormalization."""

    def __init__(self, num_classes: int = 4, initial_lambda: float = 0.10):
        super().__init__()
        initial = torch.full((num_classes,), float(initial_lambda)).clamp(1e-4, 1.0 - 1e-4)
        self.theta = nn.Parameter(torch.logit(initial))

    def forward(self, p_gb: torch.Tensor, p_moe: torch.Tensor):
        lam = torch.sigmoid(self.theta)  # (C,)
        q = (1.0 - lam) * p_gb + lam * p_moe
        p_final = q / (q.sum(dim=1, keepdim=True) + 1e-8)
        return p_final, lam


def build_fusion_features(p_gb: torch.Tensor, p_moe: torch.Tensor, w_moe: torch.Tensor) -> torch.Tensor:
    """16-D input: P_GB (4) + P_MoE (4) + W_MoE (4) + |P_GB - P_MoE| (4)."""
    diff = torch.abs(p_gb - p_moe)
    return torch.cat([p_gb, p_moe, w_moe, diff], dim=-1)


class SampleAdaptiveFusion(nn.Module):
    """L4: Sample-adaptive scalar lambda(x) predicted by a lightweight MLP."""

    def __init__(self, in_dim: int = 16, initial_lambda: float = 0.10):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
        )
        init_bias = torch.logit(torch.tensor(float(initial_lambda)).clamp(1e-4, 1.0 - 1e-4))
        nn.init.constant_(self.mlp[-1].bias, float(init_bias))

    def forward(self, p_gb: torch.Tensor, p_moe: torch.Tensor, w_moe: torch.Tensor):
        h = build_fusion_features(p_gb, p_moe, w_moe)
        lam = torch.sigmoid(self.mlp(h))  # (B, 1)
        p_final = (1.0 - lam) * p_gb + lam * p_moe
        return p_final, lam.squeeze(-1)


class SampleClassAdaptiveFusion(nn.Module):
    """L5: Sample-and-class adaptive lambda_c(x) predicted by a shared lightweight MLP."""

    def __init__(self, in_dim: int = 16, num_classes: int = 4, initial_lambda: float = 0.10):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, num_classes),
        )
        init_bias = torch.logit(torch.tensor(float(initial_lambda)).clamp(1e-4, 1.0 - 1e-4))
        nn.init.constant_(self.mlp[-1].bias, float(init_bias))

    def forward(self, p_gb: torch.Tensor, p_moe: torch.Tensor, w_moe: torch.Tensor):
        h = build_fusion_features(p_gb, p_moe, w_moe)
        lam = torch.sigmoid(self.mlp(h))  # (B, C)
        q = (1.0 - lam) * p_gb + lam * p_moe
        p_final = q / (q.sum(dim=1, keepdim=True) + 1e-8)
        return p_final, lam
