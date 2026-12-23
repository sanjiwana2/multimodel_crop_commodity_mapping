import torch
import torch.nn as nn
from typing import Dict, Type


class CNN1D(nn.Module):
    """
    Pure 1D Convolutional Neural Network.
    Reference: split save_cnn1d_training_improved_3_spatial.ipynb
    Input: (batch, n_features) -> unsqueeze -> (batch, 1, n_features)
    """
    def __init__(self, input_size: int, num_classes: int):
        super().__init__()
        self.conv_block = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(2),
        )
        # Compute flatten size automatically
        dummy = torch.zeros(1, 1, input_size)
        flat_size = self.conv_block(dummy).view(1, -1).shape[1]

        self.fc = nn.Sequential(
            nn.Linear(flat_size, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L) -> (B, 1, L)
        if x.dim() == 2:
            x = x.unsqueeze(1)
        x = self.conv_block(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)


class CNN1D_LSTM_ATT(nn.Module):
    """
    Hybrid 1D-CNN + LSTM + Temporal Attention.
    Reference: split save_cnn1d_training_improved_3_spatial.ipynb
    Captures localized spectral/band combinations (CNN) + long-range temporal phenology (LSTM)
    + adaptive timestep weighting (Attention).
    """
    def __init__(
        self,
        input_size: int,
        num_classes: int,
        lstm_hidden: int = 64,
        lstm_layers: int = 1
    ):
        super().__init__()
        self.conv_block = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.lstm = nn.LSTM(
            input_size=64,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
        )
        # Attention layer over timesteps
        self.att_w = nn.Linear(lstm_hidden, 1)

        self.fc = nn.Sequential(
            nn.Linear(lstm_hidden, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(1)                   # (B, 1, L)
        x = self.conv_block(x)                  # (B, 64, T)
        x = x.permute(0, 2, 1)                  # (B, T, 64)
        x, _ = self.lstm(x)                     # (B, T, H)
        # Attention
        score = self.att_w(x).squeeze(-1)        # (B, T)
        alpha = torch.softmax(score, dim=1)      # (B, T)
        ctx = (alpha.unsqueeze(-1) * x).sum(1)   # (B, H)
        return self.fc(ctx)


DEEP_ARCHITECTURES: Dict[str, Type[nn.Module]] = {
    "CNN1D": CNN1D,
    "CNN1D_LSTM_ATT": CNN1D_LSTM_ATT,
}


def get_deep_model(arch_name: str, input_size: int, num_classes: int) -> nn.Module:
    """Factory function to instantiate deep learning models by name."""
    if arch_name not in DEEP_ARCHITECTURES:
        raise ValueError(f"Unknown deep architecture '{arch_name}'. Choose from: {list(DEEP_ARCHITECTURES.keys())}")
    return DEEP_ARCHITECTURES[arch_name](input_size=input_size, num_classes=num_classes)
