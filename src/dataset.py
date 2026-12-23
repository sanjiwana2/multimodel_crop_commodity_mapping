import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Tuple, Dict, List, Optional, Any

class CommodityDataset(Dataset):
    """
    Refactored PyTorch Dataset for Multi-Modal Agricultural Commodity Mapping.
    Splits the 161 features cleanly into decoupled modalities:
      - x_optical: (12, 10) - Optical bands + Vegetation/Water indices
      - x_sar:     (12, 2)  - Sentinel-1 dual-polarization (VV, VH)
      - x_temp:    (12, 13) - Full temporal sequence (Optical + SAR + CHIRPS)
      - coords:    (2,)     - Normalized [Latitude, Longitude] bounded to [-1, 1]
      - topo:      (3,)     - Normalized [DEM, Slope, Aspect]
      - chirps:    (12,)    - [CHIRPS_m1 ... CHIRPS_m12]
      - optical_quality: (12, 1) - Per-month optical validity (1.0 = clear, 0.0 = cloud)
      - label:     scalar   - 0-indexed (0: Padi, 1: Jagung, 2: Tebu, 3: Lainnya)
    """
    def __init__(
        self,
        df: pd.DataFrame,
        is_training: bool = True,
        stats: Optional[Dict[str, Any]] = None
    ):
        super().__init__()
        self.df = df.copy().reset_index(drop=True)
        self.is_training = is_training

        # Clean label anomalies
        self.clean_labels()

        self.months = [f"m{i}" for i in range(1, 13)]
        self.optical_bands = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A"]
        self.index_bands = ["NDVI", "NDWI"]
        self.sar_bands = ["VV", "VH"]

        (
            self.x_optical,
            self.x_sar,
            self.x_temp,
            self.coords,
            self.topo,
            self.chirps,
            self.optical_quality,
            self.stats
        ) = self._extract_features(stats)

        self.labels = self.df["label"].values.astype(np.int64)
        self.fids = self.df["fid"].values if "fid" in self.df.columns else np.arange(len(self.df))
        self.grid_ids = self.df["id"].values if "id" in self.df.columns else np.zeros(len(self.df))

    def clean_labels(self):
        """Fix typographical anomalies identified in data analysis."""
        if "Komoditas" in self.df.columns:
            self.df["Komoditas"] = self.df["Komoditas"].astype(str).str.strip().str.replace('\xc2', '', regex=False).str.replace('\xa0', '', regex=False)
            typo_map = {
                "Jaqung": "Jagung",
                "Jagung\xa0": "Jagung",
                "Lainn1": "Lainnya"
            }
            self.df["Komoditas"] = self.df["Komoditas"].replace(typo_map)
            label_map = {"Padi": 0, "Jagung": 1, "Tebu": 2, "Lainnya": 3}

            if "Kode" in self.df.columns and self.df["Kode"].notna().all():
                self.df["label"] = self.df["Kode"].astype(int) - 1
            else:
                self.df["label"] = self.df["Komoditas"].map(label_map)
                self.df = self.df[self.df["label"].notna()].copy().reset_index(drop=True)
                self.df["label"] = self.df["label"].astype(int)

    def _extract_features(self, stats: Optional[Dict]) -> Tuple:
        n = len(self.df)

        # 1. Optical & Indices: (N, 12, 10)
        opt_channels = self.optical_bands + self.index_bands
        opt_data = np.zeros((n, 12, len(opt_channels)), dtype=np.float32)
        opt_quality = np.ones((n, 12, 1), dtype=np.float32)

        for t_idx, m in enumerate(self.months):
            for c_idx, band in enumerate(opt_channels):
                col = f"{band}_{m}"
                if col in self.df.columns:
                    vals = pd.to_numeric(self.df[col], errors="coerce").values
                    # Track monthly optical quality
                    nan_mask = np.isnan(vals)
                    opt_data[:, t_idx, c_idx] = vals
                    # If key bands are NaN, mark that month as cloudy
                    if band in ["B4", "B8", "NDVI"]:
                        opt_quality[nan_mask, t_idx, 0] = 0.0

        # 2. SAR Data: (N, 12, 2)
        sar_data = np.zeros((n, 12, 2), dtype=np.float32)
        for t_idx, m in enumerate(self.months):
            for c_idx, band in enumerate(self.sar_bands):
                col = f"{band}_{m}"
                if col in self.df.columns:
                    sar_data[:, t_idx, c_idx] = pd.to_numeric(self.df[col], errors="coerce").fillna(0.0).values

        # 3. CHIRPS rainfall: (N, 12)
        chirps_data = np.zeros((n, 12), dtype=np.float32)
        for t_idx, m in enumerate(self.months):
            col = f"CHIRPS_{m}"
            if col in self.df.columns:
                chirps_data[:, t_idx] = pd.to_numeric(self.df[col], errors="coerce").fillna(0.0).values

        # 4. Topography: (N, 3) = [DEM, Slope, Aspect]
        topo_data = np.zeros((n, 3), dtype=np.float32)
        for i, col in enumerate(["DEM", "Slope", "Aspect"]):
            if col in self.df.columns:
                topo_data[:, i] = pd.to_numeric(self.df[col], errors="coerce").fillna(0.0).values

        # 5. Coordinates: (N, 2) = [Latitude, Longitude]
        coords_data = np.zeros((n, 2), dtype=np.float32)
        if "Latitude" in self.df.columns and "Longitude" in self.df.columns:
            coords_data[:, 0] = pd.to_numeric(self.df["Latitude"], errors="coerce").fillna(0.0).values
            coords_data[:, 1] = pd.to_numeric(self.df["Longitude"], errors="coerce").fillna(0.0).values

        # Compute or apply normalization stats
        if stats is None:
            stats = {}
            stats["opt_median"] = np.nanmedian(opt_data, axis=(0, 1))
            stats["sar_mean"] = np.nanmean(sar_data, axis=(0, 1))
            stats["sar_std"] = np.nanstd(sar_data, axis=(0, 1)) + 1e-5
            stats["topo_mean"] = np.nanmean(topo_data, axis=0)
            stats["topo_std"] = np.nanstd(topo_data, axis=0) + 1e-5
            # Min-Max coordinates normalization to [-1, 1] (Issue 4)
            stats["coords_min"] = np.nanmin(coords_data, axis=0)
            stats["coords_max"] = np.nanmax(coords_data, axis=0)

        # Impute optical NaNs
        for c in range(opt_data.shape[2]):
            nan_mask = np.isnan(opt_data[:, :, c])
            opt_data[:, :, c][nan_mask] = stats["opt_median"][c]

        # Standardize SAR and Topo
        sar_data = (sar_data - stats["sar_mean"]) / stats["sar_std"]
        topo_data = (topo_data - stats["topo_mean"]) / stats["topo_std"]

        # Normalize coordinates bounded to [-1, 1]
        coords_range = (stats["coords_max"] - stats["coords_min"]) + 1e-6
        coords_norm = ((coords_data - stats["coords_min"]) / coords_range) * 2.0 - 1.0
        coords_norm = np.clip(coords_norm, -1.0, 1.0)

        # Combined temporal sequence: (N, 12, 13)
        temp_data = np.concatenate([opt_data, sar_data, chirps_data[:, :, None]], axis=-1)

        return opt_data, sar_data, temp_data, coords_norm, topo_data, chirps_data, opt_quality, stats

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "x_optical": torch.tensor(self.x_optical[idx], dtype=torch.float32),
            "x_sar": torch.tensor(self.x_sar[idx], dtype=torch.float32),
            "x_temp": torch.tensor(self.x_temp[idx], dtype=torch.float32),
            "coords": torch.tensor(self.coords[idx], dtype=torch.float32),
            "topo": torch.tensor(self.topo[idx], dtype=torch.float32),
            "chirps": torch.tensor(self.chirps[idx], dtype=torch.float32),
            "optical_quality": torch.tensor(self.optical_quality[idx], dtype=torch.float32),
            "label": torch.tensor(self.labels[idx], dtype=torch.long),
            "fid": self.fids[idx],
            "grid_id": self.grid_ids[idx]
        }
