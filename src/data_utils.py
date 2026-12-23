import os
import numpy as np
import pandas as pd
from typing import Tuple, List, Dict, Optional
from sklearn.model_selection import StratifiedGroupKFold


META_COLS = ["fid", "Komoditas", "Kode", "id", "Latitude", "Longitude", "Interpolasi", "label"]
LABEL_NAMES = {0: "Padi", 1: "Jagung", 2: "Tebu", 3: "Lainnya"}
LABEL_MAP = {"Padi": 0, "Jagung": 1, "Tebu": 2, "Lainnya": 3}
TYPO_MAP = {
    "Jaqung": "Jagung",
    "Jagung\xa0": "Jagung",
    "Lainn1": "Lainnya"
}


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize commodity names and map to 0-indexed integer labels."""
    df_clean = df.copy()

    if "Komoditas" in df_clean.columns:
        df_clean["Komoditas"] = df_clean["Komoditas"].astype(str).str.strip().str.replace('\xc2', '', regex=False).str.replace('\xa0', '', regex=False)
        df_clean["Komoditas"] = df_clean["Komoditas"].replace(TYPO_MAP)

    if "Kode" in df_clean.columns and df_clean["Kode"].notna().all():
        df_clean["label"] = df_clean["Kode"].astype(int) - 1
    elif "Komoditas" in df_clean.columns:
        df_clean["label"] = df_clean["Komoditas"].map(LABEL_MAP)
        # Drop rows with blank or unmapped commodity
        df_clean = df_clean[df_clean["label"].notna()].copy()
        df_clean["label"] = df_clean["label"].astype(int)

    if "label" in df_clean.columns:
        df_clean["Komoditas"] = df_clean["label"].map(LABEL_NAMES)

    # Ensure fid exists
    if "fid" not in df_clean.columns:
        df_clean["fid"] = np.arange(len(df_clean))

    # Ensure spatial group id exists
    if "id" not in df_clean.columns:
        df_clean["id"] = 0

    return df_clean.reset_index(drop=True)


def extract_features_and_labels(
    df: pd.DataFrame,
    nan_strategy: str = "median"
) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
    """
    Extract feature matrix X and target vector y.
    nan_strategy: 'median' (impute column medians) or 'drop' (drop rows with NaNs)
    """
    df_clean = clean_dataset(df)
    feat_cols = [c for c in df_clean.columns if c not in META_COLS]

    if nan_strategy == "drop":
        df_clean = df_clean.dropna(subset=feat_cols).copy().reset_index(drop=True)
    elif nan_strategy == "median":
        medians = df_clean[feat_cols].median()
        df_clean[feat_cols] = df_clean[feat_cols].fillna(medians)

    X = df_clean[feat_cols]
    y = df_clean["label"]
    return X, y, feat_cols


class SpatialSplitManager:
    """
    Manages Spatial Stratified Group K-Fold Cross Validation.
    Guarantees no spatial grid tile (~10km) is split across train and validation sets,
    preventing spatial autocorrelation leakage between adjacent sampling points.
    Saves and loads split assignments via point `fid` to ensure exact parity across
    all shallow ML and deep learning models.
    """
    def __init__(self, n_splits: int = 5, random_state: int = 42, split_file: Optional[str] = None):
        self.n_splits = n_splits
        self.random_state = random_state
        self.split_file = split_file

    def get_or_create_splits(
        self,
        df: pd.DataFrame,
        group_col: str = "id",
        label_col: str = "label",
        fid_col: str = "fid"
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        Returns list of (train_idx, val_idx) row positions in df.
        """
        assert fid_col in df.columns, f"Column '{fid_col}' is required for spatial split tracking."
        assert df[fid_col].is_unique, f"Column '{fid_col}' must contain unique identifiers."

        # If split file exists on disk, load it
        if self.split_file and os.path.exists(self.split_file):
            print(f"[INFO] Loading saved spatial splits from: {self.split_file}")
            return self._load_splits(df, fid_col)

        # Generate fresh spatial splits
        print(f"[INFO] Generating {self.n_splits}-Fold Spatial Stratified Group Splits...")
        groups = df[group_col].values
        labels = df[label_col].values
        X_dummy = np.zeros(len(df))

        sgkf = StratifiedGroupKFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
        folds = []
        split_records = []

        for fold_idx, (train_pos, val_pos) in enumerate(sgkf.split(X_dummy, labels, groups=groups), start=1):
            # Sanity check: zero spatial leakage
            overlap = set(groups[train_pos]) & set(groups[val_pos])
            assert len(overlap) == 0, f"[ERROR] Spatial group leakage detected in Fold {fold_idx}!"

            folds.append((train_pos, val_pos))

            if self.split_file:
                for idx in train_pos:
                    split_records.append({"fid": df.iloc[idx][fid_col], "fold": fold_idx, "split": "train"})
                for idx in val_pos:
                    split_records.append({"fid": df.iloc[idx][fid_col], "fold": fold_idx, "split": "val"})

        if self.split_file and split_records:
            os.makedirs(os.path.dirname(os.path.abspath(self.split_file)), exist_ok=True)
            pd.DataFrame(split_records).to_csv(self.split_file, index=False)
            print(f"[INFO] Spatial splits successfully saved to: {self.split_file}")

        return folds

    def _load_splits(self, df: pd.DataFrame, fid_col: str) -> List[Tuple[np.ndarray, np.ndarray]]:
        df_split = pd.read_csv(self.split_file)
        fid_to_pos = pd.Series(np.arange(len(df)), index=df[fid_col]).to_dict()

        folds = []
        for fold_idx in range(1, self.n_splits + 1):
            sub = df_split[df_split["fold"] == fold_idx]
            train_fids = sub.loc[sub["split"] == "train", "fid"]
            val_fids = sub.loc[sub["split"] == "val", "fid"]

            train_idx = np.array([fid_to_pos[f] for f in train_fids if f in fid_to_pos])
            val_idx = np.array([fid_to_pos[f] for f in val_fids if f in fid_to_pos])
            folds.append((train_idx, val_idx))

        return folds
