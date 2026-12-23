import os
import argparse
import joblib
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Union, Optional, Tuple
import torch

from data_utils import clean_dataset, META_COLS, LABEL_NAMES
from dataset import CommodityDataset
from models import TriModalKANMambaModel
try:
    from models import get_deep_model, DEEP_ARCHITECTURES
except ImportError:
    get_deep_model, DEEP_ARCHITECTURES = None, {}


class CommodityInferenceEngine:
    """
    Inference Engine for Agricultural Commodity Mapping.
    Supports:
      1. Tri-Modal KAN-Mamba Deep Model (.pth)
      2. Shallow ML models (.joblib)
      3. Deep Learning Multiclass models (.pth)
      4. Deep Learning Hierarchical 2-Stage models (stage1.pth + stage2.pth)
    """
    def __init__(
        self,
        model_type: str = "deep",             # "deep" or "shallow"
        arch_name: str = "TriModal",         # "TriModal", "CNN1D", "CNN1D_LSTM_ATT", "RandomForest", etc.
        checkpoint_path: Optional[str] = None, # Path to .joblib or single .pth
        stage1_path: Optional[str] = None,    # Path to stage 1 .pth (for hierarchical)
        stage2_path: Optional[str] = None,    # Path to stage 2 .pth (for hierarchical)
        input_size: int = 181,
        device: str = "auto"
    ):
        self.model_type = model_type.lower()
        self.arch_name = arch_name
        self.input_size = input_size
        self.hierarchical = (stage1_path is not None and stage2_path is not None)

        # Device selection
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if self.device.type == "cuda":
                try:
                    t = torch.zeros(1, device="cuda")
                    _ = t + 1
                except Exception:
                    self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)

        self.is_trimodal = self.arch_name.lower() in [
            "trimodal", "trimodalkanmamba", "tri_modal_kan_mamba", "refactoredtrimodalmodel"
        ]

        # Load models
        if self.model_type == "shallow":
            assert checkpoint_path and os.path.exists(checkpoint_path), f"Checkpoint not found: {checkpoint_path}"
            self.model = joblib.load(checkpoint_path)
            print(f"[INFO] Loaded Shallow ML model ({arch_name}) from: {checkpoint_path}")

        elif self.model_type == "deep":
            if self.is_trimodal:
                assert checkpoint_path and os.path.exists(checkpoint_path), f"Checkpoint not found: {checkpoint_path}"
                self.model = TriModalKANMambaModel(hierarchical=True).to(self.device)
                self.model.load_state_dict(torch.load(checkpoint_path, map_location=self.device))
                self.model.eval()
                print(f"[INFO] Loaded Tri-Modal KAN-Mamba model on {self.device} from: {checkpoint_path}")

            elif self.hierarchical:
                assert os.path.exists(stage1_path), f"Stage 1 checkpoint not found: {stage1_path}"
                assert os.path.exists(stage2_path), f"Stage 2 checkpoint not found: {stage2_path}"

                self.model_s1 = get_deep_model(arch_name, input_size=input_size, num_classes=2).to(self.device)
                self.model_s1.load_state_dict(torch.load(stage1_path, map_location=self.device))
                self.model_s1.eval()

                self.model_s2 = get_deep_model(arch_name, input_size=input_size, num_classes=3).to(self.device)
                self.model_s2.load_state_dict(torch.load(stage2_path, map_location=self.device))
                self.model_s2.eval()
                print(f"[INFO] Loaded Hierarchical Deep model ({arch_name}) on {self.device}")

            else:
                assert checkpoint_path and os.path.exists(checkpoint_path), f"Checkpoint not found: {checkpoint_path}"
                self.model = get_deep_model(arch_name, input_size=input_size, num_classes=4).to(self.device)
                self.model.load_state_dict(torch.load(checkpoint_path, map_location=self.device))
                self.model.eval()
                print(f"[INFO] Loaded Multiclass Deep model ({arch_name}) on {self.device}")

    def _prepare_inputs(self, data: Union[str, pd.DataFrame, np.ndarray]) -> Tuple[np.ndarray, Optional[pd.DataFrame]]:
        """Preprocess inputs into a float32 numpy array and metadata dataframe."""
        metadata = None

        if isinstance(data, str):
            df = pd.read_csv(data)
            df_clean = clean_dataset(df)
            feat_cols = [c for c in df_clean.columns if c not in META_COLS]
            # Impute NaNs with column medians
            X_df = df_clean[feat_cols].fillna(df_clean[feat_cols].median())
            metadata = df_clean[[c for c in ["fid", "id", "Latitude", "Longitude", "Komoditas"] if c in df_clean.columns]].copy()
            X = X_df.values.astype(np.float32)

        elif isinstance(data, pd.DataFrame):
            df_clean = clean_dataset(data)
            feat_cols = [c for c in df_clean.columns if c not in META_COLS]
            X_df = df_clean[feat_cols].fillna(df_clean[feat_cols].median())
            metadata = df_clean[[c for c in ["fid", "id", "Latitude", "Longitude", "Komoditas"] if c in df_clean.columns]].copy()
            X = X_df.values.astype(np.float32)

        elif isinstance(data, np.ndarray):
            X = np.nan_to_num(data.astype(np.float32), nan=0.0)

        else:
            raise ValueError("Input data must be a file path string, pandas DataFrame, or numpy array.")

        return X, metadata

    def predict(self, data: Union[str, pd.DataFrame, np.ndarray]) -> Dict[str, Any]:
        """
        Run inference on new samples.
        Returns:
            - 'preds': 0-indexed integer labels (0: Padi, 1: Jagung, 2: Tebu, 3: Lainnya)
            - 'pred_codes': 1-indexed original codes (1: Padi, 2: Jagung, 3: Tebu, 4: Lainnya)
            - 'commodity_names': list of string commodity names
            - 'probabilities': (N, 4) class probability matrix (if supported)
            - 'metadata': pandas DataFrame with original coordinates/fids if provided
        """
        if self.model_type == "deep" and self.is_trimodal:
            if isinstance(data, str):
                df_in = pd.read_csv(data)
            elif isinstance(data, pd.DataFrame):
                df_in = data.copy()
            else:
                raise ValueError("TriModal model requires DataFrame or CSV file path.")

            ds = CommodityDataset(df_in, is_training=False)
            metadata = df_in[[c for c in ["fid", "id", "Latitude", "Longitude", "Komoditas"] if c in df_in.columns]].copy()

            with torch.no_grad():
                x_opt = torch.tensor(ds.x_optical, dtype=torch.float32).to(self.device)
                x_sar = torch.tensor(ds.x_sar, dtype=torch.float32).to(self.device)
                x_temp = torch.tensor(ds.x_temp, dtype=torch.float32).to(self.device)
                coords = torch.tensor(ds.coords, dtype=torch.float32).to(self.device)
                topo = torch.tensor(ds.topo, dtype=torch.float32).to(self.device)
                chirps = torch.tensor(ds.chirps, dtype=torch.float32).to(self.device)
                opt_qual = torch.tensor(ds.optical_quality, dtype=torch.float32).to(self.device)

                out = self.model(x_opt, x_sar, x_temp, coords, topo, chirps, opt_qual)
                preds = out["preds"].cpu().numpy()
                probs = out["probabilities"].cpu().numpy()

        else:
            X, metadata = self._prepare_inputs(data)
            n_samples = len(X)

            if self.model_type == "shallow":
                preds = self.model.predict(X)
                probs = self.model.predict_proba(X) if hasattr(self.model, "predict_proba") else None

            elif self.model_type == "deep":
                if self.hierarchical:
                    with torch.no_grad():
                        X_t = torch.tensor(X, dtype=torch.float32).to(self.device)
                        # Stage 1: Padi (0) vs. Others (1)
                        s1_logits = self.model_s1(X_t)
                        s1_probs = torch.softmax(s1_logits, dim=1).cpu().numpy()
                        s1_preds = s1_logits.argmax(dim=1).cpu().numpy()

                        # Stage 2: Jagung (0), Tebu (1), Lainnya (2)
                        others_idx = np.where(s1_preds == 1)[0]
                        preds = np.zeros(n_samples, dtype=np.int64)
                        probs = np.zeros((n_samples, 4), dtype=np.float32)

                        # For samples classified as Padi
                        padi_idx = np.where(s1_preds == 0)[0]
                        probs[padi_idx, 0] = s1_probs[padi_idx, 0]

                        if len(others_idx) > 0:
                            s2_logits = self.model_s2(X_t[others_idx])
                            s2_probs = torch.softmax(s2_logits, dim=1).cpu().numpy()
                            s2_preds = s2_logits.argmax(dim=1).cpu().numpy()

                            preds[others_idx] = s2_preds + 1  # 0,1,2 -> 1,2,3

                            # Chained joint probabilities: P(Class) = P(Others) * P(Class | Others)
                            for k in range(3):
                                probs[others_idx, k + 1] = s1_probs[others_idx, 1] * s2_probs[:, k]
                else:
                    with torch.no_grad():
                        X_t = torch.tensor(X, dtype=torch.float32).to(self.device)
                        logits = self.model(X_t)
                        probs = torch.softmax(logits, dim=1).cpu().numpy()
                        preds = logits.argmax(dim=1).cpu().numpy()

        commodity_names = [LABEL_NAMES[p] for p in preds]
        pred_codes = preds + 1

        results = {
            "preds": preds,
            "pred_codes": pred_codes,
            "commodity_names": commodity_names,
            "probabilities": probs,
            "metadata": metadata
        }
        return results

    def predict_to_csv(self, input_path: str, output_csv_path: str):
        """Run inference on an input CSV and save comprehensive predictions."""
        res = self.predict(input_path)
        df_out = res["metadata"] if res["metadata"] is not None else pd.DataFrame()
        df_out["predicted_code"] = res["pred_codes"]
        df_out["predicted_commodity"] = res["commodity_names"]

        if res["probabilities"] is not None:
            for i, name in enumerate(["prob_Padi", "prob_Jagung", "prob_Tebu", "prob_Lainnya"]):
                df_out[name] = np.round(res["probabilities"][:, i], 4)

        os.makedirs(os.path.dirname(os.path.abspath(output_csv_path)), exist_ok=True)
        df_out.to_csv(output_csv_path, index=False)
        print(f"[INFO] Saved predictions ({len(df_out)} rows) to: {output_csv_path}")
        return df_out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Commodity Classification Inference")
    parser.add_argument("--input", type=str, required=True, help="Path to input CSV")
    parser.add_argument("--output", type=str, default="predictions.csv", help="Path to save output CSV")
    parser.add_argument("--model_type", type=str, default="deep", choices=["deep", "shallow"], help="Model type")
    parser.add_argument("--arch", type=str, default="TriModal", help="Architecture name (default: TriModal)")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to model checkpoint (.pth or .joblib)")
    parser.add_argument("--stage1", type=str, default=None, help="Stage 1 checkpoint (.pth)")
    parser.add_argument("--stage2", type=str, default=None, help="Stage 2 checkpoint (.pth)")
    args = parser.parse_args()

    engine = CommodityInferenceEngine(
        model_type=args.model_type,
        arch_name=args.arch,
        checkpoint_path=args.checkpoint,
        stage1_path=args.stage1,
        stage2_path=args.stage2
    )
    engine.predict_to_csv(args.input, args.output)
