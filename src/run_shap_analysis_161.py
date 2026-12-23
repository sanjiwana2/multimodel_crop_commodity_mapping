import os
import sys
import time
import joblib
import warnings
import numpy as np
import pandas as pd
import shap
import torch
import torch.nn.functional as F
from typing import Tuple
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupShuffleSplit

warnings.filterwarnings("ignore")

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from data_utils import clean_dataset
from dataset import CommodityDataset
from models import get_deep_model, RefactoredTriModalModel
from run_controlled_benchmark_161 import get_161_feature_columns, temporal_interpolate_dataframe

FEAT_COLS_161 = get_161_feature_columns()
CLASS_NAMES = ["Padi", "Jagung", "Tebu", "Lainnya"]


def get_modality_group(col_name: str) -> str:
    if col_name.startswith(("NDVI_", "NDWI_")):
        return "Optical Indices (NDVI/NDWI)"
    if col_name.startswith(("B2_", "B3_", "B4_", "B5_", "B6_", "B7_", "B8_", "B8A_")):
        return "Optical Bands (S2)"
    if col_name.startswith(("VV_", "VH_")):
        return "SAR Backscatter (S1 VV/VH)"
    if col_name.startswith("CHIRPS_"):
        return "Precipitation (CHIRPS)"
    if col_name in ("DEM", "Slope", "Aspect"):
        return "Topography (SRTM)"
    if col_name in ("Latitude", "Longitude"):
        return "Coordinates (Lat/Lon)"
    return "Other"


def extract_mean_abs_shap(shap_vals) -> Tuple[np.ndarray, np.ndarray]:
    """
    Normalize shap output across shap versions/explainers into:
      - overall: (F,) mean(|SHAP|) across samples and classes
      - per_class: (4, F) mean(|SHAP|) across samples per class
    """
    if isinstance(shap_vals, list):
        # list of (N, F) per class
        arr = np.stack([np.abs(v) for v in shap_vals], axis=0)  # (C, N, F)
        per_class = arr.mean(axis=1)  # (C, F)
        overall = per_class.mean(axis=0)  # (F,)
        return overall, per_class
    arr = np.asarray(shap_vals)
    if arr.ndim == 3:
        # (N, F, C)
        per_class = np.abs(arr).mean(axis=0).T  # (C, F)
        overall = per_class.mean(axis=0)
        return overall, per_class
    elif arr.ndim == 2:
        overall = np.abs(arr).mean(axis=0)
        per_class = np.tile(overall[None, :], (4, 1))
        return overall, per_class
    raise ValueError(f"Unexpected SHAP shape: {arr.shape}")


def main():
    t0 = time.time()
    out_dir = os.path.join(ROOT_DIR, "experiments", "new_results", "shap_analysis")
    os.makedirs(out_dir, exist_ok=True)

    # Load exact clean train_val and fixed test split
    df_clean = clean_dataset(pd.read_csv(os.path.join(ROOT_DIR, "Data", "Sample komoditas lengkap tanpa interpolasi.csv")))
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    tv_idx, te_idx = next(gss.split(df_clean, df_clean["label"], groups=df_clean["id"]))
    df_tv = df_clean.iloc[tv_idx].copy().reset_index(drop=True)
    df_te = df_clean.iloc[te_idx].copy().reset_index(drop=True)

    med_tv = df_tv[FEAT_COLS_161].median()
    df_tv_imp = df_tv.copy()
    df_tv_imp[FEAT_COLS_161] = df_tv_imp[FEAT_COLS_161].fillna(med_tv)
    df_te_imp = df_te.copy()
    df_te_imp[FEAT_COLS_161] = df_te_imp[FEAT_COLS_161].fillna(med_tv)

    X_tv = df_tv_imp[FEAT_COLS_161].values.astype(np.float32)
    X_te = df_te_imp[FEAT_COLS_161].values.astype(np.float32)
    y_te = df_te_imp["label"].values.astype(np.int64)

    # Stratified sample of 120 test points for expensive explainers (SVC, Deep, TriModal)
    rng = np.random.RandomState(42)
    eval_idx = []
    for c in range(4):
        c_idx = np.where(y_te == c)[0]
        take = min(30, len(c_idx))
        eval_idx.extend(rng.choice(c_idx, size=take, replace=False))
    eval_idx = np.array(sorted(eval_idx))
    X_te_sub = X_te[eval_idx]
    bg_idx = rng.choice(len(X_tv), size=50, replace=False)
    X_bg = X_tv[bg_idx]

    clean_ckpt_dir = os.path.join(ROOT_DIR, "experiments", "new_results", "clean_data")
    trimodal_ckpt_dir = os.path.join(ROOT_DIR, "experiments", "backup_181vars_analysis", "clean_data")

    all_overall = {}
    all_per_class = {}

    # 1. Shallow ML models (Fold 1)
    for name in ["RandomForest", "ExtraTrees", "GradientBoosting", "SVC"]:
        print(f"[SHAP] Analyzing Shallow ML: {name}...", flush=True)
        clf = joblib.load(os.path.join(clean_ckpt_dir, f"{name}_fold1.joblib"))
        if name in ["RandomForest", "ExtraTrees"]:
            explainer = shap.TreeExplainer(clf)
            sv = explainer.shap_values(X_te_sub)
            overall, per_class = extract_mean_abs_shap(sv)
        else:
            # GradientBoosting (multi-class not supported by TreeExplainer) & SVC -> PermutationExplainer
            explainer = shap.PermutationExplainer(clf.predict_proba, X_bg, max_evals=350)
            sv = explainer(X_te_sub[:60])
            overall, per_class = extract_mean_abs_shap(sv.values)
        all_overall[name] = overall
        all_per_class[name] = per_class
        print(f"  -> Top 5 ({name}): {[FEAT_COLS_161[i] for i in np.argsort(overall)[::-1][:5]]}", flush=True)

    # 2. Deep 1D Baselines (Fold 1 Hierarchical)
    device = torch.device("cpu")
    for arch in ["CNN1D", "CNN1D_LSTM_ATT"]:
        print(f"[SHAP] Analyzing Deep 1D: {arch}_Hierarchical...", flush=True)
        m1 = get_deep_model(arch, input_size=161, num_classes=2).to(device)
        m2 = get_deep_model(arch, input_size=161, num_classes=3).to(device)
        m1.load_state_dict(torch.load(os.path.join(clean_ckpt_dir, f"{arch}_fold1_s1.pth"), map_location=device))
        m2.load_state_dict(torch.load(os.path.join(clean_ckpt_dir, f"{arch}_fold1_s2.pth"), map_location=device))
        m1.eval()
        m2.eval()

        def predict_hier_proba(x_np: np.ndarray) -> np.ndarray:
            with torch.no_grad():
                xt = torch.tensor(x_np, dtype=torch.float32)
                p1 = F.softmax(m1(xt), dim=1).numpy()
                p2 = F.softmax(m2(xt), dim=1).numpy()
                out = np.zeros((len(x_np), 4), dtype=np.float32)
                out[:, 0] = p1[:, 0]
                out[:, 1:] = p1[:, 1:2] * p2
                return out

        explainer = shap.PermutationExplainer(predict_hier_proba, X_bg, max_evals=350)
        sv = explainer(X_te_sub[:60])
        overall, per_class = extract_mean_abs_shap(sv.values)
        mname = f"{arch}_Hierarchical"
        all_overall[mname] = overall
        all_per_class[mname] = per_class
        print(f"  -> Top 5 ({mname}): {[FEAT_COLS_161[i] for i in np.argsort(overall)[::-1][:5]]}", flush=True)

    # 3. Proposed Tri-Modal KAN-Mamba (Fold 1)
    tri_pth = os.path.join(trimodal_ckpt_dir, "TriModal_SharedTokens_Coords_CE", "fold1.pth")
    if os.path.exists(tri_pth):
        print("[SHAP] Analyzing Proposed TriModal_SharedTokens_Coords_CE...", flush=True)
        ds_tv = CommodityDataset(df_tv, is_training=True)
        stats = ds_tv.stats
        tri_model = RefactoredTriModalModel(
            d_model=64, d_env=64, d_fused=128,
            use_coords=True, branch_mode="both",
            temporal_input_mode="shared_tokens",
            num_classes=4, aux_padi_head=False
        ).to(device)
        tri_model.load_state_dict(torch.load(tri_pth, map_location=device))
        tri_model.eval()

        # Precompute column indices in FEAT_COLS_161
        def predict_trimodal_proba(x_np: np.ndarray) -> np.ndarray:
            n = len(x_np)
            # x_np columns follow FEAT_COLS_161:
            # 0..120: 10 optical bands x 12 months
            # 120..144: 2 SAR bands x 12 months
            # 144..156: 12 CHIRPS
            # 156..159: DEM, Slope, Aspect
            # 159..161: Latitude, Longitude
            opt = x_np[:, :120].reshape(n, 10, 12).transpose(0, 2, 1).copy()  # (N, 12, 10)
            sar = x_np[:, 120:144].reshape(n, 2, 12).transpose(0, 2, 1).copy()  # (N, 12, 2)
            chirps = x_np[:, 144:156].copy()  # (N, 12)
            topo = x_np[:, 156:159].copy()    # (N, 3)
            coords = x_np[:, 159:161].copy()  # (N, 2)

            sar = (sar - stats["sar_mean"]) / stats["sar_std"]
            topo = (topo - stats["topo_mean"]) / stats["topo_std"]
            c_range = (stats["coords_max"] - stats["coords_min"]) + 1e-6
            coords = np.clip(((coords - stats["coords_min"]) / c_range) * 2.0 - 1.0, -1.0, 1.0)
            temp = np.concatenate([opt, sar, chirps[:, :, None]], axis=-1)
            opt_q = np.ones((n, 12, 1), dtype=np.float32)

            with torch.no_grad():
                out = tri_model(
                    torch.tensor(opt, dtype=torch.float32),
                    torch.tensor(sar, dtype=torch.float32),
                    torch.tensor(temp, dtype=torch.float32),
                    torch.tensor(coords, dtype=torch.float32),
                    torch.tensor(topo, dtype=torch.float32),
                    torch.tensor(chirps, dtype=torch.float32),
                    torch.tensor(opt_q, dtype=torch.float32)
                )
                return F.softmax(out["logits"], dim=1).numpy()

        explainer = shap.PermutationExplainer(predict_trimodal_proba, X_bg, max_evals=350)
        sv = explainer(X_te_sub[:40])
        overall, per_class = extract_mean_abs_shap(sv.values)
        all_overall["TriModal_KAN_Mamba"] = overall
        all_per_class["TriModal_KAN_Mamba"] = per_class
        print(f"  -> Top 5 (TriModal_KAN_Mamba): {[FEAT_COLS_161[i] for i in np.argsort(overall)[::-1][:5]]}", flush=True)

    # Save detailed feature importance CSV
    df_feat = pd.DataFrame({"feature": FEAT_COLS_161, "modality": [get_modality_group(c) for c in FEAT_COLS_161]})
    for mname, vals in all_overall.items():
        # Normalize to percentage of total SHAP importance for fair cross-model comparison
        pct = 100.0 * vals / (vals.sum() + 1e-12)
        df_feat[f"{mname}_shap"] = vals
        df_feat[f"{mname}_pct"] = pct
        for c_idx, cname in enumerate(CLASS_NAMES):
            df_feat[f"{mname}_{cname}_shap"] = all_per_class[mname][c_idx]

    df_feat.to_csv(os.path.join(out_dir, "shap_feature_importance_all_models.csv"), index=False)

    # Modality-level summary (%)
    mod_rows = []
    pct_cols = [f"{m}_pct" for m in all_overall.keys()]
    mod_grp = df_feat.groupby("modality")[pct_cols].sum()
    mod_grp.columns = [c.replace("_pct", "") for c in mod_grp.columns]
    mod_grp.to_csv(os.path.join(out_dir, "shap_modality_importance_pct.csv"))
    print("\n=== MODALITY IMPORTANCE (% OF TOTAL |SHAP|) ===")
    print(mod_grp.round(2).to_string())

    # Top 20 features per model
    top_rows = []
    for mname in all_overall.keys():
        sub = df_feat.sort_values(f"{mname}_pct", ascending=False).head(20)
        for rank, (_, r) in enumerate(sub.iterrows(), 1):
            top_rows.append({
                "model": mname,
                "rank": rank,
                "feature": r["feature"],
                "modality": r["modality"],
                "importance_pct": round(r[f"{mname}_pct"], 3),
                "mean_abs_shap": round(r[f"{mname}_shap"], 6)
            })
    pd.DataFrame(top_rows).to_csv(os.path.join(out_dir, "shap_top20_per_model.csv"), index=False)

    # Plot 1: Modality Importance Comparison
    ax = mod_grp.T.plot(kind="bar", stacked=True, figsize=(11, 6), colormap="tab10")
    ax.set_ylabel("Share of Total |SHAP| Importance (%)")
    ax.set_title("Modality-Level SHAP Attribution Across Shallow & Deep Models (161 Variables)")
    ax.legend(title="Modality", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "shap_modality_comparison.png"), dpi=200)
    plt.close()

    # Plot 2: Top 20 Features Heatmap across models
    mean_pct = df_feat[[f"{m}_pct" for m in all_overall.keys()]].mean(axis=1)
    top20_idx = np.argsort(mean_pct.values)[::-1][:20]
    hm_data = df_feat.iloc[top20_idx].set_index("feature")[[f"{m}_pct" for m in all_overall.keys()]]
    hm_data.columns = [c.replace("_pct", "") for c in hm_data.columns]

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(hm_data.values, aspect="auto", cmap="YlGnBu")
    ax.set_yticks(np.arange(len(hm_data.index)))
    ax.set_yticklabels(hm_data.index)
    ax.set_xticks(np.arange(len(hm_data.columns)))
    ax.set_xticklabels(hm_data.columns, rotation=25, ha="right")
    for i in range(len(hm_data.index)):
        for j in range(len(hm_data.columns)):
            ax.text(j, i, f"{hm_data.values[i, j]:.1f}%", ha="center", va="center",
                    color="white" if hm_data.values[i, j] > hm_data.values.max() * 0.55 else "black", fontsize=8)
    fig.colorbar(im, ax=ax, label="Importance (%)")
    ax.set_title("Top 20 Most Influential Variables Across All Models (Mean |SHAP| %)")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "shap_top20_heatmap.png"), dpi=200)
    plt.close()

    print(f"\n[DONE] SHAP analysis saved to {out_dir} in {(time.time()-t0):.1f}s!", flush=True)


if __name__ == "__main__":
    main()
