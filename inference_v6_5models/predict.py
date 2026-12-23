import os
import sys
import gc
import argparse
import joblib
import numpy as np
import pandas as pd
import torch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CODE_DIR = os.path.join(BASE_DIR, "code")
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)
SRC_DIR = os.path.join(CODE_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

os.environ["SKB_DATA_DIRECTORY"] = os.path.join(BASE_DIR, "skrub_cache")

from tabpfn import TabPFNClassifier
from dataset import CommodityDataset
from phenology_features import extract_phenology_features
from run_controlled_benchmark_161 import FEAT_COLS_161, temporal_interpolate_dataframe
from models.compact_geomoe_208 import CompactGeoMoE208Model
from models.adaptive_fusion import SampleClassAdaptiveFusion
from run_geomoe_tabpfn import GeoTabPFNRouter

CLASS_NAMES = ["Rice", "Maize", "Sugarcane", "Other"]
ALL_MODELS = ["mm_tabfuse_208", "mm_geotabpfn_208", "mm_tabpfn_208", "gb_208", "mm_geomoe_208"]
WEIGHTS_DIR = os.path.join(BASE_DIR, "weights")
TABPFN_WEIGHT = os.path.join(WEIGHTS_DIR, "tabpfn", "tabpfn-v3.5-20260909.safetensors")


def cleanup_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def make_tabpfn(device: str, n_estimators: int = 16, seed: int = 42):
    return TabPFNClassifier(
        model_path=TABPFN_WEIGHT,
        device=device,
        ignore_pretraining_limits=True,
        n_estimators=n_estimators,
        fit_mode="low_memory",
        memory_saving_mode=True,
        keep_cache_on_device=False,
        inference_precision="autocast",
        n_preprocessing_jobs=1,
        random_state=seed,
    )


def predict_in_chunks(clf, X: np.ndarray, chunk_size: int = 1024) -> np.ndarray:
    probs = []
    for s in range(0, len(X), chunk_size):
        probs.append(clf.predict_proba(X[s:s + chunk_size]).astype(np.float32))
    return np.vstack(probs)


def predict_moe_batches(model, ds, ph_t, device, batch_size: int = 512):
    p_list, w_list = [], []
    with torch.no_grad():
        for s in range(0, len(ds), batch_size):
            items = [ds[i] for i in range(s, min(s + batch_size, len(ds)))]
            out = model(
                torch.stack([b["x_optical"] for b in items]).to(device),
                torch.stack([b["x_sar"] for b in items]).to(device),
                torch.stack([b["x_temp"] for b in items]).to(device),
                torch.stack([b["coords"] for b in items]).to(device),
                torch.stack([b["topo"] for b in items]).to(device),
                torch.stack([b["chirps"] for b in items]).to(device),
                ph_t[s:s + len(items)],
                torch.stack([b["optical_quality"] for b in items]).to(device),
            )
            p_list.append(torch.softmax(out["logits"], dim=-1).cpu().numpy())
            w_list.append(out["expert_weights"].cpu().numpy())
    return np.vstack(p_list).astype(np.float32), np.vstack(w_list).astype(np.float32)


def predict(
    df_raw: pd.DataFrame,
    model_name: str = "mm_tabfuse_208",
    interpolate: bool = True,
    folds: str = "all",
    chunk_size: int = 1024,
) -> pd.DataFrame:
    if model_name not in ALL_MODELS:
        raise ValueError(f"Unknown model '{model_name}'. Choose from: {ALL_MODELS}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.75, 0)

    df_prep = df_raw.copy()
    if "label" not in df_prep.columns:
        df_prep["label"] = 0
    if interpolate:
        df_prep = temporal_interpolate_dataframe(df_prep)

    # 1. Best Shallow Learning: GB-208
    if model_name == "gb_208":
        med = joblib.load(os.path.join(WEIGHTS_DIR, "preprocessing", "med_161.joblib"))
        X_161 = df_prep[FEAT_COLS_161].fillna(med).values.astype(np.float32)
        X_ph, _ = extract_phenology_features(df_prep)
        X_208 = np.hstack([X_161, X_ph])
        fold_ids = [1] if folds == "1" else [1, 2, 3, 4, 5]
        p_folds = []
        for f_i in fold_ids:
            clf = joblib.load(os.path.join(WEIGHTS_DIR, "gb_208", f"gb_208_fold{f_i}.joblib"))
            p_folds.append(clf.predict_proba(X_208).astype(np.float32))
        probs = np.mean(p_folds, axis=0)

    # 2. Best Deep Learning: MM-GeoMoE-208
    elif model_name == "mm_geomoe_208":
        stats = joblib.load(os.path.join(WEIGHTS_DIR, "preprocessing", "ds_tv_stats.joblib"))
        ds = CommodityDataset(df_prep, is_training=False, stats=stats)
        X_ph, _ = extract_phenology_features(df_prep)
        fold_ids = [1] if folds == "1" else [1, 2, 3, 4, 5]
        p_folds = []
        for f_i in fold_ids:
            sc_ph = joblib.load(os.path.join(WEIGHTS_DIR, "mm_geomoe_208", f"ph_scaler_fold{f_i}.joblib"))
            ph_t = torch.tensor(sc_ph.transform(X_ph).astype(np.float32), device=device)
            moe = CompactGeoMoE208Model(num_classes=4, pheno_dim=X_ph.shape[1], num_experts=4, top_k=2).to(device)
            moe.load_state_dict(torch.load(os.path.join(WEIGHTS_DIR, "mm_geomoe_208", f"CompactGeoMoE208_fold{f_i}.pth"), map_location=device))
            moe.eval()
            p_m, _ = predict_moe_batches(moe, ds, ph_t, device)
            p_folds.append(p_m)
            del moe
            cleanup_memory()
        probs = np.mean(p_folds, axis=0)

    # 3. Standalone Foundation Model: MM-TabPFN-208 (Combined, n_est=16)
    elif model_name == "mm_tabpfn_208":
        bundle = joblib.load(os.path.join(WEIGHTS_DIR, "combined_208_tabpfn_nest16_bundle.joblib"))
        X_161 = df_prep[FEAT_COLS_161].fillna(bundle["med_161"]).values.astype(np.float32)
        X_ph, _ = extract_phenology_features(df_prep)
        X_in = np.hstack([X_161, X_ph])
        X_tv, y_tv = bundle["X_tv"], bundle["y_tv"]
        fold_indices = [0] if folds == "1" else list(range(len(bundle["folds"])))
        p_folds = []
        for f_i in fold_indices:
            tr_idx = bundle["folds"][f_i]["tr_idx"]
            clf = make_tabpfn(device=device, n_estimators=16, seed=42)
            clf.fit(X_tv[tr_idx], y_tv[tr_idx])
            p_folds.append(predict_in_chunks(clf, X_in, chunk_size=chunk_size))
            del clf
            cleanup_memory()
        probs = np.mean(p_folds, axis=0)

    # 4. #1 Hybrid Model: MM-TabFuse-208 (Clean, TabPFN n_est=16 + MM-GeoMoE-208)
    elif model_name == "mm_tabfuse_208":
        bundle = joblib.load(os.path.join(WEIGHTS_DIR, "clean_208_tabfuse_nest16_bundle.joblib"))
        X_161 = df_prep[FEAT_COLS_161].fillna(bundle["med_161"]).values.astype(np.float32)
        X_ph, _ = extract_phenology_features(df_prep)
        X_in = np.hstack([X_161, X_ph])
        ds = CommodityDataset(df_prep, is_training=False, stats=bundle["ds_tv_stats"])
        X_tv, y_tv = bundle["X_tv"], bundle["y_tv"]
        fold_indices = [0] if folds == "1" else list(range(len(bundle["folds"])))
        p_folds = []
        for f_i in fold_indices:
            f_info = bundle["folds"][f_i]
            clf = make_tabpfn(device=device, n_estimators=16, seed=42)
            clf.fit(X_tv[f_info["tr_idx"]], y_tv[f_info["tr_idx"]])
            p_tab = predict_in_chunks(clf, X_in, chunk_size=chunk_size)
            del clf
            cleanup_memory()

            ph_t = torch.tensor(f_info["ph_scaler"].transform(X_ph).astype(np.float32), device=device)
            moe = CompactGeoMoE208Model(num_classes=4, pheno_dim=X_ph.shape[1], num_experts=4, top_k=2).to(device)
            moe.load_state_dict(f_info["moe_state"])
            moe.eval()
            p_moe, w_moe = predict_moe_batches(moe, ds, ph_t, device)
            del moe
            cleanup_memory()

            gate = SampleClassAdaptiveFusion(16, 4, 0.10)
            gate.load_state_dict(f_info["gate_state"])
            gate.eval()
            with torch.no_grad():
                p_out, _ = gate(torch.tensor(p_tab), torch.tensor(p_moe), torch.tensor(w_moe))
            p_folds.append(p_out.numpy())
        probs = np.mean(p_folds, axis=0)

    # 5. #1 Geographic Foundation Model: MM-GeoTabPFN-208 (Clean, ClassBal, n_est=16)
    elif model_name == "mm_geotabpfn_208":
        bundle = joblib.load(os.path.join(WEIGHTS_DIR, "clean_208_geotabpfn_classbal_nest16_bundle.joblib"))
        X_161 = df_prep[FEAT_COLS_161].fillna(bundle["med_161"]).values.astype(np.float32)
        X_ph, _ = extract_phenology_features(df_prep)
        X_in = np.hstack([X_161, X_ph])
        X_env = X_161[:, 144:161]
        X_tv, y_tv = bundle["X_tv"], bundle["y_tv"]
        fold_indices = [0] if folds == "1" else list(range(len(bundle["folds"])))
        p_folds = []
        for f_i in fold_indices:
            f_info = bundle["folds"][f_i]
            clf_glob = make_tabpfn(device=device, n_estimators=16, seed=42)
            clf_glob.fit(X_tv[f_info["tr_idx"]], y_tv[f_info["tr_idx"]])
            p_glob = predict_in_chunks(clf_glob, X_in, chunk_size=chunk_size)
            del clf_glob
            cleanup_memory()

            exp_probs = np.zeros((len(X_in), 4, 4), dtype=np.float32)
            for e, sub_idx in enumerate(f_info["expert_sub_idx"]):
                clf_e = make_tabpfn(device=device, n_estimators=16, seed=42 + e)
                clf_e.fit(X_tv[sub_idx], y_tv[sub_idx])
                exp_probs[:, e, :] = predict_in_chunks(clf_e, X_in, chunk_size=chunk_size)
                del clf_e
                cleanup_memory()

            router = GeoTabPFNRouter(env_dim=17, num_experts=4, top_k=2)
            router.load_state_dict(f_info["router_state"])
            router.eval()
            with torch.no_grad():
                env_s = torch.tensor(f_info["router_scaler"].transform(X_env), dtype=torch.float32)
                p_gmoe, w_geo, _ = router(env_s, torch.tensor(exp_probs, dtype=torch.float32))

            fus = SampleClassAdaptiveFusion(16, 4, 0.25)
            fus.load_state_dict(f_info["fusion_state"])
            fus.eval()
            with torch.no_grad():
                p_final, _ = fus(torch.tensor(p_glob, dtype=torch.float32), p_gmoe, w_geo)
            p_folds.append(p_final.numpy())
        probs = np.mean(p_folds, axis=0)

    pred_id = probs.argmax(axis=1)
    out = pd.DataFrame({
        "pred_id": pred_id,
        "pred_class": [CLASS_NAMES[i] for i in pred_id],
        "prob_Rice": probs[:, 0],
        "prob_Maize": probs[:, 1],
        "prob_Sugarcane": probs[:, 2],
        "prob_Other": probs[:, 3],
    })
    return out


def main():
    parser = argparse.ArgumentParser(description="v6 5-Model CSV Inference")
    parser.add_argument("--input", required=True, help="Path to input CSV with 161 feature columns")
    parser.add_argument("--output", required=True, help="Path to output CSV")
    parser.add_argument("--model", default="mm_tabfuse_208", choices=ALL_MODELS)
    parser.add_argument("--folds", default="all", choices=["1", "all"], help="Use fold 1 (fast) or all 5 folds")
    parser.add_argument("--no-interpolate", action="store_true")
    parser.add_argument("--chunk-size", type=int, default=1024)
    args = parser.parse_args()

    df_in = pd.read_csv(args.input)
    res = predict(df_in, model_name=args.model, interpolate=not args.no_interpolate, folds=args.folds, chunk_size=args.chunk_size)
    df_out = pd.concat([df_in.reset_index(drop=True), res], axis=1)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    df_out.to_csv(args.output, index=False)
    print(f"Saved {len(df_out)} predictions ({args.model}) to {args.output}")


if __name__ == "__main__":
    main()
