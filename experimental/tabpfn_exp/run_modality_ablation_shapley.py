import os
import sys
import gc
import time
import random
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold, GroupShuffleSplit
from sklearn.metrics import cohen_kappa_score, precision_recall_fscore_support

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
SRC_DIR = os.path.join(ROOT_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

OUT_DIR = os.path.join(ROOT_DIR, "experimental", "tabpfn_exp")
os.makedirs(OUT_DIR, exist_ok=True)
os.environ["SKB_DATA_DIRECTORY"] = os.path.join(OUT_DIR, "skrub_cache")

from tabpfn import TabPFNClassifier
from data_utils import clean_dataset
from src.run_controlled_benchmark_161 import FEAT_COLS_161, compute_all_metrics, temporal_interpolate_dataframe
from src.phenology_features import extract_phenology_features

WEIGHT_PATH = os.path.join(ROOT_DIR, "TabFPN", "tabpfn-v3.5-20260909.safetensors")


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def cleanup_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def run_or_load_tabpfn(tag, ds_name, X_tv, y_tv, groups_tv, X_te, device="cuda"):
    cache_path = os.path.join(OUT_DIR, f"{tag}_{ds_name}_preds.npz")
    if os.path.exists(cache_path):
        d = np.load(cache_path)
        print(f"  [Cached {tag} | {ds_name}]", flush=True)
        return d["oof_p"], d["te_p_folds"]

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    oof_p = np.zeros((len(y_tv), 4), dtype=np.float32)
    te_p_folds = []
    for f_i, (tr_idx, val_idx) in enumerate(sgkf.split(X_tv, y_tv, groups=groups_tv), 1):
        clf = TabPFNClassifier(
            model_path=WEIGHT_PATH,
            device=device,
            ignore_pretraining_limits=True,
            n_estimators=4,
            fit_mode="low_memory",
            memory_saving_mode=True,
            keep_cache_on_device=False,
            inference_precision="autocast",
            n_preprocessing_jobs=1,
            random_state=42,
        )
        clf.fit(X_tv[tr_idx], y_tv[tr_idx])
        oof_p[val_idx] = clf.predict_proba(X_tv[val_idx]).astype(np.float32)
        te_p_folds.append(clf.predict_proba(X_te).astype(np.float32))
        del clf
        cleanup_memory()
        time.sleep(0.5)
        print(f"    [{tag} | {ds_name}] Fold {f_i}/5 done", flush=True)

    te_p_folds = np.array(te_p_folds)
    np.savez(cache_path, oof_p=oof_p, te_p_folds=te_p_folds)
    return oof_p, te_p_folds


def eval_preds(tag, ds_name, n_mod, n_feat, oof_p, te_p_folds, y_tv, groups_tv, y_te):
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    va_l, te_l, rc_l, kp_l = [], [], [], []
    for f_i, (_, val_idx) in enumerate(sgkf.split(y_tv, y_tv, groups=groups_tv)):
        va_l.append(compute_all_metrics(y_tv[val_idx], oof_p[val_idx].argmax(1)))
        pr_te = te_p_folds[f_i].argmax(1)
        te_l.append(compute_all_metrics(y_te, pr_te))
        rc_l.append(precision_recall_fscore_support(y_te, pr_te, labels=[0, 1, 2, 3], zero_division=0)[1] * 100)
        kp_l.append(cohen_kappa_score(y_te, pr_te))
    rm = np.mean(rc_l, axis=0)
    return {
        "modalities": tag,
        "num_modalities": n_mod,
        "num_features": n_feat,
        "dataset": ds_name,
        "val_4c": f"{np.mean([m['acc_4class'] for m in va_l]):.2f} ± {np.std([m['acc_4class'] for m in va_l]):.2f}",
        "test_4c": round(float(np.mean([m["acc_4class"] for m in te_l])), 2),
        "non_rice_3c": round(float(np.mean([m["acc_non_padi_3class"] for m in te_l])), 2),
        "macro_f1": round(float(np.mean([m["f1_4class"] for m in te_l])), 4),
        "kappa": round(float(np.mean(kp_l)), 4),
        "rice": round(float(rm[0]), 1),
        "maize": round(float(rm[1]), 1),
        "sugar": round(float(rm[2]), 1),
        "other": round(float(rm[3]), 1),
    }


def compute_exact_shapley(v_map, baseline_val):
    """Exact 3-player Shapley values over players O (Optical), S (SAR), E (EnvSpatial)."""
    players = ["O", "S", "E"]
    # Weights for |S|=0: 2!0!/3!=1/3, |S|=1: 1!1!/3!=1/6, |S|=2: 0!2!/3!=1/3
    shap = {}
    for p in players:
        others = [q for q in players if q != p]
        s0 = frozenset()
        s1a = frozenset([others[0]])
        s1b = frozenset([others[1]])
        s2 = frozenset(others)
        val = (
            (1.0 / 3.0) * (v_map[frozenset([p])] - baseline_val)
            + (1.0 / 6.0) * (v_map[s1a | {p}] - v_map[s1a])
            + (1.0 / 6.0) * (v_map[s1b | {p}] - v_map[s1b])
            + (1.0 / 3.0) * (v_map[s2 | {p}] - v_map[s2])
        )
        shap[p] = round(float(val), 4)
    return shap


def main():
    seed_everything(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.75, 0)
    print(f"Running 1/2/3-Modality TabPFN Ablation + Exact Shapley on {device}", flush=True)

    df_clean = clean_dataset(pd.read_csv(os.path.join(ROOT_DIR, "Data", "Sample komoditas lengkap tanpa interpolasi.csv")))
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    tr_c_idx, te_c_idx = next(gss.split(df_clean, df_clean["label"], groups=df_clean["id"]))
    df_clean_tv = df_clean.iloc[tr_c_idx].copy().reset_index(drop=True)
    df_test = df_clean.iloc[te_c_idx].copy().reset_index(drop=True)
    test_tiles = set(df_test["id"])

    df_raw = clean_dataset(pd.read_csv(os.path.join(ROOT_DIR, "Data", "sample point komoditas_raw.csv")))
    df_comb_tv = temporal_interpolate_dataframe(df_raw[~df_raw["id"].isin(test_tiles)].copy().reset_index(drop=True))

    all_rows = []
    shap_rows = []

    for ds_name, df_tv in [("Clean", df_clean_tv), ("Combined", df_comb_tv)]:
        y_tv, groups_tv, y_te = df_tv["label"].values, df_tv["id"].values, df_test["label"].values
        med = df_tv[FEAT_COLS_161].median()
        X_tv_161 = df_tv[FEAT_COLS_161].fillna(med).values.astype(np.float32)
        X_te_161 = df_test[FEAT_COLS_161].fillna(med).values.astype(np.float32)
        X_tv_ph, ph_names = extract_phenology_features(df_tv)
        X_te_ph, _ = extract_phenology_features(df_test)

        sar_ph_idx = [i for i, n in enumerate(ph_names) if n.startswith(("vv_", "vh_"))]
        env_ph_idx = [i for i, n in enumerate(ph_names) if n.startswith(("chirps_", "wet_"))]
        opt_ph_idx = [i for i in range(len(ph_names)) if i not in set(sar_ph_idx) | set(env_ph_idx)]

        X_tv_opt = np.hstack([X_tv_161[:, :120], X_tv_ph[:, opt_ph_idx]])
        X_te_opt = np.hstack([X_te_161[:, :120], X_te_ph[:, opt_ph_idx]])
        X_tv_sar = np.hstack([X_tv_161[:, 120:144], X_tv_ph[:, sar_ph_idx]])
        X_te_sar = np.hstack([X_te_161[:, 120:144], X_te_ph[:, sar_ph_idx]])
        X_tv_env = np.hstack([X_tv_161[:, 144:161], X_tv_ph[:, env_ph_idx]])
        X_te_env = np.hstack([X_te_161[:, 144:161], X_te_ph[:, env_ph_idx]])

        print(f"\n--- {ds_name} ---", flush=True)
        subsets = [
            ("Opt", frozenset(["O"]), 1, "TabPFN_Opt", X_tv_opt, X_te_opt),
            ("SAR", frozenset(["S"]), 1, "TabPFN_SAR", X_tv_sar, X_te_sar),
            ("Env", frozenset(["E"]), 1, "TabPFN_Env", X_tv_env, X_te_env),
            ("Opt+SAR", frozenset(["O", "S"]), 2, "TabPFN_OptSAR", np.hstack([X_tv_opt, X_tv_sar]), np.hstack([X_te_opt, X_te_sar])),
            ("Opt+Env", frozenset(["O", "E"]), 2, "TabPFN_OptEnv", np.hstack([X_tv_opt, X_tv_env]), np.hstack([X_te_opt, X_te_env])),
            ("SAR+Env", frozenset(["S", "E"]), 2, "TabPFN_SAREnv", np.hstack([X_tv_sar, X_tv_env]), np.hstack([X_te_sar, X_te_env])),
            ("Opt+SAR+Env (Full 208)", frozenset(["O", "S", "E"]), 3, "TabPFN_v3.5_208", np.hstack([X_tv_161, X_tv_ph]), np.hstack([X_te_161, X_te_ph])),
        ]

        res_map = {}
        for label, fset, n_mod, tag, Xtr, Xte in subsets:
            oof_p, te_p = run_or_load_tabpfn(tag, ds_name, Xtr, y_tv, groups_tv, Xte, device=device)
            row = eval_preds(label, ds_name, n_mod, Xtr.shape[1], oof_p, te_p, y_tv, groups_tv, y_te)
            all_rows.append(row)
            res_map[fset] = row
            print(f"  [{ds_name:8s} | {label:22s} ({Xtr.shape[1]:3d}d)] Test4C={row['test_4c']:.2f}% | NR3C={row['non_rice_3c']:.2f}% | F1={row['macro_f1']:.4f} | R={row['rice']}% M={row['maize']}% S={row['sugar']}% O={row['other']}%", flush=True)

        # Majority baseline on holdout (~66.56% Rice) for empty coalition
        maj_4c = float((y_te == 0).mean() * 100.0)
        # Empty coalition NR-3C & Macro F1 (predicting majority class 0 -> 0% NR-3C, F1 ~ 0.1998)
        from sklearn.metrics import f1_score as sk_f1
        maj_f1 = float(sk_f1(y_te, np.zeros_like(y_te), average="macro", zero_division=0))
        for metric_key, base_v in [("test_4c", maj_4c), ("non_rice_3c", 0.0), ("macro_f1", maj_f1)]:
            v_map = {k: v[metric_key] for k, v in res_map.items()}
            sh = compute_exact_shapley(v_map, base_v)
            shap_rows.append({"dataset": ds_name, "metric": metric_key, "baseline_empty": round(base_v, 4), "shap_Optical": sh["O"], "shap_SAR": sh["S"], "shap_EnvSpatial": sh["E"], "full_model": v_map[frozenset(["O", "S", "E"])]})
            print(f"  [Shapley {ds_name:8s} | {metric_key:11s}] Opt={sh['O']:+.4f}, SAR={sh['S']:+.4f}, Env={sh['E']:+.4f} (Full={v_map[frozenset(['O','S','E'])]:.4f})", flush=True)

    pd.DataFrame(all_rows).to_csv(os.path.join(OUT_DIR, "modality_ablation_results.csv"), index=False)
    pd.DataFrame(shap_rows).to_csv(os.path.join(OUT_DIR, "modality_shapley_results.csv"), index=False)
    print("\nSaved modality ablation and Shapley CSVs.", flush=True)


if __name__ == "__main__":
    main()
