import os
import sys
import time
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
EXP_DIR = os.path.join(ROOT_DIR, "experimental", "tabpfn_exp")
if EXP_DIR not in sys.path:
    sys.path.insert(0, EXP_DIR)

from data_utils import clean_dataset
from src.run_controlled_benchmark_161 import FEAT_COLS_161, compute_all_metrics
from src.phenology_features import extract_phenology_features
from run_geomoe_tabpfn_boost import (
    seed_everything, cleanup_memory, make_tabpfn,
    run_regional_experts, eval_pair, OUT_DIR
)


def run_global_nest32(X_tv, y_tv, groups_tv, X_te, device="cuda"):
    cache_path = os.path.join(OUT_DIR, "TabPFN_v3.5_208_Clean_nest32_preds.npz")
    if os.path.exists(cache_path):
        d = np.load(cache_path)
        return d["oof_p"], d["te_p_folds"]

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    oof_p = np.zeros((len(y_tv), 4), dtype=np.float32)
    te_folds = []
    for f_i, (tr_idx, val_idx) in enumerate(sgkf.split(X_tv, y_tv, groups=groups_tv), 1):
        clf = make_tabpfn(device, n_estimators=32, seed=42)
        clf.fit(X_tv[tr_idx], y_tv[tr_idx])
        oof_p[val_idx] = clf.predict_proba(X_tv[val_idx]).astype(np.float32)
        te_folds.append(clf.predict_proba(X_te).astype(np.float32))
        del clf
        cleanup_memory()
        time.sleep(0.3)
        print(f"    [Global n_est=32] Fold {f_i}/5 done", flush=True)
    te_folds = np.array(te_folds)
    np.savez(cache_path, oof_p=oof_p, te_p_folds=te_folds)
    return oof_p, te_folds


def main():
    seed_everything(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.70, 0)
    print(f"Running Clean-208 n_estimators=32 Boost Experiment on {device}", flush=True)

    df_clean = clean_dataset(pd.read_csv(os.path.join(ROOT_DIR, "Data", "Sample komoditas lengkap tanpa interpolasi.csv")))
    tr_c_idx, te_c_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42).split(df_clean, df_clean["label"], groups=df_clean["id"]))
    df_tv = df_clean.iloc[tr_c_idx].copy().reset_index(drop=True)
    df_test = df_clean.iloc[te_c_idx].copy().reset_index(drop=True)

    y_tv, groups_tv, y_te = df_tv["label"].values, df_tv["id"].values, df_test["label"].values
    med = df_tv[FEAT_COLS_161].median()
    X_tv_161 = df_tv[FEAT_COLS_161].fillna(med).values.astype(np.float32)
    X_te_161 = df_test[FEAT_COLS_161].fillna(med).values.astype(np.float32)
    X_tv_ph, _ = extract_phenology_features(df_tv)
    X_te_ph, _ = extract_phenology_features(df_test)
    X_tv_208 = np.hstack([X_tv_161, X_tv_ph])
    X_te_208 = np.hstack([X_te_161, X_te_ph])
    X_env_tv, X_env_te = X_tv_161[:, 144:161], X_te_161[:, 144:161]
    cv_folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42).split(df_tv, y_tv, groups=groups_tv))

    oof_g32, te_g32 = run_global_nest32(X_tv_208, y_tv, groups_tv, X_te_208, device=str(device))
    g32_te_acc = np.mean([compute_all_metrics(y_te, te_g32[i].argmax(1))["acc_4class"] for i in range(5)])
    g32_te_nr = np.mean([compute_all_metrics(y_te, te_g32[i].argmax(1))["acc_non_padi_3class"] for i in range(5)])
    g32_te_f1 = np.mean([compute_all_metrics(y_te, te_g32[i].argmax(1))["f1_4class"] for i in range(5)])
    print(f"  ==> [Standalone Global TabPFN n_est=32      ] Test4C={g32_te_acc:.2f}% | NR3C={g32_te_nr:.2f}% | F1={g32_te_f1:.4f}", flush=True)

    oof_cb32, te_cb32 = run_regional_experts("classbal_nest32", X_tv_208, X_env_tv, y_tv, groups_tv, X_te_208, n_estimators=32, class_balanced=True, device=str(device))
    row = eval_pair("MM-GeoTabPFN (n_est=32, ClassBal Reg)", oof_g32, te_g32, oof_cb32, te_cb32, X_env_tv, X_env_te, y_tv, groups_tv, y_te, cv_folds)

    out_csv = os.path.join(OUT_DIR, "geomoe_tabpfn_nest32_results.csv")
    pd.DataFrame([row]).to_csv(out_csv, index=False)
    print("\nSaved n_est=32 results to:", out_csv, flush=True)


if __name__ == "__main__":
    main()
