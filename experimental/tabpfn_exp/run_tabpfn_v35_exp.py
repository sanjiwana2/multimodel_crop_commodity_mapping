import os
import sys
import gc
import time
import random
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold, GroupShuffleSplit
from sklearn.metrics import precision_recall_fscore_support, cohen_kappa_score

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


def run_cv(name, dataset_name, X_tv, y_tv, groups_tv, X_te, y_te, device="cuda"):
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    npz_path = os.path.join(OUT_DIR, f"{name}_{dataset_name}_preds.npz")
    va_l, te_l, rec_l, kap_l = [], [], [], []
    oof_p = np.zeros((len(y_tv), 4), dtype=np.float32)
    te_p_folds = []

    t0 = time.time()
    if os.path.exists(npz_path):
        d = np.load(npz_path)
        oof_p = d["oof_p"]
        te_p_folds = list(d["te_p_folds"])
        for f_i, (_, val_idx) in enumerate(sgkf.split(X_tv, y_tv, groups=groups_tv)):
            pr_va = oof_p[val_idx].argmax(1)
            pr_te = te_p_folds[f_i].argmax(1)
            va_l.append(compute_all_metrics(y_tv[val_idx], pr_va))
            te_l.append(compute_all_metrics(y_te, pr_te))
            rec_l.append(precision_recall_fscore_support(y_te, pr_te, labels=[0, 1, 2, 3], zero_division=0)[1] * 100)
            kap_l.append(cohen_kappa_score(y_te, pr_te))
        print(f"  [Loaded cached {name} | {dataset_name}]", flush=True)
    else:
        for f_i, (tr_idx, val_idx) in enumerate(sgkf.split(X_tv, y_tv, groups=groups_tv), 1):
            fold_npz = os.path.join(OUT_DIR, f"{name}_{dataset_name}_fold{f_i}.npz")
            if os.path.exists(fold_npz):
                fd = np.load(fold_npz)
                p_va = fd["p_va"]
                p_te = fd["p_te"]
                print(f"  [Loaded fold cache {name} | {dataset_name} Fold {f_i}/5]", flush=True)
            else:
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
                p_va = clf.predict_proba(X_tv[val_idx]).astype(np.float32)
                p_te = clf.predict_proba(X_te).astype(np.float32)
                np.savez(fold_npz, p_va=p_va, p_te=p_te)
                del clf
                cleanup_memory()
                time.sleep(1.0)

            oof_p[val_idx] = p_va
            te_p_folds.append(p_te)

            pr_va = p_va.argmax(1)
            pr_te = p_te.argmax(1)
            va_l.append(compute_all_metrics(y_tv[val_idx], pr_va))
            te_l.append(compute_all_metrics(y_te, pr_te))
            rec_l.append(precision_recall_fscore_support(y_te, pr_te, labels=[0, 1, 2, 3], zero_division=0)[1] * 100)
            kap_l.append(cohen_kappa_score(y_te, pr_te))
            vram_gb = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if device == "cuda" else 0.0
            print(
                f"  [{name} | {dataset_name}] Fold {f_i}/5: "
                f"Val4C={va_l[-1]['acc_4class']:.2f}%, Test4C={te_l[-1]['acc_4class']:.2f}%, "
                f"NR3C={te_l[-1]['acc_non_padi_3class']:.2f}% | PeakVRAM={vram_gb:.2f}GB",
                flush=True,
            )

        np.savez(
            npz_path,
            oof_p=oof_p,
            te_p_folds=np.array(te_p_folds),
            y_tv=y_tv,
            y_te=y_te,
            groups_tv=groups_tv,
        )

    elapsed = time.time() - t0
    rm = np.mean(rec_l, axis=0)
    row = {
        "model": name,
        "dataset": dataset_name,
        "val_4c_mean": float(np.mean([m["acc_4class"] for m in va_l])),
        "val_4c_std": float(np.std([m["acc_4class"] for m in va_l])),
        "test_4c": float(np.mean([m["acc_4class"] for m in te_l])),
        "test_3c": float(np.mean([m["acc_3class_padi_jagung_others"] for m in te_l])),
        "test_2c": float(np.mean([m["acc_2class_padi_others"] for m in te_l])),
        "non_rice_3c": float(np.mean([m["acc_non_padi_3class"] for m in te_l])),
        "macro_f1": float(np.mean([m["f1_4class"] for m in te_l])),
        "kappa": float(np.mean(kap_l)),
        "rice_recall": float(rm[0]),
        "maize_recall": float(rm[1]),
        "sugar_recall": float(rm[2]),
        "other_recall": float(rm[3]),
        "time_s": round(elapsed, 1),
    }
    print(f"==> [{name} | {dataset_name}] Test4C={row['test_4c']:.2f}% | NR3C={row['non_rice_3c']:.2f}% | F1={row['macro_f1']:.4f} | Time={elapsed:.1f}s", flush=True)
    return row


def main():
    seed_everything(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.75, 0)
    print(f"Using device: {device} ({torch.cuda.get_device_name(0) if device=='cuda' else 'CPU'})", flush=True)

    df_clean = clean_dataset(pd.read_csv(os.path.join(ROOT_DIR, "Data", "Sample komoditas lengkap tanpa interpolasi.csv")))
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    tr_c_idx, te_c_idx = next(gss.split(df_clean, df_clean["label"], groups=df_clean["id"]))
    df_clean_tv = df_clean.iloc[tr_c_idx].copy().reset_index(drop=True)
    df_test = df_clean.iloc[te_c_idx].copy().reset_index(drop=True)
    test_tiles = set(df_test["id"])

    df_raw = clean_dataset(pd.read_csv(os.path.join(ROOT_DIR, "Data", "sample point komoditas_raw.csv")))
    df_comb_tv = temporal_interpolate_dataframe(df_raw[~df_raw["id"].isin(test_tiles)].copy().reset_index(drop=True))

    rows = []
    for ds_name, df_tv in [("Clean", df_clean_tv), ("Combined", df_comb_tv)]:
        y_tv, groups_tv, y_te = df_tv["label"].values, df_tv["id"].values, df_test["label"].values
        med = df_tv[FEAT_COLS_161].median()
        X_tv_161 = df_tv[FEAT_COLS_161].fillna(med).values.astype(np.float32)
        X_te_161 = df_test[FEAT_COLS_161].fillna(med).values.astype(np.float32)
        X_tv_ph, _ = extract_phenology_features(df_tv)
        X_te_ph, _ = extract_phenology_features(df_test)
        X_tv_208 = np.hstack([X_tv_161, X_tv_ph])
        X_te_208 = np.hstack([X_te_161, X_te_ph])

        rows.append(run_cv("TabPFN_v3.5_161", ds_name, X_tv_161, y_tv, groups_tv, X_te_161, y_te, device=device))
        rows.append(run_cv("TabPFN_v3.5_208", ds_name, X_tv_208, y_tv, groups_tv, X_te_208, y_te, device=device))

    out_csv = os.path.join(OUT_DIR, "tabpfn_v35_results.csv")
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print("Saved results to:", out_csv, flush=True)


if __name__ == "__main__":
    main()
