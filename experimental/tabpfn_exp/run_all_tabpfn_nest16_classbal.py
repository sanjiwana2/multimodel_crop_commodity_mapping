import os
import sys
import gc
import time
import copy
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedGroupKFold, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingClassifier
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
from src.run_controlled_benchmark_161 import FEAT_COLS_161, compute_all_metrics, temporal_interpolate_dataframe
from src.phenology_features import extract_phenology_features
from run_geomoe_tabpfn_boost import (
    seed_everything, cleanup_memory, make_tabpfn,
    run_regional_experts, eval_pair, OUT_DIR
)
from run_l6_tabpfn_fusion import train_2way_fold, train_3way_fold


def get_global_nest16(tag, ds_name, X_tv, y_tv, groups_tv, X_te, device="cuda"):
    cache_path = os.path.join(OUT_DIR, f"TabPFN_v3.5_{tag}_{ds_name}_nest16_preds.npz")
    if os.path.exists(cache_path):
        d = np.load(cache_path)
        print(f"  [Cached Global n_est=16 {tag} | {ds_name}]", flush=True)
        return d["oof_p"], d["te_p_folds"]

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    oof_p = np.zeros((len(y_tv), 4), dtype=np.float32)
    te_folds = []
    for f_i, (tr_idx, val_idx) in enumerate(sgkf.split(X_tv, y_tv, groups=groups_tv), 1):
        clf = make_tabpfn(device, n_estimators=16, seed=42)
        clf.fit(X_tv[tr_idx], y_tv[tr_idx])
        oof_p[val_idx] = clf.predict_proba(X_tv[val_idx]).astype(np.float32)
        te_folds.append(clf.predict_proba(X_te).astype(np.float32))
        del clf
        cleanup_memory()
        time.sleep(0.3)
        print(f"    [Global n_est=16 {tag} | {ds_name}] Fold {f_i}/5 done", flush=True)
    te_folds = np.array(te_folds)
    np.savez(cache_path, oof_p=oof_p, te_p_folds=te_folds)
    return oof_p, te_folds


def get_classbal_reg_nest16(tag, ds_name, X_tv, X_env_tv, y_tv, groups_tv, X_te, device="cuda"):
    # Reuse Clean-208 cache name if present
    if ds_name == "Clean" and tag == "208":
        return run_regional_experts("classbal_nest16", X_tv, X_env_tv, y_tv, groups_tv, X_te, n_estimators=16, class_balanced=True, device=device)

    cache_path = os.path.join(OUT_DIR, f"geomoe4_classbal_nest16_{ds_name}_{tag}.npz")
    if os.path.exists(cache_path):
        d = np.load(cache_path)
        print(f"  [Cached ClassBal Reg n_est=16 {tag} | {ds_name}]", flush=True)
        return d["oof_exp"], d["te_exp_folds"]

    from sklearn.cluster import KMeans
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    oof_exp = np.zeros((len(y_tv), 4, 4), dtype=np.float32)
    te_exp_folds = []
    for f_i, (tr_idx, val_idx) in enumerate(sgkf.split(X_tv, y_tv, groups=groups_tv), 1):
        scaler = StandardScaler()
        env_tr = scaler.fit_transform(X_env_tv[tr_idx])
        km = KMeans(n_clusters=4, random_state=42, n_init=10).fit(env_tr)
        dists = km.transform(env_tr)
        k_keep = max(int(0.50 * len(tr_idx)), 400)
        y_tr_fold = y_tv[tr_idx]
        up_idx = np.where(y_tr_fold != 0)[0]
        ri_idx = np.where(y_tr_fold == 0)[0]

        val_exp_p = np.zeros((len(val_idx), 4, 4), dtype=np.float32)
        te_exp_p = np.zeros((len(X_te), 4, 4), dtype=np.float32)
        for e in range(4):
            up_keep_n = max(int(0.70 * len(up_idx)), 1)
            up_sel = up_idx[np.argsort(dists[up_idx, e])[:up_keep_n]]
            ri_need = max(k_keep - len(up_sel), int(0.30 * len(ri_idx)))
            ri_sel = ri_idx[np.argsort(dists[ri_idx, e])[:ri_need]]
            sub_idx = tr_idx[np.concatenate([up_sel, ri_sel])]
            clf = make_tabpfn(device, n_estimators=16, seed=42 + e)
            clf.fit(X_tv[sub_idx], y_tv[sub_idx])
            val_exp_p[:, e, :] = clf.predict_proba(X_tv[val_idx]).astype(np.float32)
            te_exp_p[:, e, :] = clf.predict_proba(X_te).astype(np.float32)
            del clf
            cleanup_memory()
            time.sleep(0.3)
        oof_exp[val_idx] = val_exp_p
        te_exp_folds.append(te_exp_p)
        print(f"    [ClassBal Reg n_est=16 {tag} | {ds_name}] Fold {f_i}/5 done", flush=True)
    te_exp_folds = np.array(te_exp_folds)
    np.savez(cache_path, oof_exp=oof_exp, te_exp_folds=te_exp_folds)
    return oof_exp, te_exp_folds


def get_gb208_oofs(ds_name, X_tv_208, y_tv, groups_tv, X_te_208):
    cache_path = os.path.join(OUT_DIR, f"gb208_oofs_{ds_name}.npz")
    if os.path.exists(cache_path):
        d = np.load(cache_path)
        return d["oof_gb"], d["te_gb_folds"]
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    oof_gb = np.zeros((len(y_tv), 4), dtype=np.float32)
    te_gb_folds = []
    for tr_idx, val_idx in sgkf.split(X_tv_208, y_tv, groups=groups_tv):
        clf = GradientBoostingClassifier(n_estimators=400, learning_rate=0.05, max_depth=5, subsample=0.8, random_state=42)
        clf.fit(X_tv_208[tr_idx], y_tv[tr_idx])
        oof_gb[val_idx] = clf.predict_proba(X_tv_208[val_idx]).astype(np.float32)
        te_gb_folds.append(clf.predict_proba(X_te_208).astype(np.float32))
    te_gb_folds = np.array(te_gb_folds)
    np.savez(cache_path, oof_gb=oof_gb, te_gb_folds=te_gb_folds)
    return oof_gb, te_gb_folds


def summarize_preds(name, ds_name, feat_tag, oof_p, te_p_folds, y_tv, y_te, cv_folds):
    va_l, te_l, rc_l, kp_l = [], [], [], []
    for f_i, (_, val_idx) in enumerate(cv_folds):
        va_l.append(compute_all_metrics(y_tv[val_idx], oof_p[val_idx].argmax(1)))
        pr_te = te_p_folds[f_i].argmax(1)
        te_l.append(compute_all_metrics(y_te, pr_te))
        rc_l.append(precision_recall_fscore_support(y_te, pr_te, labels=[0, 1, 2, 3], zero_division=0)[1] * 100)
        kp_l.append(cohen_kappa_score(y_te, pr_te))
    rm = np.mean(rc_l, axis=0)
    row = {
        "model": name,
        "dataset": ds_name,
        "features": feat_tag,
        "val_4c": f"{np.mean([m['acc_4class'] for m in va_l]):.2f} ± {np.std([m['acc_4class'] for m in va_l]):.2f}",
        "test_4c": round(float(np.mean([m["acc_4class"] for m in te_l])), 2),
        "non_rice_3c": round(float(np.mean([m["acc_non_padi_3class"] for m in te_l])), 2),
        "macro_f1": round(float(np.mean([m["f1_4class"] for m in te_l])), 4),
        "kappa": round(float(np.mean(kp_l)), 4),
        "rice": round(float(rm[0]), 1), "maize": round(float(rm[1]), 1), "sugar": round(float(rm[2]), 1), "other": round(float(rm[3]), 1),
    }
    print(f"  ==> [{ds_name:8s} | {feat_tag} | {name:32s}] Val={row['val_4c']} | Test4C={row['test_4c']:.2f}% | NR3C={row['non_rice_3c']:.2f}% | F1={row['macro_f1']:.4f}", flush=True)
    return row


def main():
    seed_everything(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.70, 0)
    print(f"Redoing ALL TabPFN models with n_estimators=16 + ClassBal GeoMoE on {device}", flush=True)

    df_clean = clean_dataset(pd.read_csv(os.path.join(ROOT_DIR, "Data", "Sample komoditas lengkap tanpa interpolasi.csv")))
    tr_c_idx, te_c_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42).split(df_clean, df_clean["label"], groups=df_clean["id"]))
    df_clean_tv = df_clean.iloc[tr_c_idx].copy().reset_index(drop=True)
    df_test = df_clean.iloc[te_c_idx].copy().reset_index(drop=True)
    test_tiles = set(df_test["id"])

    df_raw = clean_dataset(pd.read_csv(os.path.join(ROOT_DIR, "Data", "sample point komoditas_raw.csv")))
    df_comb_tv = temporal_interpolate_dataframe(df_raw[~df_raw["id"].isin(test_tiles)].copy().reset_index(drop=True))

    out_csv = os.path.join(OUT_DIR, "tabpfn_nest16_classbal_all_results.csv")
    all_rows = []

    for ds_name, df_tv in [("Clean", df_clean_tv), ("Combined", df_comb_tv)]:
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

        # Cached GB-208 and MM-GeoMoE-208
        oof_gb, te_gb = get_gb208_oofs(ds_name, X_tv_208, y_tv, groups_tv, X_te_208)
        moe_d = np.load(os.path.join(OUT_DIR, f"moe208_latents_{ds_name}.npz"))
        oof_moe, oof_wm, te_moe, te_wm = moe_d["oof_p"], moe_d["oof_w"], moe_d["te_p_folds"], moe_d["te_w_folds"]

        for tag, X_tr_f, X_te_f in [("161", X_tv_161, X_te_161), ("208", X_tv_208, X_te_208)]:
            print(f"\n--- {ds_name} | {tag}d ---", flush=True)
            oof_g, te_g = get_global_nest16(tag, ds_name, X_tr_f, y_tv, groups_tv, X_te_f, device=str(device))
            all_rows.append(summarize_preds("MM-TabPFN (n_est=16)", ds_name, tag, oof_g, te_g, y_tv, y_te, cv_folds))

            # MM-TabFuse (L6 2-Way: TabPFN_16 + MM-GeoMoE-208)
            oof_2w = np.zeros_like(oof_g); te_2w = []
            oof_3w = np.zeros_like(oof_g); te_3w = []
            for f_i, (tr_i, va_i) in enumerate(cv_folds):
                m2 = train_2way_fold(oof_g[tr_i], oof_moe[tr_i], oof_wm[tr_i], y_tv[tr_i], groups_tv[tr_i])
                m3 = train_3way_fold(oof_gb[tr_i], oof_moe[tr_i], oof_g[tr_i], oof_wm[tr_i], y_tv[tr_i], groups_tv[tr_i])
                with torch.no_grad():
                    p2v, _ = m2(torch.tensor(oof_g[va_i]), torch.tensor(oof_moe[va_i]), torch.tensor(oof_wm[va_i]))
                    p2t, _ = m2(torch.tensor(te_g[f_i]), torch.tensor(te_moe[f_i]), torch.tensor(te_wm[f_i]))
                    p3v, _ = m3(torch.tensor(oof_gb[va_i]), torch.tensor(oof_moe[va_i]), torch.tensor(oof_g[va_i]), torch.tensor(oof_wm[va_i]))
                    p3t, _ = m3(torch.tensor(te_gb[f_i]), torch.tensor(te_moe[f_i]), torch.tensor(te_g[f_i]), torch.tensor(te_wm[f_i]))
                oof_2w[va_i] = p2v.numpy(); te_2w.append(p2t.numpy())
                oof_3w[va_i] = p3v.numpy(); te_3w.append(p3t.numpy())

            all_rows.append(summarize_preds("MM-TabFuse (n_est=16)", ds_name, tag, oof_2w, te_2w, y_tv, y_te, cv_folds))
            all_rows.append(summarize_preds("L6 3-Way (n_est=16)", ds_name, tag, oof_3w, te_3w, y_tv, y_te, cv_folds))

            # Class-Balanced Regional GeoMoE-TabPFN + Global+ClassBal MM-GeoTabPFN
            oof_exp, te_exp = get_classbal_reg_nest16(tag, ds_name, X_tr_f, X_env_tv, y_tv, groups_tv, X_te_f, device=str(device))
            row_gm = eval_pair(f"MM-GeoTabPFN (n_est=16, ClassBal)", oof_g, te_g, oof_exp, te_exp, X_env_tv, X_env_te, y_tv, groups_tv, y_te, cv_folds)
            all_rows.append({
                "model": "R-GeoTabPFN (n_est=16, ClassBal)", "dataset": ds_name, "features": tag,
                "val_4c": "—", "test_4c": row_gm["reg_test_4c"], "non_rice_3c": row_gm["reg_nr3c"],
                "macro_f1": "—", "kappa": "—", "rice": "—", "maize": "—", "sugar": "—", "other": "—"
            })
            all_rows.append({
                "model": "MM-GeoTabPFN (n_est=16, ClassBal)", "dataset": ds_name, "features": tag,
                "val_4c": row_gm["val_4c"], "test_4c": row_gm["test_4c"], "non_rice_3c": row_gm["non_rice_3c"],
                "macro_f1": row_gm["macro_f1"], "kappa": row_gm["kappa"],
                "rice": row_gm["rice"], "maize": row_gm["maize"], "sugar": row_gm["sugar"], "other": row_gm["other"]
            })
            pd.DataFrame(all_rows).to_csv(out_csv, index=False)

    print("\nSaved ALL n_est=16 + ClassBal results to:", out_csv, flush=True)


if __name__ == "__main__":
    main()
