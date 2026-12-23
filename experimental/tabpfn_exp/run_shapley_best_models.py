import os
import sys
import gc
import random
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold, GroupShuffleSplit
from sklearn.metrics import f1_score, precision_recall_fscore_support

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
SRC_DIR = os.path.join(ROOT_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

OUT_DIR = os.path.join(ROOT_DIR, "experimental", "tabpfn_exp")
os.environ["SKB_DATA_DIRECTORY"] = os.path.join(OUT_DIR, "skrub_cache")

from data_utils import clean_dataset
from src.run_controlled_benchmark_161 import FEAT_COLS_161, compute_all_metrics, temporal_interpolate_dataframe
from src.phenology_features import extract_phenology_features
from experimental.tabpfn_exp.run_geomoe_tabpfn import (
    extract_regional_expert_oofs,
    train_router_fold,
    train_blend_fold,
)
from experimental.tabpfn_exp.run_modality_ablation_shapley import run_or_load_tabpfn, compute_exact_shapley


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def eval_global_plus_geomoe(tag, ds_name, X_tr_sub, X_env_tv, y_tv, groups_tv, X_te_sub, X_env_te, y_te, glob_tag, device):
    oof_glob, te_glob_folds = run_or_load_tabpfn(glob_tag, ds_name, X_tr_sub, y_tv, groups_tv, X_te_sub, device=device)
    oof_exp, te_exp_folds = extract_regional_expert_oofs(tag, ds_name, X_tr_sub, X_env_tv, y_tv, groups_tv, X_te_sub, X_env_te, device=device)

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    cv_folds = list(sgkf.split(X_tr_sub, y_tv, groups=groups_tv))

    oof_gmoe = np.zeros((len(y_tv), 4), dtype=np.float32)
    oof_w = np.zeros((len(y_tv), 4), dtype=np.float32)
    te_gmoe_f, te_w_f = [], []
    for f_i, (tr_idx, val_idx) in enumerate(cv_folds):
        router, sc = train_router_fold(X_env_tv[tr_idx], oof_exp[tr_idx], y_tv[tr_idx], groups_tv[tr_idx])
        with torch.no_grad():
            pva, wva, _ = router(torch.tensor(sc.transform(X_env_tv[val_idx]), dtype=torch.float32), torch.tensor(oof_exp[val_idx], dtype=torch.float32))
            pte, wte, _ = router(torch.tensor(sc.transform(X_env_te), dtype=torch.float32), torch.tensor(te_exp_folds[f_i], dtype=torch.float32))
        oof_gmoe[val_idx], oof_w[val_idx] = pva.numpy(), wva.numpy()
        te_gmoe_f.append(pte.numpy())
        te_w_f.append(wte.numpy())

    te_l, rc_l = [], []
    for f_i, (tr_idx, _) in enumerate(cv_folds):
        fus = train_blend_fold(oof_glob[tr_idx], oof_gmoe[tr_idx], oof_w[tr_idx], y_tv[tr_idx], groups_tv[tr_idx])
        with torch.no_grad():
            pte, _ = fus(torch.tensor(te_glob_folds[f_i]), torch.tensor(te_gmoe_f[f_i]), torch.tensor(te_w_f[f_i]))
        pr = pte.numpy().argmax(1)
        te_l.append(compute_all_metrics(y_te, pr))
        rc_l.append(precision_recall_fscore_support(y_te, pr, labels=[0, 1, 2, 3], zero_division=0)[1] * 100)

    rm = np.mean(rc_l, axis=0)
    return {
        "test_4c": float(np.mean([m["acc_4class"] for m in te_l])),
        "non_rice_3c": float(np.mean([m["acc_non_padi_3class"] for m in te_l])),
        "macro_f1": float(np.mean([m["f1_4class"] for m in te_l])),
        "rice": float(rm[0]),
        "maize": float(rm[1]),
        "sugar": float(rm[2]),
        "other": float(rm[3]),
    }


def eval_global_only(tag, ds_name, X_tr_sub, y_tv, groups_tv, X_te_sub, y_te, device):
    oof_p, te_p_folds = run_or_load_tabpfn(tag, ds_name, X_tr_sub, y_tv, groups_tv, X_te_sub, device=device)
    te_l, rc_l = [], []
    for f_i in range(5):
        pr = te_p_folds[f_i].argmax(1)
        te_l.append(compute_all_metrics(y_te, pr))
        rc_l.append(precision_recall_fscore_support(y_te, pr, labels=[0, 1, 2, 3], zero_division=0)[1] * 100)
    rm = np.mean(rc_l, axis=0)
    return {
        "test_4c": float(np.mean([m["acc_4class"] for m in te_l])),
        "non_rice_3c": float(np.mean([m["acc_non_padi_3class"] for m in te_l])),
        "macro_f1": float(np.mean([m["f1_4class"] for m in te_l])),
        "rice": float(rm[0]),
        "maize": float(rm[1]),
        "sugar": float(rm[2]),
        "other": float(rm[3]),
    }


def main():
    seed_everything(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.75, 0)

    df_clean = clean_dataset(pd.read_csv(os.path.join(ROOT_DIR, "Data", "Sample komoditas lengkap tanpa interpolasi.csv")))
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    tr_c_idx, te_c_idx = next(gss.split(df_clean, df_clean["label"], groups=df_clean["id"]))
    df_clean_tv = df_clean.iloc[tr_c_idx].copy().reset_index(drop=True)
    df_test = df_clean.iloc[te_c_idx].copy().reset_index(drop=True)
    test_tiles = set(df_test["id"])

    df_raw = clean_dataset(pd.read_csv(os.path.join(ROOT_DIR, "Data", "sample point komoditas_raw.csv")))
    df_comb_tv = temporal_interpolate_dataframe(df_raw[~df_raw["id"].isin(test_tiles)].copy().reset_index(drop=True))

    configs = [
        ("Global+GeoMoE_TabPFN_208", "Clean", df_clean_tv, True),
        ("Global+GeoMoE_TabPFN_161", "Combined", df_comb_tv, False),
    ]

    shap_rows = []
    for model_name, ds_name, df_tv, use_pheno in configs:
        y_tv, groups_tv, y_te = df_tv["label"].values, df_tv["id"].values, df_test["label"].values
        med = df_tv[FEAT_COLS_161].median()
        X_tv_161 = df_tv[FEAT_COLS_161].fillna(med).values.astype(np.float32)
        X_te_161 = df_test[FEAT_COLS_161].fillna(med).values.astype(np.float32)

        if use_pheno:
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
            sfx = ""
            full_glob_tag = "TabPFN_v3.5_208"
            full_gm_tag = "208"
        else:
            X_tv_opt, X_te_opt = X_tv_161[:, :120], X_te_161[:, :120]
            X_tv_sar, X_te_sar = X_tv_161[:, 120:144], X_te_161[:, 120:144]
            X_tv_env, X_te_env = X_tv_161[:, 144:161], X_te_161[:, 144:161]
            sfx = "_161"
            full_glob_tag = "TabPFN_v3.5_161"
            full_gm_tag = "161"

        X_env_rout_tv, X_env_rout_te = X_tv_161[:, 144:161], X_te_161[:, 144:161]
        print(f"\n=== Shapley for {model_name} ({ds_name}) ===", flush=True)

        # Coalitions without Env-Spatial (Global TabPFN only, since GeoMoE router requires Env)
        res = {
            frozenset(["O"]): eval_global_only(f"TabPFN_Opt{sfx}", ds_name, X_tv_opt, y_tv, groups_tv, X_te_opt, y_te, device),
            frozenset(["S"]): eval_global_only(f"TabPFN_SAR{sfx}", ds_name, X_tv_sar, y_tv, groups_tv, X_te_sar, y_te, device),
            frozenset(["O", "S"]): eval_global_only(f"TabPFN_OptSAR{sfx}", ds_name, np.hstack([X_tv_opt, X_tv_sar]), y_tv, groups_tv, np.hstack([X_te_opt, X_te_sar]), y_te, device),
        }
        # Coalitions with Env-Spatial (Global + GeoMoE_TabPFN)
        res[frozenset(["E"])] = eval_global_plus_geomoe(f"Env{sfx}", ds_name, X_tv_env, X_env_rout_tv, y_tv, groups_tv, X_te_env, X_env_rout_te, y_te, f"TabPFN_Env{sfx}", device)
        res[frozenset(["O", "E"])] = eval_global_plus_geomoe(f"OptEnv{sfx}", ds_name, np.hstack([X_tv_opt, X_tv_env]), X_env_rout_tv, y_tv, groups_tv, np.hstack([X_te_opt, X_te_env]), X_env_rout_te, y_te, f"TabPFN_OptEnv{sfx}", device)
        res[frozenset(["S", "E"])] = eval_global_plus_geomoe(f"SAREnv{sfx}", ds_name, np.hstack([X_tv_sar, X_tv_env]), X_env_rout_tv, y_tv, groups_tv, np.hstack([X_te_sar, X_te_env]), X_env_rout_te, y_te, f"TabPFN_SAREnv{sfx}", device)
        res[frozenset(["O", "S", "E"])] = eval_global_plus_geomoe(full_gm_tag, ds_name, np.hstack([X_tv_opt, X_tv_sar, X_tv_env]), X_env_rout_tv, y_tv, groups_tv, np.hstack([X_te_opt, X_te_sar, X_te_env]), X_env_rout_te, y_te, full_glob_tag, device)

        maj_4c = float((y_te == 0).mean() * 100.0)
        maj_f1 = float(f1_score(y_te, np.zeros_like(y_te), average="macro", zero_division=0))
        baselines = {"test_4c": maj_4c, "non_rice_3c": 0.0, "macro_f1": maj_f1, "rice": 100.0, "maize": 0.0, "sugar": 0.0, "other": 0.0}

        for mkey, base_v in baselines.items():
            v_map = {k: v[mkey] for k, v in res.items()}
            sh = compute_exact_shapley(v_map, base_v)
            shap_rows.append({
                "model": model_name,
                "dataset": ds_name,
                "metric": mkey,
                "baseline_empty": round(base_v, 4),
                "shap_Optical": sh["O"],
                "shap_SAR": sh["S"],
                "shap_EnvSpatial": sh["E"],
                "full_value": round(v_map[frozenset(["O", "S", "E"])], 4),
            })
            print(f"  [{model_name} | {mkey:11s}] Opt={sh['O']:+.4f}, Env={sh['E']:+.4f}, SAR={sh['S']:+.4f} (Full={v_map[frozenset(['O','S','E'])]:.4f})", flush=True)

    out_csv = os.path.join(OUT_DIR, "best_models_shapley_results.csv")
    pd.DataFrame(shap_rows).to_csv(out_csv, index=False)
    print("\nSaved best-model Shapley results to:", out_csv, flush=True)


if __name__ == "__main__":
    main()
