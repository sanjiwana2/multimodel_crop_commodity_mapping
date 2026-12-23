import os
import sys
import copy
import joblib
import random
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedGroupKFold, GroupShuffleSplit
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import cohen_kappa_score, f1_score, precision_recall_fscore_support, confusion_matrix

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
SRC_DIR = os.path.join(ROOT_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from data_utils import clean_dataset
from src.run_controlled_benchmark_161 import FEAT_COLS_161, compute_all_metrics, temporal_interpolate_dataframe
from src.phenology_features import extract_phenology_features
from models.adaptive_fusion import (
    TrainableProbabilityFusion,
    ClassAdaptiveFusion,
    SampleAdaptiveFusion,
    SampleClassAdaptiveFusion,
)

CACHE_PATH = os.path.join(ROOT_DIR, "experimental", "rprs_calibration", "oof_cache.npz")
OUT_DIR = os.path.join(ROOT_DIR, "experimental", "l5_pheno_adaptive_fusion")
os.makedirs(OUT_DIR, exist_ok=True)
plt.rcParams["font.family"] = "DejaVu Sans"
CLASS_NAMES = ["Rice", "Maize", "Sugarcane", "Other"]


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_fusion_fold(model_fn, p_gb_tr, p_moe_tr, w_moe_tr, y_tr, groups_tr, beta=0.5, is_mlp=False):
    seed_everything(42)
    sgkf_in = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=42)
    fit_sub, es_sub = next(sgkf_in.split(p_gb_tr, y_tr, groups=groups_tr))

    pgb_f = torch.tensor(p_gb_tr[fit_sub], dtype=torch.float32)
    pmoe_f = torch.tensor(p_moe_tr[fit_sub], dtype=torch.float32)
    wmoe_f = torch.tensor(w_moe_tr[fit_sub], dtype=torch.float32)
    y_f = torch.tensor(y_tr[fit_sub], dtype=torch.long)

    pgb_v = torch.tensor(p_gb_tr[es_sub], dtype=torch.float32)
    pmoe_v = torch.tensor(p_moe_tr[es_sub], dtype=torch.float32)
    wmoe_v = torch.tensor(w_moe_tr[es_sub], dtype=torch.float32)
    y_v = torch.tensor(y_tr[es_sub], dtype=torch.long)

    model = model_fn()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=(1e-4 if is_mlp else 0.0))
    best_loss, best_state, no_imp = float("inf"), copy.deepcopy(model.state_dict()), 0

    for _ in range(200):
        model.train()
        opt.zero_grad()
        p_out, lam = model(pgb_f, pmoe_f, wmoe_f) if is_mlp else model(pgb_f, pmoe_f)
        loss = -torch.log(torch.gather(p_out, 1, y_f[:, None]).clamp(min=1e-7)).mean() + beta * ((lam - 0.10) ** 2).mean()
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            pv, _ = model(pgb_v, pmoe_v, wmoe_v) if is_mlp else model(pgb_v, pmoe_v)
            vl = float(-torch.log(torch.gather(pv, 1, y_v[:, None]).clamp(min=1e-7)).mean())
        if vl < best_loss - 1e-5:
            best_loss = vl
            best_state = copy.deepcopy(model.state_dict())
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= 25:
                break

    model.load_state_dict(best_state)
    model.eval()
    return model


def infer_fusion(model, p_gb, p_moe, w_moe, is_mlp=False):
    with torch.no_grad():
        pg = torch.tensor(p_gb, dtype=torch.float32)
        pm = torch.tensor(p_moe, dtype=torch.float32)
        wm = torch.tensor(w_moe, dtype=torch.float32)
        p_out, lam = model(pg, pm, wm) if is_mlp else model(pg, pm)
        return p_out.numpy(), lam.numpy()


def main():
    seed_everything(42)
    d = np.load(CACHE_PATH)
    oof_p_moe, oof_w_moe = d["oof_p_moe"], d["oof_w_moe"]
    te_p_moe_mean, te_w_moe_mean = d["te_p_moe_mean"], d["te_w_moe_mean"]

    df_clean = clean_dataset(pd.read_csv(os.path.join(ROOT_DIR, "Data", "Sample komoditas lengkap tanpa interpolasi.csv")))
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    _, te_idx = next(gss.split(df_clean, df_clean["label"], groups=df_clean["id"]))
    df_test = df_clean.iloc[te_idx].copy().reset_index(drop=True)
    test_tiles = set(df_test["id"])

    df_raw = clean_dataset(pd.read_csv(os.path.join(ROOT_DIR, "Data", "sample point komoditas_raw.csv")))
    df_tv = temporal_interpolate_dataframe(df_raw[~df_raw["id"].isin(test_tiles)].copy().reset_index(drop=True))
    y_tv, groups_tv, y_te = df_tv["label"].values, df_tv["id"].values, df_test["label"].values

    med = df_tv[FEAT_COLS_161].median()
    X_tv_161 = df_tv[FEAT_COLS_161].fillna(med).values.astype(np.float32)
    X_te_161 = df_test[FEAT_COLS_161].fillna(med).values.astype(np.float32)
    X_tv_ph, _ = extract_phenology_features(df_tv)
    X_te_ph, _ = extract_phenology_features(df_test)
    X_tv_208 = np.hstack([X_tv_161, X_tv_ph])
    X_te_208 = np.hstack([X_te_161, X_te_ph])

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    cv_folds = list(sgkf.split(df_tv, y_tv, groups=groups_tv))

    oof_p_gb208 = np.zeros((len(y_tv), 4), dtype=np.float32)
    te_p_gb208 = []
    for f_i, (tr_idx, val_idx) in enumerate(cv_folds, 1):
        gb_path = os.path.join(OUT_DIR, f"gb_208_fold{f_i}.joblib")
        if os.path.exists(gb_path):
            clf = joblib.load(gb_path)
        else:
            clf = GradientBoostingClassifier(n_estimators=400, learning_rate=0.05, max_depth=5, subsample=0.8, random_state=42)
            clf.fit(X_tv_208[tr_idx], y_tv[tr_idx])
            joblib.dump(clf, gb_path)
        oof_p_gb208[val_idx] = clf.predict_proba(X_tv_208[val_idx])
        te_p_gb208.append(clf.predict_proba(X_te_208))
        print(f"  [GB_208] Fold {f_i}/5 ready.", flush=True)

    configs = ["L0_PhenoGB", "L1_Fixed_0.10", "L2_Global", "L3_Class", "L4_Sample", "L5_PhenoGB_MoE"]
    te_metrics = {k: [] for k in configs}
    va_metrics = {k: [] for k in configs}
    class_prf = {k: [] for k in configs}
    l5_lams = []
    cm_l5_total = np.zeros((4, 4), dtype=np.int64)

    for f_i, (tr_idx, val_idx) in enumerate(cv_folds):
        p_gb_te = te_p_gb208[f_i]

        # L0 & L1
        for k, p_va, p_te in [
            ("L0_PhenoGB", oof_p_gb208[val_idx], p_gb_te),
            ("L1_Fixed_0.10", 0.90 * oof_p_gb208[val_idx] + 0.10 * oof_p_moe[val_idx], 0.90 * p_gb_te + 0.10 * te_p_moe_mean),
        ]:
            va_metrics[k].append(compute_all_metrics(y_tv[val_idx], p_va.argmax(1)))
            te_metrics[k].append((compute_all_metrics(y_te, p_te.argmax(1)), cohen_kappa_score(y_te, p_te.argmax(1)), f1_score(y_te, p_te.argmax(1), average="weighted")))
            class_prf[k].append(precision_recall_fscore_support(y_te, p_te.argmax(1), labels=[0,1,2,3], zero_division=0)[:3])

        # L2..L5
        for k, fn, is_mlp in [
            ("L2_Global", lambda: TrainableProbabilityFusion(0.10), False),
            ("L3_Class", lambda: ClassAdaptiveFusion(4, 0.10), False),
            ("L4_Sample", lambda: SampleAdaptiveFusion(16, 0.10), True),
            ("L5_PhenoGB_MoE", lambda: SampleClassAdaptiveFusion(16, 4, 0.10), True),
        ]:
            m_fit = train_fusion_fold(fn, oof_p_gb208[tr_idx], oof_p_moe[tr_idx], oof_w_moe[tr_idx], y_tv[tr_idx], groups_tv[tr_idx], beta=0.5, is_mlp=is_mlp)
            p_va, _ = infer_fusion(m_fit, oof_p_gb208[val_idx], oof_p_moe[val_idx], oof_w_moe[val_idx], is_mlp=is_mlp)
            p_te, lam_te = infer_fusion(m_fit, p_gb_te, te_p_moe_mean, te_w_moe_mean, is_mlp=is_mlp)
            va_metrics[k].append(compute_all_metrics(y_tv[val_idx], p_va.argmax(1)))
            te_metrics[k].append((compute_all_metrics(y_te, p_te.argmax(1)), cohen_kappa_score(y_te, p_te.argmax(1)), f1_score(y_te, p_te.argmax(1), average="weighted")))
            class_prf[k].append(precision_recall_fscore_support(y_te, p_te.argmax(1), labels=[0,1,2,3], zero_division=0)[:3])
            if k == "L5_PhenoGB_MoE":
                torch.save(m_fit.state_dict(), os.path.join(OUT_DIR, f"l5_fusion_fold{f_i+1}.pth"))
                l5_lams.append(lam_te)
                cm_l5_total += confusion_matrix(y_te, p_te.argmax(1), labels=[0,1,2,3])

    summary_rows = []
    for k in configs:
        val4c = float(np.mean([m["acc_4class"] for m in va_metrics[k]]))
        acc4 = float(np.mean([x[0]["acc_4class"] for x in te_metrics[k]]))
        acc2 = float(np.mean([x[0]["acc_2class_padi_others"] for x in te_metrics[k]]))
        nr3 = float(np.mean([x[0]["acc_non_padi_3class"] for x in te_metrics[k]]))
        f1m = float(np.mean([x[0]["f1_4class"] for x in te_metrics[k]]))
        kap = float(np.mean([x[1] for x in te_metrics[k]]))
        f1w = float(np.mean([x[2] for x in te_metrics[k]]))
        r_m = np.mean([x[1] * 100 for x in class_prf[k]], axis=0)
        summary_rows.append({
            "model": k, "val_4c": val4c, "test_4c": acc4, "test_2c": acc2, "non_rice_3c": nr3,
            "macro_f1": f1m, "weighted_f1": f1w, "kappa": kap,
            "rice_recall": r_m[0], "maize_recall": r_m[1], "sugar_recall": r_m[2], "other_recall": r_m[3],
        })
        print(f"[{k:15s}] Val4C={val4c:.2f}% | Test4C={acc4:.2f}% | NR3C={nr3:.2f}% | F1={f1m:.4f} | Kappa={kap:.4f} | R={r_m[0]:.1f}% M={r_m[1]:.1f}% S={r_m[2]:.1f}% O={r_m[3]:.1f}%", flush=True)

    pd.DataFrame(summary_rows).to_csv(os.path.join(OUT_DIR, "l5_pheno_results.csv"), index=False)

    # Save L5 Confusion Matrix & Lambda Diagnostic figure
    l5_lam_all = np.vstack(l5_lams)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.6), dpi=300)
    cm_norm = cm_l5_total.astype(float) / cm_l5_total.sum(axis=1, keepdims=True) * 100.0
    ax1.imshow(cm_norm, cmap="Blues", vmin=0, vmax=100)
    for r in range(4):
        for c in range(4):
            val = cm_norm[r, c]
            ax1.text(c, r, f"{val:.1f}%\n({cm_l5_total[r, c]/5.0:.1f})", ha="center", va="center", fontsize=8.2, fontweight="bold" if r == c else "normal", color="white" if val > 55 else "#0F172A")
    ax1.set_xticks(range(4)); ax1.set_yticks(range(4))
    ax1.set_xticklabels(CLASS_NAMES, fontweight="bold"); ax1.set_yticklabels(CLASS_NAMES, fontweight="bold")
    ax1.set_xlabel("Predicted", fontweight="bold"); ax1.set_ylabel("True", fontweight="bold")
    ax1.set_title(f"(a) L5_PhenoGB_MoE 5-Fold Confusion Matrix\n4C Acc: {np.trace(cm_l5_total)/cm_l5_total.sum()*100:.2f}%", fontweight="bold")

    ax2.boxplot([l5_lam_all[:, i] for i in range(4)], tick_labels=CLASS_NAMES, patch_artist=True, boxprops=dict(facecolor="#CBD5E1", color="#0F172A"))
    ax2.axhline(0.10, color="#DC2626", linestyle="--", lw=1.2, label="Init lambda_0 = 0.10")
    ax2.set_ylabel("Learned Sample+Class Weight lambda_c(x)", fontweight="bold")
    ax2.set_title("(b) L5 Learned Trust Weight Distribution (CompactGeoMoE Weight)", fontweight="bold")
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "l5_pheno_diagnostics.png"), dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved L5 package to:", OUT_DIR, flush=True)


if __name__ == "__main__":
    main()
