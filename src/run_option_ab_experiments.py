import os
import sys
import time
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import StratifiedGroupKFold, GroupShuffleSplit
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import f1_score

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from data_utils import clean_dataset
from dataset import CommodityDataset
from models import CompactGeoMoEModel
from src.run_controlled_benchmark_161 import (
    FEAT_COLS_161,
    compute_all_metrics,
    summarize_folds,
    temporal_interpolate_dataframe,
    EarlyStoppingState,
)


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_option_ab(
    output_dir: str = os.path.join(ROOT_DIR, "experimental", "option_ab"),
    epochs: int = 60,
    patience: int = 18,
    balance_weight: float = 0.01,
):
    seed_everything(42)
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Option A & B Benchmark] Device: {device} | Output: {output_dir}", flush=True)

    # Exact 161-variable interpolated_combined split (n=5,138 train/val, n=634 holdout test)
    df_clean = clean_dataset(pd.read_csv(os.path.join(ROOT_DIR, "Data", "Sample komoditas lengkap tanpa interpolasi.csv")))
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    tv_idx, te_idx = next(gss.split(df_clean, df_clean["label"], groups=df_clean["id"]))
    df_test_fixed = df_clean.iloc[te_idx].copy().reset_index(drop=True)
    test_tiles = set(df_test_fixed["id"])

    df_raw = clean_dataset(pd.read_csv(os.path.join(ROOT_DIR, "Data", "sample point komoditas_raw.csv")))
    df_raw_tv_pool = df_raw[~df_raw["id"].isin(test_tiles)].copy().reset_index(drop=True)
    df_tv = temporal_interpolate_dataframe(df_raw_tv_pool)

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    cv_folds = list(sgkf.split(df_tv, df_tv["label"], groups=df_tv["id"]))

    ds_tv = CommodityDataset(df_tv, is_training=True)
    ds_te = CommodityDataset(df_test_fixed, is_training=False, stats=ds_tv.stats)
    test_loader = DataLoader(ds_te, batch_size=64, shuffle=False)

    n_tv = len(df_tv)
    n_te = len(df_test_fixed)

    # =========================================================================
    # OPTION B: CompactGeoMoE + Tabular Residual Skip + 5-Fold Ensemble
    # =========================================================================
    print("\n=== OPTION B: CompactGeoMoE_Skip_CE (5-Fold Spatial CV) ===", flush=True)
    oof_probs_b = np.zeros((n_tv, 4), dtype=np.float32)
    oof_weights_b = np.zeros((n_tv, 4), dtype=np.float32)
    oof_z_b = np.zeros((n_tv, 192), dtype=np.float32)

    test_probs_b_folds = []
    test_weights_b_folds = []
    test_z_b_folds = []

    b_tr_list, b_val_list, b_te_list = [], [], []
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    for fold_idx, (tr_idx, val_idx) in enumerate(cv_folds, 1):
        tr_loader = DataLoader(Subset(ds_tv, tr_idx), batch_size=32, shuffle=True)
        val_loader = DataLoader(Subset(ds_tv, val_idx), batch_size=64, shuffle=False)
        tr_eval_loader = DataLoader(Subset(ds_tv, tr_idx), batch_size=64, shuffle=False)

        model = CompactGeoMoEModel(num_experts=4, top_k=2, num_classes=4, use_coords=True).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        es = EarlyStoppingState(patience=patience)

        for epoch in range(1, epochs + 1):
            model.train()
            for b in tr_loader:
                opt.zero_grad()
                out = model(
                    b["x_optical"].to(device), b["x_sar"].to(device), b["x_temp"].to(device),
                    b["coords"].to(device), b["topo"].to(device), b["chirps"].to(device),
                    b["optical_quality"].to(device),
                )
                loss = criterion(out["logits"], b["label"].to(device)) + balance_weight * out["balance_loss"]
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                opt.step()
            sched.step()

            model.eval()
            vp, vt = [], []
            with torch.no_grad():
                for b in val_loader:
                    out = model(
                        b["x_optical"].to(device), b["x_sar"].to(device), b["x_temp"].to(device),
                        b["coords"].to(device), b["topo"].to(device), b["chirps"].to(device),
                        b["optical_quality"].to(device),
                    )
                    vp.extend(out["preds"].cpu().numpy())
                    vt.extend(b["label"].numpy())
            es.step(f1_score(vt, vp, average="macro", zero_division=0), model)
            if es.stop:
                break

        es.restore(model)
        if fold_idx == 1:
            torch.save(model.state_dict(), os.path.join(output_dir, "CompactGeoMoE_fold1.pth"))

        def extract_loader(loader):
            model.eval()
            ps, ws, zs, ys = [], [], [], []
            with torch.no_grad():
                for b in loader:
                    out = model(
                        b["x_optical"].to(device), b["x_sar"].to(device), b["x_temp"].to(device),
                        b["coords"].to(device), b["topo"].to(device), b["chirps"].to(device),
                        b["optical_quality"].to(device),
                    )
                    ps.append(out["probabilities"].cpu().numpy())
                    ws.append(out["expert_weights"].cpu().numpy())
                    zs.append(out["z"].cpu().numpy())
                    ys.append(b["label"].numpy())
            return np.vstack(ps), np.vstack(ws), np.vstack(zs), np.concatenate(ys)

        p_tr, _, _, y_tr = extract_loader(tr_eval_loader)
        p_va, w_va, z_va, y_va = extract_loader(val_loader)
        p_te, w_te, z_te, y_te = extract_loader(test_loader)

        oof_probs_b[val_idx] = p_va
        oof_weights_b[val_idx] = w_va
        oof_z_b[val_idx] = z_va

        test_probs_b_folds.append(p_te)
        test_weights_b_folds.append(w_te)
        test_z_b_folds.append(z_te)

        b_tr_list.append(compute_all_metrics(y_tr, p_tr.argmax(1)))
        b_val_list.append(compute_all_metrics(y_va, p_va.argmax(1)))
        b_te_list.append(compute_all_metrics(y_te, p_te.argmax(1)))

        print(f"  Fold {fold_idx}: Val 4C={b_val_list[-1]['acc_4class']:.2f}% | Test 4C={b_te_list[-1]['acc_4class']:.2f}% | Non-Rice={b_te_list[-1]['acc_non_padi_3class']:.2f}%", flush=True)

    # Option B 5-Fold Soft-Voting Ensemble
    p_te_ens_b = np.mean(test_probs_b_folds, axis=0)
    w_te_mean_b = np.mean(test_weights_b_folds, axis=0)
    z_te_mean_b = np.mean(test_z_b_folds, axis=0)
    y_test_arr = df_test_fixed["label"].values.astype(np.int64)
    y_tv_arr = df_tv["label"].values.astype(np.int64)

    m_b_oof = compute_all_metrics(y_tv_arr, oof_probs_b.argmax(1))
    m_b_ens = compute_all_metrics(y_test_arr, p_te_ens_b.argmax(1))
    print(f"  [Option B 5-Fold Ensemble] Test 4C={m_b_ens['acc_4class']:.2f}% (F1={m_b_ens['f1_4class']:.4f}) | Non-Rice={m_b_ens['acc_non_padi_3class']:.2f}%", flush=True)

    # =========================================================================
    # OPTION A: Hybrid Geo-MoE + Gradient Boosting (OOF Stacking & Blending)
    # =========================================================================
    print("\n=== OPTION A: Hybrid Geo-MoE + Gradient Boosting ===", flush=True)
    med = df_tv[FEAT_COLS_161].median()
    X_tv_raw = df_tv[FEAT_COLS_161].fillna(med).values.astype(np.float32)
    X_te_raw = df_test_fixed[FEAT_COLS_161].fillna(med).values.astype(np.float32)

    # Raw GradientBoosting 5-fold OOF & test probs (same protocol as Table 5)
    oof_probs_gb = np.zeros((n_tv, 4), dtype=np.float32)
    test_probs_gb_folds = []
    gb_tr_l, gb_val_l, gb_te_l = [], [], []

    # Option A1: Hybrid Stacking (161 raw + 4 OOF probs + 4 router weights + 16 PCA(z))
    stack_tr_l, stack_val_l, stack_te_l = [], [], []
    test_probs_stack_folds = []

    for fold_idx, (tr_idx, val_idx) in enumerate(cv_folds, 1):
        # 1. Pure GB
        clf_gb = GradientBoostingClassifier(n_estimators=400, learning_rate=0.05, max_depth=5, subsample=0.8, random_state=42)
        clf_gb.fit(X_tv_raw[tr_idx], y_tv_arr[tr_idx])
        p_gb_va = clf_gb.predict_proba(X_tv_raw[val_idx])
        p_gb_te = clf_gb.predict_proba(X_te_raw)
        oof_probs_gb[val_idx] = p_gb_va
        test_probs_gb_folds.append(p_gb_te)
        gb_tr_l.append(compute_all_metrics(y_tv_arr[tr_idx], clf_gb.predict(X_tv_raw[tr_idx])))
        gb_val_l.append(compute_all_metrics(y_tv_arr[val_idx], p_gb_va.argmax(1)))
        gb_te_l.append(compute_all_metrics(y_test_arr, p_gb_te.argmax(1)))

        # 2. Hybrid Stacking (fit scaler+PCA strictly on tr_idx OOF embeddings)
        scaler = StandardScaler()
        z_tr_s = scaler.fit_transform(oof_z_b[tr_idx])
        z_va_s = scaler.transform(oof_z_b[val_idx])
        z_te_s = scaler.transform(z_te_mean_b)

        pca = PCA(n_components=16, random_state=42)
        z_tr_p = pca.fit_transform(z_tr_s)
        z_va_p = pca.transform(z_va_s)
        z_te_p = pca.transform(z_te_s)

        X_tr_hyb = np.hstack([X_tv_raw[tr_idx], oof_probs_b[tr_idx], oof_weights_b[tr_idx], z_tr_p])
        X_va_hyb = np.hstack([X_tv_raw[val_idx], oof_probs_b[val_idx], oof_weights_b[val_idx], z_va_p])
        X_te_hyb = np.hstack([X_te_raw, p_te_ens_b, w_te_mean_b, z_te_p])

        clf_hyb = GradientBoostingClassifier(n_estimators=400, learning_rate=0.05, max_depth=4, subsample=0.8, random_state=42)
        clf_hyb.fit(X_tr_hyb, y_tv_arr[tr_idx])

        p_st_tr = clf_hyb.predict_proba(X_tr_hyb)
        p_st_va = clf_hyb.predict_proba(X_va_hyb)
        p_st_te = clf_hyb.predict_proba(X_te_hyb)
        test_probs_stack_folds.append(p_st_te)

        stack_tr_l.append(compute_all_metrics(y_tv_arr[tr_idx], p_st_tr.argmax(1)))
        stack_val_l.append(compute_all_metrics(y_tv_arr[val_idx], p_st_va.argmax(1)))
        stack_te_l.append(compute_all_metrics(y_test_arr, p_st_te.argmax(1)))
        print(f"  [Hybrid Stack Fold {fold_idx}] Val 4C={stack_val_l[-1]['acc_4class']:.2f}% | Test 4C={stack_te_l[-1]['acc_4class']:.2f}% | Non-Rice={stack_te_l[-1]['acc_non_padi_3class']:.2f}%", flush=True)

    p_te_ens_gb = np.mean(test_probs_gb_folds, axis=0)
    p_te_ens_stack = np.mean(test_probs_stack_folds, axis=0)
    m_gb_ens = compute_all_metrics(y_test_arr, p_te_ens_gb.argmax(1))
    m_stack_ens = compute_all_metrics(y_test_arr, p_te_ens_stack.argmax(1))

    # Option A2: Validation-tuned probability blending (alpha * GB + (1 - alpha) * CompactGeoMoE)
    best_alpha, best_val_acc = 0.5, -1.0
    for alpha in np.linspace(0.1, 0.9, 17):
        p_blend_oof = alpha * oof_probs_gb + (1.0 - alpha) * oof_probs_b
        acc_v = (p_blend_oof.argmax(1) == y_tv_arr).mean() * 100.0
        if acc_v > best_val_acc:
            best_val_acc = acc_v
            best_alpha = float(alpha)

    p_blend_te = best_alpha * p_te_ens_gb + (1.0 - best_alpha) * p_te_ens_b
    m_blend_oof = compute_all_metrics(y_tv_arr, (best_alpha * oof_probs_gb + (1.0 - best_alpha) * oof_probs_b).argmax(1))
    m_blend_te = compute_all_metrics(y_test_arr, p_blend_te.argmax(1))
    print(f"  [Option A2 Blend alpha={best_alpha:.2f}] OOF Val 4C={m_blend_oof['acc_4class']:.2f}% | Test 4C={m_blend_te['acc_4class']:.2f}% (F1={m_blend_te['f1_4class']:.4f}) | Non-Rice={m_blend_te['acc_non_padi_3class']:.2f}%", flush=True)

    # Assemble summary table
    rows = []
    def add_fold_row(name, tr_l, val_l, te_l):
        rec = {"model": name}
        rec.update(summarize_folds(tr_l, "train"))
        rec.update(summarize_folds(val_l, "val"))
        rec.update(summarize_folds(te_l, "test"))
        rows.append(rec)

    def add_ens_row(name, m_val, m_te):
        rec = {"model": name}
        for k, v in m_val.items():
            rec[f"val_{k}_mean"] = float(v)
            rec[f"val_{k}_std"] = 0.0
        for k, v in m_te.items():
            rec[f"test_{k}_mean"] = float(v)
            rec[f"test_{k}_std"] = 0.0
        rows.append(rec)

    add_fold_row("OptionB_CompactGeoMoE_FoldMean", b_tr_list, b_val_list, b_te_list)
    add_ens_row("OptionB_CompactGeoMoE_5FoldEnsemble", m_b_oof, m_b_ens)
    add_fold_row("OptionA1_HybridGeoMoE_GB_Stack_FoldMean", stack_tr_l, stack_val_l, stack_te_l)
    add_ens_row("OptionA1_HybridGeoMoE_GB_Stack_5FoldEnsemble", compute_all_metrics(y_tv_arr, oof_probs_gb.argmax(1)), m_stack_ens)
    add_fold_row("GradientBoosting_Subsample_FoldMean", gb_tr_l, gb_val_l, gb_te_l)
    add_ens_row("GradientBoosting_5FoldEnsemble", compute_all_metrics(y_tv_arr, oof_probs_gb.argmax(1)), m_gb_ens)
    add_ens_row(f"OptionA2_Blend_GB_GeoMoE_alpha_{best_alpha:.2f}", m_blend_oof, m_blend_te)

    df_out = pd.DataFrame(rows).sort_values("test_acc_4class_mean", ascending=False).reset_index(drop=True)
    df_out.to_csv(os.path.join(output_dir, "option_ab_results.csv"), index=False)

    # Merge with published Table 5 baselines
    base_csv = os.path.join(ROOT_DIR, "experiments", "new_results", "interpolated_combined", "master_benchmark_summary.csv")
    df_base = pd.read_csv(base_csv)
    df_all = pd.concat([df_base, df_out], ignore_index=True).sort_values("test_acc_4class_mean", ascending=False).reset_index(drop=True)
    df_all.to_csv(os.path.join(output_dir, "option_ab_vs_all_baselines.csv"), index=False)

    md_path = os.path.join(output_dir, "OPTION_AB_REPORT.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Option A & Option B Benchmark vs. All 161-Variable Baselines (Combined Interpolated)\n\n")
        f.write(f"- **Dataset**: `interpolated_combined` (`n = {n_tv}` train/val, `n = {n_te}` spatial holdout test)\n")
        f.write(f"- **Best Blend Weight (tuned strictly on OOF Val)**: `alpha = {best_alpha:.2f}` (`GB`) + `{1.0 - best_alpha:.2f}` (`CompactGeoMoE`)\n\n")
        f.write("| Model | Val 4C (%) | Test 4C (%) | Test Macro F1 | Test 2C Rice (%) | Test Non-Rice 3C (%) |\n")
        f.write("| :--- | :---: | :---: | :---: | :---: | :---: |\n")
        for _, r in df_all.iterrows():
            f.write(
                f"| **{r['model']}** | {r['val_acc_4class_mean']:.2f} ± {r['val_acc_4class_std']:.2f} | "
                f"**{r['test_acc_4class_mean']:.2f}** | {r['test_f1_4class_mean']:.4f} | "
                f"{r['test_acc_2class_padi_others_mean']:.2f} | {r['test_acc_non_padi_3class_mean']:.2f} |\n"
            )
    print(f"\n[DONE] Saved Option A & B results to {output_dir}", flush=True)


if __name__ == "__main__":
    run_option_ab()
