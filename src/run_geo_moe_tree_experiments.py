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
from models import CompactGeoMoEModel, CompactGeoMoESoftTreeModel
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


def run_tree_expert_prototypes(
    output_dir: str = os.path.join(ROOT_DIR, "experimental", "tree_experts"),
    epochs: int = 60,
    patience: int = 18,
    balance_weight: float = 0.01,
):
    seed_everything(42)
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Tree-Expert Geo-MoE Benchmark] Device: {device} | Output: {output_dir}", flush=True)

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

    n_tv, n_te = len(df_tv), len(df_test_fixed)
    y_tv_arr = df_tv["label"].values.astype(np.int64)
    y_test_arr = df_test_fixed["label"].values.astype(np.int64)

    # =========================================================================
    # PROTOTYPE #3: End-to-End Differentiable Soft-Tree Experts
    # =========================================================================
    print("\n=== PROTOTYPE #3: CompactGeoMoE_SoftTree (End-to-End PyTorch) ===", flush=True)
    p3_tr_l, p3_val_l, p3_te_l = [], [], []
    oof_probs_p3 = np.zeros((n_tv, 4), dtype=np.float32)
    oof_w_p3 = np.zeros((n_tv, 4), dtype=np.float32)
    oof_z_p3 = np.zeros((n_tv, 192), dtype=np.float32)
    te_probs_p3_folds, te_w_p3_folds, te_z_p3_folds = [], [], []

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    for fold_idx, (tr_idx, val_idx) in enumerate(cv_folds, 1):
        tr_loader = DataLoader(Subset(ds_tv, tr_idx), batch_size=32, shuffle=True)
        val_loader = DataLoader(Subset(ds_tv, val_idx), batch_size=64, shuffle=False)
        tr_eval_loader = DataLoader(Subset(ds_tv, tr_idx), batch_size=64, shuffle=False)

        model = CompactGeoMoESoftTreeModel(
            num_experts=4, top_k=2, num_trees=8, tree_depth=4, num_classes=4, use_coords=True
        ).to(device)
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
            torch.save(model.state_dict(), os.path.join(output_dir, "Prototype3_SoftTree_fold1.pth"))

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

        oof_probs_p3[val_idx] = p_va
        oof_w_p3[val_idx] = w_va
        oof_z_p3[val_idx] = z_va
        te_probs_p3_folds.append(p_te)
        te_w_p3_folds.append(w_te)
        te_z_p3_folds.append(z_te)

        p3_tr_l.append(compute_all_metrics(y_tr, p_tr.argmax(1)))
        p3_val_l.append(compute_all_metrics(y_va, p_va.argmax(1)))
        p3_te_l.append(compute_all_metrics(y_te, p_te.argmax(1)))
        print(f"  Fold {fold_idx}: Val 4C={p3_val_l[-1]['acc_4class']:.2f}% | Test 4C={p3_te_l[-1]['acc_4class']:.2f}% | Non-Rice={p3_te_l[-1]['acc_non_padi_3class']:.2f}%", flush=True)

    p_te_ens_p3 = np.mean(te_probs_p3_folds, axis=0)
    w_te_mean_p3 = np.mean(te_w_p3_folds, axis=0)
    z_te_mean_p3 = np.mean(te_z_p3_folds, axis=0)
    m_p3_oof = compute_all_metrics(y_tv_arr, oof_probs_p3.argmax(1))
    m_p3_ens = compute_all_metrics(y_test_arr, p_te_ens_p3.argmax(1))
    print(f"  [Prototype #3 5-Fold Ensemble] Test 4C={m_p3_ens['acc_4class']:.2f}% (F1={m_p3_ens['f1_4class']:.4f}) | Non-Rice={m_p3_ens['acc_non_padi_3class']:.2f}%", flush=True)

    # =========================================================================
    # PROTOTYPE #1: 4 Specialized GBDT Experts Inside Stream 1 (Using SoftTree/CompactGeoMoE Router)
    # =========================================================================
    print("\n=== PROTOTYPE #1: GeoMoE_4_GBDT_Experts (Router-Weighted GBDT Experts inside Stream 1) ===", flush=True)
    med = df_tv[FEAT_COLS_161].median()
    X_tv_raw = df_tv[FEAT_COLS_161].fillna(med).values.astype(np.float32)
    X_te_raw = df_test_fixed[FEAT_COLS_161].fillna(med).values.astype(np.float32)

    p1_tr_l, p1_val_l, p1_te_l = [], [], []
    te_probs_p1_folds = []

    for fold_idx, (tr_idx, val_idx) in enumerate(cv_folds, 1):
        scaler = StandardScaler()
        z_tr_s = scaler.fit_transform(oof_z_p3[tr_idx])
        z_va_s = scaler.transform(oof_z_p3[val_idx])
        z_te_s = scaler.transform(z_te_mean_p3)

        pca = PCA(n_components=16, random_state=42)
        z_tr_p = pca.fit_transform(z_tr_s)
        z_va_p = pca.transform(z_va_s)
        z_te_p = pca.transform(z_te_s)

        X_tr_in = np.hstack([X_tv_raw[tr_idx], z_tr_p])
        X_va_in = np.hstack([X_tv_raw[val_idx], z_va_p])
        X_te_in = np.hstack([X_te_raw, z_te_p])

        # Train 4 specialized GBDT experts weighted by GeoCloudRouter weights (plus 0.05 floor)
        p_tr_exp = np.zeros((len(tr_idx), 4, 4), dtype=np.float32)
        p_va_exp = np.zeros((len(val_idx), 4, 4), dtype=np.float32)
        p_te_exp = np.zeros((len(X_te_in), 4, 4), dtype=np.float32)

        for e in range(4):
            sw = oof_w_p3[tr_idx, e] + 0.05
            clf_e = GradientBoostingClassifier(
                n_estimators=250, learning_rate=0.05, max_depth=4, subsample=0.8, random_state=42 + e
            )
            clf_e.fit(X_tr_in, y_tv_arr[tr_idx], sample_weight=sw)
            p_tr_exp[:, e, :] = clf_e.predict_proba(X_tr_in)
            p_va_exp[:, e, :] = clf_e.predict_proba(X_va_in)
            p_te_exp[:, e, :] = clf_e.predict_proba(X_te_in)

        # Route via GeoCloudRouter weights (Top-2 sparse weights)
        p_tr_final = np.sum(oof_w_p3[tr_idx, :, None] * p_tr_exp, axis=1)
        p_va_final = np.sum(oof_w_p3[val_idx, :, None] * p_va_exp, axis=1)
        p_te_final = np.sum(w_te_mean_p3[:, :, None] * p_te_exp, axis=1)
        te_probs_p1_folds.append(p_te_final)

        p1_tr_l.append(compute_all_metrics(y_tv_arr[tr_idx], p_tr_final.argmax(1)))
        p1_val_l.append(compute_all_metrics(y_tv_arr[val_idx], p_va_final.argmax(1)))
        p1_te_l.append(compute_all_metrics(y_test_arr, p_te_final.argmax(1)))
        print(f"  Fold {fold_idx}: Val 4C={p1_val_l[-1]['acc_4class']:.2f}% | Test 4C={p1_te_l[-1]['acc_4class']:.2f}% | Non-Rice={p1_te_l[-1]['acc_non_padi_3class']:.2f}%", flush=True)

    p_te_ens_p1 = np.mean(te_probs_p1_folds, axis=0)
    m_p1_ens = compute_all_metrics(y_test_arr, p_te_ens_p1.argmax(1))
    print(f"  [Prototype #1 5-Fold Ensemble] Test 4C={m_p1_ens['acc_4class']:.2f}% (F1={m_p1_ens['f1_4class']:.4f}) | Non-Rice={m_p1_ens['acc_non_padi_3class']:.2f}%", flush=True)

    # Save & merge with option_ab_vs_all_baselines.csv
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
            rec[f"val_{k}_mean"] = float(v); rec[f"val_{k}_std"] = 0.0
        for k, v in m_te.items():
            rec[f"test_{k}_mean"] = float(v); rec[f"test_{k}_std"] = 0.0
        rows.append(rec)

    add_fold_row("Prototype3_SoftTree_GeoMoE_FoldMean", p3_tr_l, p3_val_l, p3_te_l)
    add_ens_row("Prototype3_SoftTree_GeoMoE_5FoldEnsemble", m_p3_oof, m_p3_ens)
    add_fold_row("Prototype1_GBDT_Experts_GeoMoE_FoldMean", p1_tr_l, p1_val_l, p1_te_l)
    add_ens_row("Prototype1_GBDT_Experts_GeoMoE_5FoldEnsemble", m_p3_oof, m_p1_ens)

    df_new = pd.DataFrame(rows)
    df_new.to_csv(os.path.join(output_dir, "tree_experts_results.csv"), index=False)

    prev_csv = os.path.join(ROOT_DIR, "experimental", "option_ab", "option_ab_vs_all_baselines.csv")
    df_all = pd.concat([pd.read_csv(prev_csv), df_new], ignore_index=True).sort_values("test_acc_4class_mean", ascending=False).reset_index(drop=True)
    df_all.to_csv(os.path.join(output_dir, "all_models_comparison.csv"), index=False)

    with open(os.path.join(output_dir, "TREE_EXPERTS_REPORT.md"), "w", encoding="utf-8") as f:
        f.write("# Prototypes #1 (4 GBDT Experts) & #3 (Differentiable Soft-Tree Experts) vs. All Models\n\n")
        f.write("| Model | Val 4C (%) | Test 4C (%) | Test Macro F1 | Test 2C Rice (%) | Test Non-Rice 3C (%) |\n")
        f.write("| :--- | :---: | :---: | :---: | :---: | :---: |\n")
        for _, r in df_all.iterrows():
            f.write(
                f"| **{r['model']}** | {r['val_acc_4class_mean']:.2f} ± {r['val_acc_4class_std']:.2f} | "
                f"**{r['test_acc_4class_mean']:.2f}** | {r['test_f1_4class_mean']:.4f} | "
                f"{r['test_acc_2class_padi_others_mean']:.2f} | {r['test_acc_non_padi_3class_mean']:.2f} |\n"
            )
    print(f"\n[DONE] Saved Prototype #1 & #3 results to {output_dir}", flush=True)


if __name__ == "__main__":
    run_tree_expert_prototypes()
