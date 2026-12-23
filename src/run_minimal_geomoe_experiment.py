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
from sklearn.metrics import f1_score

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from data_utils import clean_dataset
from dataset import CommodityDataset
from models import MinimalGeoMoEModel
from src.run_controlled_benchmark_161 import (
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


def run_minimal_geomoe(
    output_dir: str = os.path.join(ROOT_DIR, "experimental", "minimal_geomoe"),
    epochs: int = 60,
    patience: int = 18,
    balance_weight: float = 0.01,
):
    seed_everything(42)
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tmp = MinimalGeoMoEModel()
    n_params = sum(p.numel() for p in tmp.parameters())
    print(f"[MinimalGeoMoE Benchmark] Device: {device} | Params: {n_params:,} | Output: {output_dir}", flush=True)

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
    y_tv_arr = df_tv["label"].values.astype(np.int64)
    y_test_arr = df_test_fixed["label"].values.astype(np.int64)

    oof_probs = np.zeros((n_tv, 4), dtype=np.float32)
    te_probs_folds = []
    tr_l, val_l, te_l = [], [], []
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    t0 = time.time()
    for fold_idx, (tr_idx, val_idx) in enumerate(cv_folds, 1):
        tr_loader = DataLoader(Subset(ds_tv, tr_idx), batch_size=32, shuffle=True)
        val_loader = DataLoader(Subset(ds_tv, val_idx), batch_size=64, shuffle=False)
        tr_eval_loader = DataLoader(Subset(ds_tv, tr_idx), batch_size=64, shuffle=False)

        model = MinimalGeoMoEModel(num_experts=4, top_k=2, num_classes=4, use_coords=True).to(device)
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
            torch.save(model.state_dict(), os.path.join(output_dir, "MinimalGeoMoE_fold1.pth"))

        def eval_l(loader):
            model.eval()
            ps, ys = [], []
            with torch.no_grad():
                for b in loader:
                    out = model(
                        b["x_optical"].to(device), b["x_sar"].to(device), b["x_temp"].to(device),
                        b["coords"].to(device), b["topo"].to(device), b["chirps"].to(device),
                        b["optical_quality"].to(device),
                    )
                    ps.append(out["probabilities"].cpu().numpy())
                    ys.append(b["label"].numpy())
            return np.vstack(ps), np.concatenate(ys)

        p_tr, y_tr = eval_l(tr_eval_loader)
        p_va, y_va = eval_l(val_loader)
        p_te, y_te = eval_l(test_loader)

        oof_probs[val_idx] = p_va
        te_probs_folds.append(p_te)

        tr_l.append(compute_all_metrics(y_tr, p_tr.argmax(1)))
        val_l.append(compute_all_metrics(y_va, p_va.argmax(1)))
        te_l.append(compute_all_metrics(y_te, p_te.argmax(1)))
        print(f"  Fold {fold_idx}: Val 4C={val_l[-1]['acc_4class']:.2f}% | Test 4C={te_l[-1]['acc_4class']:.2f}% | Non-Rice={te_l[-1]['acc_non_padi_3class']:.2f}%", flush=True)

    p_te_ens = np.mean(te_probs_folds, axis=0)
    m_oof = compute_all_metrics(y_tv_arr, oof_probs.argmax(1))
    m_ens = compute_all_metrics(y_test_arr, p_te_ens.argmax(1))
    print(f"  [MinimalGeoMoE 5-Fold Ensemble] Test 4C={m_ens['acc_4class']:.2f}% (F1={m_ens['f1_4class']:.4f}) | Non-Rice={m_ens['acc_non_padi_3class']:.2f}% | Time={(time.time()-t0)/60:.1f}m", flush=True)

    rows = []
    rec_m = {"model": f"MinimalGeoMoE_FoldMean ({n_params:,} params)"}
    rec_m.update(summarize_folds(tr_l, "train"))
    rec_m.update(summarize_folds(val_l, "val"))
    rec_m.update(summarize_folds(te_l, "test"))
    rows.append(rec_m)

    rec_e = {"model": f"MinimalGeoMoE_5FoldEnsemble ({n_params:,} params)"}
    for k, v in m_oof.items():
        rec_e[f"val_{k}_mean"] = float(v); rec_e[f"val_{k}_std"] = 0.0
    for k, v in m_ens.items():
        rec_e[f"test_{k}_mean"] = float(v); rec_e[f"test_{k}_std"] = 0.0
    rows.append(rec_e)

    df_new = pd.DataFrame(rows)
    df_new.to_csv(os.path.join(output_dir, "minimal_geomoe_results.csv"), index=False)

    prev_csv = os.path.join(ROOT_DIR, "experimental", "tree_experts", "all_models_comparison.csv")
    df_all = pd.concat([pd.read_csv(prev_csv), df_new], ignore_index=True).sort_values("test_acc_4class_mean", ascending=False).reset_index(drop=True)
    df_all.to_csv(os.path.join(output_dir, "all_models_comparison.csv"), index=False)

    with open(os.path.join(output_dir, "MINIMAL_GEOMOE_REPORT.md"), "w", encoding="utf-8") as f:
        f.write(f"# Minimal Geo-MoE (Zero FiLM, Single FastKAN->Mamba Trunk, {n_params:,} Params) Benchmark\n\n")
        f.write("| Model | Val 4C (%) | Test 4C (%) | Test Macro F1 | Test 2C Rice (%) | Test Non-Rice 3C (%) |\n")
        f.write("| :--- | :---: | :---: | :---: | :---: | :---: |\n")
        for _, r in df_all.iterrows():
            f.write(
                f"| **{r['model']}** | {r['val_acc_4class_mean']:.2f} ± {r['val_acc_4class_std']:.2f} | "
                f"**{r['test_acc_4class_mean']:.2f}** | {r['test_f1_4class_mean']:.4f} | "
                f"{r['test_acc_2class_padi_others_mean']:.2f} | {r['test_acc_non_padi_3class_mean']:.2f} |\n"
            )
    print(f"[DONE] Saved MinimalGeoMoE results to {output_dir}", flush=True)


if __name__ == "__main__":
    run_minimal_geomoe()
