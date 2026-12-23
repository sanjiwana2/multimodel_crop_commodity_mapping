import os
import sys
import time
import random
import argparse
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import StratifiedGroupKFold, GroupShuffleSplit
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import f1_score

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from data_utils import clean_dataset
from dataset import CommodityDataset
from models import GeoMoETriModalModel, CommodityLoss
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


def run_geo_moe_benchmark(
    dataset_mode: str = "clean",
    epochs: int = 50,
    patience: int = 15,
    num_experts: int = 4,
    top_k: int = 2,
    balance_weight: float = 0.05,
):
    seed_everything(42)
    sub_name = "clean_data" if dataset_mode == "clean" else "interpolated_combined"
    output_dir = os.path.join(ROOT_DIR, "experimental", sub_name)
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[GeoMoE Benchmark: {sub_name}] Device: {device} | Output: {output_dir}", flush=True)

    df_clean = clean_dataset(pd.read_csv(os.path.join(ROOT_DIR, "Data", "Sample komoditas lengkap tanpa interpolasi.csv")))
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    tv_idx, te_idx = next(gss.split(df_clean, df_clean["label"], groups=df_clean["id"]))
    df_tv_clean = df_clean.iloc[tv_idx].copy().reset_index(drop=True)
    df_test_fixed = df_clean.iloc[te_idx].copy().reset_index(drop=True)
    test_tiles = set(df_test_fixed["id"])

    if dataset_mode == "clean":
        df_train_val = df_tv_clean
    else:
        df_raw = clean_dataset(pd.read_csv(os.path.join(ROOT_DIR, "Data", "sample point komoditas_raw.csv")))
        df_raw_tv_pool = df_raw[~df_raw["id"].isin(test_tiles)].copy().reset_index(drop=True)
        df_train_val = temporal_interpolate_dataframe(df_raw_tv_pool)

    assert len(set(df_train_val["id"]) & test_tiles) == 0, "Spatial leakage!"
    print(f"[Data] Train/Val ({sub_name}): {len(df_train_val)} | Fixed Test: {len(df_test_fixed)}", flush=True)

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    cv_folds = list(sgkf.split(df_train_val, df_train_val["label"], groups=df_train_val["id"]))

    ds_train_val = CommodityDataset(df_train_val, is_training=True)
    ds_test = CommodityDataset(df_test_fixed, is_training=False, stats=ds_train_val.stats)
    test_loader = DataLoader(ds_test, batch_size=64, shuffle=False)

    configs = [
        {"name": "GeoMoE_TriModal_CE", "loss_type": "ce", "aux_padi_head": False, "aux_weight": 0.0},
        {"name": "GeoMoE_TriModal_Focal_Aux", "loss_type": "focal", "aux_padi_head": True, "aux_weight": 0.25},
    ]

    geo_results = []
    expert_routing_logs = []

    for cfg in configs:
        print(f"\n=== Running {cfg['name']} on {sub_name} (K={num_experts}, top_k={top_k}) ===", flush=True)
        tr_list, val_list, te_list = [], [], []
        t0 = time.time()

        for fold_idx, (tr_idx, val_idx) in enumerate(cv_folds, 1):
            tr_loader = DataLoader(Subset(ds_train_val, tr_idx), batch_size=32, shuffle=True)
            val_loader = DataLoader(Subset(ds_train_val, val_idx), batch_size=64, shuffle=False)
            tr_eval_loader = DataLoader(Subset(ds_train_val, tr_idx), batch_size=64, shuffle=False)

            y_tr = ds_train_val.labels[tr_idx]
            cw_4c = compute_class_weight("balanced", classes=np.arange(4), y=y_tr)
            cw_aux = compute_class_weight("balanced", classes=np.array([0, 1]), y=(y_tr != 0).astype(int))
            alpha_4c = torch.tensor(cw_4c, dtype=torch.float32, device=device) if cfg["loss_type"] == "focal" else None
            alpha_aux = torch.tensor(cw_aux, dtype=torch.float32, device=device) if cfg["aux_weight"] > 0 else None

            criterion = CommodityLoss(
                loss_type=cfg["loss_type"],
                alpha_4c=alpha_4c,
                alpha_aux=alpha_aux,
                gamma=1.5,
                aux_weight=cfg["aux_weight"],
            )

            model = GeoMoETriModalModel(
                d_model=64,
                d_env=64,
                d_fused=128,
                num_experts=num_experts,
                top_k=top_k,
                num_classes=4,
                use_coords=True,
                aux_padi_head=cfg["aux_padi_head"],
            ).to(device)

            opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
            es = EarlyStoppingState(patience=patience)

            for epoch in range(1, epochs + 1):
                model.train()
                for b in tr_loader:
                    opt.zero_grad()
                    out = model(
                        b["x_optical"].to(device),
                        b["x_sar"].to(device),
                        b["x_temp"].to(device),
                        b["coords"].to(device),
                        b["topo"].to(device),
                        b["chirps"].to(device),
                        b["optical_quality"].to(device),
                    )
                    loss = criterion(out["logits"], out["aux_padi_logits"], b["label"].to(device))
                    loss = loss + balance_weight * out["balance_loss"]
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                    opt.step()
                sched.step()

                model.eval()
                vp, vt = [], []
                with torch.no_grad():
                    for b in val_loader:
                        out = model(
                            b["x_optical"].to(device),
                            b["x_sar"].to(device),
                            b["x_temp"].to(device),
                            b["coords"].to(device),
                            b["topo"].to(device),
                            b["chirps"].to(device),
                            b["optical_quality"].to(device),
                        )
                        vp.extend(out["preds"].cpu().numpy())
                        vt.extend(b["label"].numpy())
                val_f1 = f1_score(vt, vp, average="macro", zero_division=0)
                es.step(val_f1, model)
                if es.stop:
                    break

            es.restore(model)
            if fold_idx == 1:
                torch.save(model.state_dict(), os.path.join(output_dir, f"{cfg['name']}_fold1.pth"))

            def eval_loader(loader, collect_routing=False):
                model.eval()
                p_list, t_list, w_list = [], [], []
                with torch.no_grad():
                    for b in loader:
                        out = model(
                            b["x_optical"].to(device),
                            b["x_sar"].to(device),
                            b["x_temp"].to(device),
                            b["coords"].to(device),
                            b["topo"].to(device),
                            b["chirps"].to(device),
                            b["optical_quality"].to(device),
                        )
                        p_list.extend(out["preds"].cpu().numpy())
                        t_list.extend(b["label"].numpy())
                        if collect_routing:
                            w_list.append(out["expert_weights"].cpu().numpy())
                w_arr = np.vstack(w_list) if collect_routing and w_list else None
                return np.array(t_list), np.array(p_list), w_arr

            y_tr_t, y_tr_p, _ = eval_loader(tr_eval_loader)
            y_va_t, y_va_p, _ = eval_loader(val_loader)
            y_te_t, y_te_p, w_te = eval_loader(test_loader, collect_routing=True)

            tr_list.append(compute_all_metrics(y_tr_t, y_tr_p))
            val_list.append(compute_all_metrics(y_va_t, y_va_p))
            te_list.append(compute_all_metrics(y_te_t, y_te_p))

            if fold_idx == 1 and w_te is not None:
                mean_usage = w_te.mean(axis=0)
                expert_routing_logs.append({
                    "model": cfg["name"],
                    **{f"expert_{e+1}_mean_weight": float(mean_usage[e]) for e in range(num_experts)},
                })

            print(f"  Fold {fold_idx}: Val 4C={val_list[-1]['acc_4class']:.2f}% | Test 4C={te_list[-1]['acc_4class']:.2f}% | Non-Rice={te_list[-1]['acc_non_padi_3class']:.2f}%", flush=True)

        rec = {"model": cfg["name"], "family": "Geo-MoE Tri-Modal", "elapsed_s": round(time.time() - t0, 1)}
        rec.update(summarize_folds(tr_list, "train"))
        rec.update(summarize_folds(val_list, "val"))
        rec.update(summarize_folds(te_list, "test"))
        geo_results.append(rec)

    df_geo = pd.DataFrame(geo_results)
    df_geo.to_csv(os.path.join(output_dir, "geo_moe_results.csv"), index=False)
    if expert_routing_logs:
        pd.DataFrame(expert_routing_logs).to_csv(os.path.join(output_dir, "geo_moe_expert_usage.csv"), index=False)

    base_csv = os.path.join(ROOT_DIR, "experiments", "new_results", sub_name, "master_benchmark_summary.csv")
    df_base = pd.read_csv(base_csv)
    df_cmp = pd.concat([df_base, df_geo], ignore_index=True)
    df_cmp = df_cmp.sort_values("test_acc_4class_mean", ascending=False).reset_index(drop=True)
    df_cmp.to_csv(os.path.join(output_dir, "comparison_vs_baselines.csv"), index=False)

    md_path = os.path.join(output_dir, "GEO_MOE_BENCHMARK_REPORT.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(f"# Geo-MoE Tri-Modal Benchmark ({sub_name}) vs. Existing 161-Variable Models\n\n")
        f.write(f"- **Dataset**: `{sub_name}` (`n = {len(df_train_val)}` train/val, `n = {len(df_test_fixed)}` spatial holdout test, 161 variables)\n")
        f.write(f"- **Router**: `GeoCloudRouter` (`h_env` + `[q_mean, q_min, q_std]`, `K={num_experts}` experts, `top_k={top_k}`)\n\n")
        f.write("| Model | Val 4C (%) | Test 4C (%) | Test Macro F1 | Test 2C Rice (%) | Test Non-Rice 3C (%) |\n")
        f.write("| :--- | :---: | :---: | :---: | :---: | :---: |\n")
        for _, r in df_cmp.iterrows():
            f.write(
                f"| **{r['model']}** | {r['val_acc_4class_mean']:.2f} ± {r['val_acc_4class_std']:.2f} | "
                f"**{r['test_acc_4class_mean']:.2f}** | {r['test_f1_4class_mean']:.4f} | "
                f"{r['test_acc_2class_padi_others_mean']:.2f} | {r['test_acc_non_padi_3class_mean']:.2f} |\n"
            )
    print(f"\n[DONE] Saved {sub_name} Geo-MoE benchmark to {output_dir}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["clean", "interpolated"], default="clean")
    args = parser.parse_args()
    run_geo_moe_benchmark(dataset_mode=args.dataset)
