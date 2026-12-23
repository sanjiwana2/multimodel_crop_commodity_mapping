import os
import sys
import math
import random
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Tuple, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, Subset
from sklearn.model_selection import StratifiedGroupKFold, GroupShuffleSplit
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import accuracy_score, f1_score
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier
from sklearn.svm import SVC

from data_utils import clean_dataset, META_COLS
from dataset import CommodityDataset
from models import (
    CNN1D,
    CNN1D_LSTM_ATT,
    get_deep_model,
    RefactoredTriModalModel,
    StreamlinedTriModalModel,
    CommodityLoss
)


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

seed_everything(42)


def compute_all_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)

    # 1. 4-Class Overall
    acc_4c = (y_pred == y_true).mean() * 100.0
    f1_4c = f1_score(y_true, y_pred, average="macro", zero_division=0)

    # 2. 2-Class: Padi (0) vs Others (1)
    y_true_2c = (y_true != 0).astype(int)
    y_pred_2c = (y_pred != 0).astype(int)
    acc_2c = (y_pred_2c == y_true_2c).mean() * 100.0
    f1_2c = f1_score(y_true_2c, y_pred_2c, average="macro", zero_division=0)

    # 3. 3-Class: Padi (0), Jagung (1), Others (2)
    def map_3c(y):
        res = np.zeros_like(y)
        res[y == 1] = 1
        res[y >= 2] = 2
        return res
    y_true_3c = map_3c(y_true)
    y_pred_3c = map_3c(y_pred)
    acc_3c = (y_pred_3c == y_true_3c).mean() * 100.0
    f1_3c = f1_score(y_true_3c, y_pred_3c, average="macro", zero_division=0)

    # 4. Non-Padi Subgroup: Jagung vs Tebu vs Lainnya
    mask_np = (y_true != 0)
    if mask_np.sum() > 0:
        y_true_np = y_true[mask_np]
        y_pred_np = y_pred[mask_np]
        acc_np_3c = (y_pred_np == y_true_np).mean() * 100.0
        f1_np_3c = f1_score(y_true_np, y_pred_np, average="macro", zero_division=0)

        # Jagung vs (Tebu + Lainnya)
        y_true_j_oth = (y_true_np == 1).astype(int)
        y_pred_j_oth = (y_pred_np == 1).astype(int)
        acc_j_oth = (y_pred_j_oth == y_true_j_oth).mean() * 100.0
        f1_j_oth = f1_score(y_true_j_oth, y_pred_j_oth, average="macro", zero_division=0)
    else:
        acc_np_3c, f1_np_3c, acc_j_oth, f1_j_oth = 0.0, 0.0, 0.0, 0.0

    return {
        "acc_4class": acc_4c,
        "f1_4class": f1_4c,
        "acc_2class_padi_others": acc_2c,
        "f1_2class_padi_others": f1_2c,
        "acc_3class_padi_jagung_others": acc_3c,
        "f1_3class_padi_jagung_others": f1_3c,
        "acc_non_padi_3class": acc_np_3c,
        "f1_non_padi_3class": f1_np_3c,
        "acc_non_padi_2class_jagung_others": acc_j_oth,
        "f1_non_padi_2class_jagung_others": f1_j_oth
    }


class EarlyStoppingState:
    def __init__(self, patience: int = 20, min_delta: float = 1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_score = -float("inf")
        self.best_state = None
        self.stop = False

    def step(self, score: float, model: nn.Module) -> bool:
        if score > self.best_score + self.min_delta:
            self.best_score = score
            self.best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            self.counter = 0
            return True
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.stop = True
            return False

    def restore(self, model: nn.Module):
        if self.best_state is not None:
            model.load_state_dict(self.best_state)


def summarize_folds(lst: List[Dict[str, float]], prefix: str) -> Dict[str, float]:
    keys = lst[0].keys()
    res = {}
    for k in keys:
        vals = [x[k] for x in lst]
        res[f"{prefix}_{k}_mean"] = float(np.mean(vals))
        res[f"{prefix}_{k}_std"] = float(np.std(vals))
    return res


def run_single_dataset_pipeline(
    dataset_name: str,
    csv_path: str,
    output_dir: str,
    epochs_deep: int = 60,
    epochs_trimodal: int = 60,
    patience: int = 18
) -> pd.DataFrame:
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*80}")
    print(f"PIPELINE RUN: DATASET [{dataset_name.upper()}]")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU'})")
    print(f"File  : {csv_path}")
    print(f"Output: {output_dir}")
    print(f"{'='*80}\n")

    # 1. Load Data
    if str(csv_path).lower().endswith((".xlsx", ".xls")):
        df_raw = pd.read_excel(csv_path)
    else:
        df_raw = pd.read_csv(csv_path)
    df_clean = clean_dataset(df_raw)
    print(f"[INFO] Loaded {len(df_clean)} samples. Class counts: {df_clean['Komoditas'].value_counts().to_dict()}")

    # 2. Strict Spatial Group Split (80% Train/Val, 20% Holdout Test)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    train_val_idx, test_idx = next(gss.split(df_clean, df_clean["label"], groups=df_clean["id"]))
    df_train_val = df_clean.iloc[train_val_idx].copy().reset_index(drop=True)
    df_test = df_clean.iloc[test_idx].copy().reset_index(drop=True)

    overlap = set(df_train_val["id"]) & set(df_test["id"])
    assert len(overlap) == 0, "Spatial leakage detected in partitioning!"
    print(f"[INFO] Spatial Partition: Train/Val={len(df_train_val)} ({len(set(df_train_val['id']))} tiles), Test={len(df_test)} ({len(set(df_test['id']))} tiles). Leakage: ZERO.\n")

    # Save partition metadata
    split_meta = []
    for idx in train_val_idx:
        split_meta.append({"fid": df_clean.iloc[idx]["fid"], "id": df_clean.iloc[idx]["id"], "split": "train_val"})
    for idx in test_idx:
        split_meta.append({"fid": df_clean.iloc[idx]["fid"], "id": df_clean.iloc[idx]["id"], "split": "test"})
    pd.DataFrame(split_meta).to_csv(os.path.join(output_dir, "spatial_train_test_split.csv"), index=False)

    # 3. 5-Fold Spatial Stratified Group CV
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    cv_folds = list(sgkf.split(df_train_val, df_train_val["label"], groups=df_train_val["id"]))

    # Prepare Tabular Data for Shallow Models & 1D CNNs
    feat_cols = [c for c in df_clean.columns if c not in META_COLS]
    med_tv = df_train_val[feat_cols].median()
    df_tv_imp = df_train_val.copy(); df_tv_imp[feat_cols] = df_tv_imp[feat_cols].fillna(med_tv)
    df_te_imp = df_test.copy(); df_te_imp[feat_cols] = df_te_imp[feat_cols].fillna(med_tv)

    X_tv = df_tv_imp[feat_cols].values.astype(np.float32)
    y_tv = df_tv_imp["label"].values.astype(np.int64)
    X_test = df_te_imp[feat_cols].values.astype(np.float32)
    y_test = df_te_imp["label"].values.astype(np.int64)

    # PyTorch Dataset for Multi-Modal Models
    ds_train_val = CommodityDataset(df_train_val, is_training=True)
    ds_test = CommodityDataset(df_test, is_training=False, stats=ds_train_val.stats)
    test_loader = DataLoader(ds_test, batch_size=64, shuffle=False)

    master_evals = []

    def record_eval(model_name, category, tr_list, val_list, te_list):
        rec = {"model": model_name, "category": category}
        rec.update(summarize_folds(tr_list, "train"))
        rec.update(summarize_folds(val_list, "val"))
        rec.update(summarize_folds(te_list, "test"))
        master_evals.append(rec)
        print(f"[{model_name}] 4-Class Val: {rec['val_acc_4class_mean']:.2f}% ± {rec['val_acc_4class_std']:.2f}% | Test: {rec['test_acc_4class_mean']:.2f}% (F1: {rec['test_f1_4class_mean']:.4f}) | Non-Padi Test: {rec['test_acc_non_padi_3class_mean']:.2f}%")

    # =========================================================================
    # PART 1: SHALLOW MACHINE LEARNING
    # =========================================================================
    print(f"\n--- PART 1: SHALLOW LEARNING SUITE ---")
    shallow_models = {
        "RandomForest": RandomForestClassifier(n_estimators=200, max_depth=20, random_state=42, n_jobs=-1),
        "ExtraTrees": ExtraTreesClassifier(n_estimators=200, max_depth=20, random_state=42, n_jobs=-1),
        "GradientBoosting": GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42),
        "SVC": SVC(kernel="rbf", C=10.0, probability=True, random_state=42)
    }

    for name, clf_prototype in shallow_models.items():
        tr_l, val_l, te_l = [], [], []
        for tr_i, val_i in cv_folds:
            from sklearn.base import clone
            clf = clone(clf_prototype)
            clf.fit(X_tv[tr_i], y_tv[tr_i])
            tr_l.append(compute_all_metrics(y_tv[tr_i], clf.predict(X_tv[tr_i])))
            val_l.append(compute_all_metrics(y_tv[val_i], clf.predict(X_tv[val_i])))
            te_l.append(compute_all_metrics(y_test, clf.predict(X_test)))
        record_eval(name, "Shallow ML", tr_l, val_l, te_l)

    # =========================================================================
    # PART 2: 1D SEQUENCE DEEP LEARNING (HIERARCHICAL)
    # =========================================================================
    print(f"\n--- PART 2: 1D SEQUENCE DEEP BASELINES ---")
    deep_baselines = ["CNN1D", "CNN1D_LSTM_ATT"]
    for arch in deep_baselines:
        tr_l, val_l, te_l = [], [], []
        for fold_idx, (tr_idx, val_idx) in enumerate(cv_folds, 1):
            X_tr, y_tr = X_tv[tr_idx], y_tv[tr_idx]
            X_val, y_val = X_tv[val_idx], y_tv[val_idx]

            # Stage 1: Padi vs Others
            y_tr_s1 = (y_tr != 0).astype(np.int64)
            y_val_s1 = (y_val != 0).astype(np.int64)
            tr_loader_s1 = DataLoader(TensorDataset(torch.tensor(X_tr), torch.tensor(y_tr_s1)), batch_size=64, shuffle=True)
            val_loader_s1 = DataLoader(TensorDataset(torch.tensor(X_val), torch.tensor(y_val_s1)), batch_size=64, shuffle=False)

            cw_s1 = compute_class_weight("balanced", classes=np.array([0, 1]), y=y_tr_s1)
            model_s1 = get_deep_model(arch, input_size=X_tr.shape[1], num_classes=2).to(device)
            crit_s1 = CommodityLoss(loss_type="focal", alpha_4c=torch.tensor(cw_s1, dtype=torch.float32).to(device), gamma=2.0)
            opt_s1 = torch.optim.Adam(model_s1.parameters(), lr=1e-3)
            es_s1 = EarlyStoppingState(patience=patience)

            for epoch in range(1, epochs_deep + 1):
                model_s1.train()
                for xb, yb in tr_loader_s1:
                    xb, yb = xb.to(device), yb.to(device)
                    opt_s1.zero_grad()
                    loss = crit_s1(model_s1(xb), None, yb)
                    loss.backward(); opt_s1.step()
                model_s1.eval()
                all_p, all_t = [], []
                with torch.no_grad():
                    for xb, yb in val_loader_s1:
                        all_p.extend(model_s1(xb.to(device)).argmax(1).cpu().numpy())
                        all_t.extend(yb.numpy())
                f1_v = f1_score(all_t, all_p, average="macro", zero_division=0)
                es_s1.step(f1_v, model_s1)
                if es_s1.stop: break
            es_s1.restore(model_s1)

            # Stage 2: Upland Crops
            m_tr2 = (y_tr != 0)
            m_val2 = (y_val != 0)
            X_tr2, y_tr2 = X_tr[m_tr2], y_tr[m_tr2] - 1
            X_val2, y_val2 = X_val[m_val2], y_val[m_val2] - 1
            tr_loader_s2 = DataLoader(TensorDataset(torch.tensor(X_tr2), torch.tensor(y_tr2)), batch_size=64, shuffle=True)
            val_loader_s2 = DataLoader(TensorDataset(torch.tensor(X_val2), torch.tensor(y_val2)), batch_size=64, shuffle=False)

            cw_s2 = compute_class_weight("balanced", classes=np.array([0, 1, 2]), y=y_tr2)
            model_s2 = get_deep_model(arch, input_size=X_tr.shape[1], num_classes=3).to(device)
            crit_s2 = CommodityLoss(loss_type="focal", alpha_4c=torch.tensor(cw_s2, dtype=torch.float32).to(device), gamma=1.5)
            opt_s2 = torch.optim.Adam(model_s2.parameters(), lr=1e-3)
            es_s2 = EarlyStoppingState(patience=patience)

            for epoch in range(1, epochs_deep + 1):
                model_s2.train()
                for xb, yb in tr_loader_s2:
                    xb, yb = xb.to(device), yb.to(device)
                    opt_s2.zero_grad()
                    loss = crit_s2(model_s2(xb), None, yb)
                    loss.backward(); opt_s2.step()
                model_s2.eval()
                all_p, all_t = [], []
                with torch.no_grad():
                    for xb, yb in val_loader_s2:
                        all_p.extend(model_s2(xb.to(device)).argmax(1).cpu().numpy())
                        all_t.extend(yb.numpy())
                f1_v = f1_score(all_t, all_p, average="macro", zero_division=0)
                es_s2.step(f1_v, model_s2)
                if es_s2.stop: break
            es_s2.restore(model_s2)

            def chained_predict(X_arr):
                model_s1.eval(); model_s2.eval()
                with torch.no_grad():
                    xt = torch.tensor(X_arr, dtype=torch.float32).to(device)
                    p_s1 = model_s1(xt).argmax(1).cpu().numpy()
                    p_final = np.zeros(len(X_arr), dtype=np.int64)
                    oth_idx = np.where(p_s1 == 1)[0]
                    if len(oth_idx) > 0:
                        p_s2 = model_s2(xt[oth_idx]).argmax(1).cpu().numpy()
                        p_final[oth_idx] = p_s2 + 1
                return p_final

            tr_l.append(compute_all_metrics(y_tr, chained_predict(X_tr)))
            val_l.append(compute_all_metrics(y_val, chained_predict(X_val)))
            te_l.append(compute_all_metrics(y_test, chained_predict(X_test)))

        record_eval(f"{arch}_Hierarchical", "Deep 1D Sequence", tr_l, val_l, te_l)

    # =========================================================================
    # PART 3: TRI-MODAL ARCHITECTURES & ABLATION STUDY
    # =========================================================================
    print(f"\n--- PART 3: TRI-MODAL ARCHITECTURES & ABLATION STUDY ---")
    trimodal_experiments = [
        {
            "name": "TriModal_SharedTokens_Coords_CE",
            "category": "Tri-Modal (Primary)",
            "type": "refactored",
            "branch_mode": "both",
            "temporal_input_mode": "shared_tokens",
            "use_coords": True,
            "aux_padi_head": False,
            "loss_type": "ce",
            "aux_weight": 0.0
        },
        {
            "name": "TriModal_Streamlined_160d",
            "category": "Tri-Modal (Streamlined 160d)",
            "type": "streamlined",
            "d_rad": 64,
            "d_pheno": 64,
            "d_env": 32,
            "use_coords": True,
            "loss_type": "ce",
            "aux_weight": 0.0
        },
        {
            "name": "TriModal_NoCoords_CE",
            "category": "Tri-Modal Ablation (Issue C)",
            "type": "refactored",
            "branch_mode": "both",
            "temporal_input_mode": "shared_tokens",
            "use_coords": False,
            "aux_padi_head": False,
            "loss_type": "ce",
            "aux_weight": 0.0
        },
        {
            "name": "TriModal_RadiometricOnly",
            "category": "Tri-Modal Ablation (Issue A)",
            "type": "refactored",
            "branch_mode": "radiometric_only",
            "temporal_input_mode": "shared_tokens",
            "use_coords": False,
            "aux_padi_head": False,
            "loss_type": "ce",
            "aux_weight": 0.0
        },
        {
            "name": "TriModal_TemporalOnly",
            "category": "Tri-Modal Ablation (Issue A)",
            "type": "refactored",
            "branch_mode": "temporal_only",
            "temporal_input_mode": "raw",
            "use_coords": False,
            "aux_padi_head": False,
            "loss_type": "ce",
            "aux_weight": 0.0
        },
        {
            "name": "TriModal_Focal_AuxLoss",
            "category": "Tri-Modal Ablation (Issue B)",
            "type": "refactored",
            "branch_mode": "both",
            "temporal_input_mode": "shared_tokens",
            "use_coords": False,
            "aux_padi_head": True,
            "loss_type": "focal",
            "aux_weight": 0.25
        }
    ]

    for exp in trimodal_experiments:
        tr_l, val_l, te_l = [], [], []

        for fold_idx, (tr_idx, val_idx) in enumerate(cv_folds, 1):
            train_sub = Subset(ds_train_val, tr_idx)
            val_sub = Subset(ds_train_val, val_idx)

            tr_loader = DataLoader(train_sub, batch_size=32, shuffle=True)
            val_loader = DataLoader(val_sub, batch_size=64, shuffle=False)
            tr_eval_loader = DataLoader(train_sub, batch_size=64, shuffle=False)

            y_tr_fold = ds_train_val.labels[tr_idx]
            cw_4c = compute_class_weight("balanced", classes=np.arange(4), y=y_tr_fold)
            cw_aux = compute_class_weight("balanced", classes=np.array([0, 1]), y=(y_tr_fold != 0).astype(int))

            alpha_4c = torch.tensor(cw_4c, dtype=torch.float32).to(device) if exp["loss_type"] in ["focal", "weighted_ce"] else None
            alpha_aux = torch.tensor(cw_aux, dtype=torch.float32).to(device) if exp["aux_weight"] > 0 else None

            criterion = CommodityLoss(
                loss_type=exp["loss_type"],
                alpha_4c=alpha_4c,
                alpha_aux=alpha_aux,
                gamma=1.5,
                aux_weight=exp["aux_weight"]
            )

            if exp["type"] == "streamlined":
                model = StreamlinedTriModalModel(
                    d_rad=exp.get("d_rad", 64),
                    d_pheno=exp.get("d_pheno", 64),
                    d_env=exp.get("d_env", 32),
                    num_classes=4,
                    use_coords=exp["use_coords"]
                ).to(device)
            else:
                model = RefactoredTriModalModel(
                    d_model=64,
                    d_env=64,
                    d_fused=128,
                    use_coords=exp["use_coords"],
                    branch_mode=exp["branch_mode"],
                    temporal_input_mode=exp["temporal_input_mode"],
                    num_classes=4,
                    aux_padi_head=exp["aux_padi_head"]
                ).to(device)

            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs_trimodal)
            es = EarlyStoppingState(patience=patience)

            for epoch in range(1, epochs_trimodal + 1):
                model.train()
                for b in tr_loader:
                    x_opt = b["x_optical"].to(device)
                    x_sar = b["x_sar"].to(device)
                    x_temp = b["x_temp"].to(device)
                    coords = b["coords"].to(device)
                    topo = b["topo"].to(device)
                    chirps = b["chirps"].to(device)
                    opt_qual = b["optical_quality"].to(device)
                    lbl = b["label"].to(device)

                    optimizer.zero_grad()
                    out = model(x_opt, x_sar, x_temp, coords, topo, chirps, opt_qual)
                    loss = criterion(out["logits"], out.get("aux_padi_logits"), lbl)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                    optimizer.step()

                scheduler.step()

                model.eval()
                all_p, all_t = [], []
                with torch.no_grad():
                    for b in val_loader:
                        x_opt = b["x_optical"].to(device)
                        x_sar = b["x_sar"].to(device)
                        x_temp = b["x_temp"].to(device)
                        coords = b["coords"].to(device)
                        topo = b["topo"].to(device)
                        chirps = b["chirps"].to(device)
                        opt_qual = b["optical_quality"].to(device)
                        out = model(x_opt, x_sar, x_temp, coords, topo, chirps, opt_qual)
                        all_p.extend(out["preds"].cpu().numpy())
                        all_t.extend(b["label"].numpy())

                val_f1 = f1_score(all_t, all_p, average="macro", zero_division=0)
                es.step(val_f1, model)
                if es.stop: break

            es.restore(model)
            torch.save(model.state_dict(), os.path.join(output_dir, f"{exp['name']}_fold{fold_idx}.pth"))

            def eval_loader(loader):
                model.eval()
                p_list, t_list = [], []
                with torch.no_grad():
                    for b in loader:
                        x_opt = b["x_optical"].to(device)
                        x_sar = b["x_sar"].to(device)
                        x_temp = b["x_temp"].to(device)
                        coords = b["coords"].to(device)
                        topo = b["topo"].to(device)
                        chirps = b["chirps"].to(device)
                        opt_qual = b["optical_quality"].to(device)
                        out = model(x_opt, x_sar, x_temp, coords, topo, chirps, opt_qual)
                        p_list.extend(out["preds"].cpu().numpy())
                        t_list.extend(b["label"].numpy())
                return np.array(t_list), np.array(p_list)

            y_tr_t, y_tr_p = eval_loader(tr_eval_loader)
            y_val_t, y_val_p = eval_loader(val_loader)
            y_te_t, y_te_p = eval_loader(test_loader)

            tr_l.append(compute_all_metrics(y_tr_t, y_tr_p))
            val_l.append(compute_all_metrics(y_val_t, y_val_p))
            te_l.append(compute_all_metrics(y_te_t, y_te_p))

        record_eval(exp["name"], exp["category"], tr_l, val_l, te_l)

    # Save summary dataframe
    df_evals = pd.DataFrame(master_evals)
    csv_path_out = os.path.join(output_dir, "master_benchmark_summary.csv")
    df_evals.to_csv(csv_path_out, index=False)

    # Write Markdown Report
    report_path = os.path.join(output_dir, "MASTER_REPORT.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"# Comprehensive Research Benchmark Report: {dataset_name.upper()}\n\n")
        f.write(f"**Dataset Source**: `{csv_path}` ({len(df_clean)} samples)\n")
        f.write(f"**Hardware**: NVIDIA GeForce RTX 5080 Laptop GPU (`cuda:0`)\n")
        f.write(f"**Evaluation Strategy**: 80% Spatial Group Train/Val (5 Folds), 20% Independent Spatial Holdout Test (0% leakage)\n\n")

        # Table 1: 4-Class Overall Performance
        f.write("## 1. 4-Class Classification Accuracy & Macro F1 (All Classes)\n\n")
        f.write("| Model Architecture | Category | Train Acc (%) | Val Acc (CV Mean ± Std) | Holdout Test Acc (%) | Test Macro F1 |\n")
        f.write("| :--- | :--- | :---: | :---: | :---: | :---: |\n")
        for _, r in df_evals.iterrows():
            f.write(f"| **{r['model']}** | {r['category']} | {r['train_acc_4class_mean']:.2f}% | {r['val_acc_4class_mean']:.2f}% ± {r['val_acc_4class_std']:.2f}% | **{r['test_acc_4class_mean']:.2f}%** | {r['test_f1_4class_mean']:.4f} |\n")

        # Table 2: 2-Class Performance (Padi vs Others)
        f.write("\n## 2. 2-Class Classification Accuracy (Padi vs. Others)\n\n")
        f.write("| Model Architecture | Category | Train Acc (%) | Val Acc (CV Mean ± Std) | Holdout Test Acc (%) | Test Macro F1 |\n")
        f.write("| :--- | :--- | :---: | :---: | :---: | :---: |\n")
        for _, r in df_evals.iterrows():
            f.write(f"| **{r['model']}** | {r['category']} | {r['train_acc_2class_padi_others_mean']:.2f}% | {r['val_acc_2class_padi_others_mean']:.2f}% ± {r['val_acc_2class_padi_others_std']:.2f}% | **{r['test_acc_2class_padi_others_mean']:.2f}%** | {r['test_f1_2class_padi_others_mean']:.4f} |\n")

        # Table 3: 3-Class Performance (Padi vs Jagung vs Others)
        f.write("\n## 3. 3-Class Classification Accuracy (Padi vs. Jagung vs. Others)\n\n")
        f.write("| Model Architecture | Category | Train Acc (%) | Val Acc (CV Mean ± Std) | Holdout Test Acc (%) | Test Macro F1 |\n")
        f.write("| :--- | :--- | :---: | :---: | :---: | :---: |\n")
        for _, r in df_evals.iterrows():
            f.write(f"| **{r['model']}** | {r['category']} | {r['train_acc_3class_padi_jagung_others_mean']:.2f}% | {r['val_acc_3class_padi_jagung_others_mean']:.2f}% ± {r['val_acc_3class_padi_jagung_others_std']:.2f}% | **{r['test_acc_3class_padi_jagung_others_mean']:.2f}%** | {r['test_f1_3class_padi_jagung_others_mean']:.4f} |\n")

        # Table 4: Non-Padi Sub-Task
        f.write("\n## 4. Sub-Group Classification Accuracy: Non-Padi Crops (Jagung vs. Tebu vs. Lainnya)\n\n")
        f.write("| Model Architecture | Category | Train Acc (3-Class) | Val Acc (3-Class) | Holdout Test Acc (3-Class) | Test (Jagung vs Others) |\n")
        f.write("| :--- | :--- | :---: | :---: | :---: | :---: |\n")
        for _, r in df_evals.iterrows():
            f.write(f"| **{r['model']}** | {r['category']} | {r['train_acc_non_padi_3class_mean']:.2f}% | {r['val_acc_non_padi_3class_mean']:.2f}% ± {r['val_acc_non_padi_3class_std']:.2f}% | **{r['test_acc_non_padi_3class_mean']:.2f}%** | {r['test_acc_non_padi_2class_jagung_others_mean']:.2f}% |\n")

    print(f"\n[INFO] Dataset {dataset_name} finished! Saved to {output_dir}")
    return df_evals


def main():
    print(f"\n{'='*80}")
    print("MASTER BENCHMARK PIPELINE EXECUTION ACROSS ALL DATASETS & CLASS SCHEMES")
    print(f"{'='*80}")

    # 1. Clean Data Execution
    clean_csv = r"Data/Sample komoditas lengkap tanpa interpolasi.csv"
    clean_out = r"research_results/clean_data"
    df_clean_results = run_single_dataset_pipeline("clean_data", clean_csv, clean_out)

    # 2. Interpolated Data Execution
    interp_csv = r"Data/sample point komoditas_interpolated.xlsx"
    interp_out = r"research_results/interpolated"
    df_interp_results = run_single_dataset_pipeline("interpolated", interp_csv, interp_out)

    print(f"\n{'='*80}")
    print("ALL EXPERIMENTS COMPLETED ACROSS BOTH DATASETS AND ALL SCHEMES!")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    main()
