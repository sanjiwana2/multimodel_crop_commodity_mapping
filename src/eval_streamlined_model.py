import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import StratifiedGroupKFold, GroupShuffleSplit
from sklearn.metrics import accuracy_score, f1_score

from data_utils import clean_dataset
from dataset import CommodityDataset
from models import StreamlinedTriModalModel


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

seed_everything(42)


def compute_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)

    acc_4c = (y_pred == y_true).mean() * 100.0
    f1_4c = f1_score(y_true, y_pred, average="macro", zero_division=0)

    # 2-class (Padi vs Others)
    y_true_2c = (y_true != 0).astype(int)
    y_pred_2c = (y_pred != 0).astype(int)
    acc_2c = (y_pred_2c == y_true_2c).mean() * 100.0
    f1_2c = f1_score(y_true_2c, y_pred_2c, average="macro", zero_division=0)

    # Non-Padi subgroup (Jagung vs Tebu vs Lainnya)
    mask_np = (y_true != 0)
    if mask_np.sum() > 0:
        y_true_np = y_true[mask_np]
        y_pred_np = y_pred[mask_np]
        acc_np_3c = (y_pred_np == y_true_np).mean() * 100.0
        f1_np_3c = f1_score(y_true_np, y_pred_np, average="macro", zero_division=0)
    else:
        acc_np_3c, f1_np_3c = 0.0, 0.0

    return {
        "acc_4class": acc_4c,
        "f1_4class": f1_4c,
        "acc_2class": acc_2c,
        "f1_2class": f1_2c,
        "acc_non_padi": acc_np_3c,
        "f1_non_padi": f1_np_3c
    }


def main():
    csv_path = r"Data/Sample komoditas lengkap tanpa interpolasi.csv"
    epochs = 80
    patience = 20
    batch_size = 32
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nEvaluating StreamlinedTriModalModel (160d Concatenation -> 64 -> 4) on {device}...")

    df_raw = pd.read_csv(csv_path)
    df_clean = clean_dataset(df_raw)

    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    train_val_idx, test_idx = next(gss.split(df_clean, df_clean["label"], groups=df_clean["id"]))
    df_train_val = df_clean.iloc[train_val_idx].copy().reset_index(drop=True)
    df_test = df_clean.iloc[test_idx].copy().reset_index(drop=True)

    ds_train_val = CommodityDataset(df_train_val, is_training=True)
    ds_test = CommodityDataset(df_test, is_training=False, stats=ds_train_val.stats)
    test_loader = DataLoader(ds_test, batch_size=64, shuffle=False)

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    cv_folds = list(sgkf.split(df_train_val, df_train_val["label"], groups=df_train_val["id"]))

    f_tr_list, f_val_list, f_test_list = [], [], []

    for fold_idx, (tr_idx, val_idx) in enumerate(cv_folds, 1):
        train_sub = Subset(ds_train_val, tr_idx)
        val_sub = Subset(ds_train_val, val_idx)

        tr_loader = DataLoader(train_sub, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_sub, batch_size=64, shuffle=False)
        tr_eval_loader = DataLoader(train_sub, batch_size=64, shuffle=False)

        model = StreamlinedTriModalModel(
            d_rad=64,
            d_pheno=64,
            d_env=32,
            num_classes=4,
            use_coords=True
        ).to(device)

        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

        best_f1 = -1.0
        best_state = None
        stop_counter = 0

        for epoch in range(1, epochs + 1):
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
                loss = criterion(out["logits"], lbl)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                optimizer.step()

            scheduler.step()

            # Val eval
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
            if val_f1 > best_f1:
                best_f1 = val_f1
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                stop_counter = 0
            else:
                stop_counter += 1
                if stop_counter >= patience:
                    break

        if best_state is not None:
            model.load_state_dict(best_state)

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

        f_tr_list.append(compute_metrics(y_tr_t, y_tr_p))
        f_val_list.append(compute_metrics(y_val_t, y_val_p))
        f_test_list.append(compute_metrics(y_te_t, y_te_p))

        val_acc = (y_val_p == y_val_t).mean() * 100
        test_acc = (y_te_p == y_te_t).mean() * 100
        test_f1 = f1_score(y_te_t, y_te_p, average="macro", zero_division=0)
        print(f"Fold {fold_idx}: Val Acc={val_acc:.2f}%, Test Acc={test_acc:.2f}%, Test F1={test_f1:.4f}")

    mean_val = np.mean([x["acc_4class"] for x in f_val_list])
    std_val = np.std([x["acc_4class"] for x in f_val_list])
    mean_test = np.mean([x["acc_4class"] for x in f_test_list])
    mean_f1 = np.mean([x["f1_4class"] for x in f_test_list])
    mean_np_test = np.mean([x["acc_non_padi"] for x in f_test_list])

    print("\n" + "="*50)
    print("STREAMLINED MODEL BENCHMARK RESULTS:")
    print("="*50)
    print(f"4-Class Val Acc   : {mean_val:.2f}% ± {std_val:.2f}%")
    print(f"4-Class Test Acc  : {mean_test:.2f}%")
    print(f"Test Macro F1     : {mean_f1:.4f}")
    print(f"Non-Padi Test Acc : {mean_np_test:.2f}%")

if __name__ == "__main__":
    main()
