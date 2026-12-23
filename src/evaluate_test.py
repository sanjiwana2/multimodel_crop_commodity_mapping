#!/usr/bin/env python
# --------------------------------------------------------------
# evaluate_test.py – Evaluate saved models on a held‑out test set
# --------------------------------------------------------------
import os
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, f1_score
import joblib

from dataset import CommodityDataset
from models.tri_modal_kan_mamba import TriModalKANMambaModel

def load_deep_model(pth_path: str, device: str = "cpu"):
    model = TriModalKANMambaModel(
        d_model=64,
        d_env=64,
        d_fused=128,
        num_classes=4,
        aux_padi_head=True,
        hierarchical=False,
    ).to(device)
    model.load_state_dict(torch.load(pth_path, map_location=device))
    model.eval()
    return model

def evaluate_deep(model, loader, device):
    all_preds = []
    all_trues = []
    with torch.no_grad():
        for batch in loader:
            out = model(
                batch["x_optical"].to(device),
                batch["x_sar"].to(device),
                batch["x_temp"].to(device),
                batch["coords"].to(device),
                batch["topo"].to(device),
                batch["chirps"].to(device),
                batch["optical_quality"].to(device),
            )
            preds = out["preds"].cpu().numpy()
            all_preds.extend(preds)
            all_trues.extend(batch["label"].numpy())
    acc = accuracy_score(all_trues, all_preds) * 100
    macro_f1 = f1_score(all_trues, all_preds, average="macro")
    return acc, macro_f1, all_trues, all_preds

def build_flat_features(item):
    feats = []
    feats.append(item["x_optical"].numpy().reshape(-1))
    feats.append(item["x_sar"].numpy().reshape(-1))
    feats.append(item["x_temp"].numpy().reshape(-1))
    feats.append(item["coords"].numpy())
    feats.append(item["topo"].numpy())
    feats.append(item["chirps"].numpy())
    feats.append(item["optical_quality"].numpy().reshape(-1))
    return np.concatenate(feats)

def evaluate_shallow(model, X_test, y_test):
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred) * 100
    macro_f1 = f1_score(y_test, y_pred, average="macro")
    return acc, macro_f1, y_test, y_pred

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate saved models on a held‑out test set")
    parser.add_argument("--csv", type=str, default=r"Data/Sample komoditas lengkap tanpa interpolasi.csv")
    parser.add_argument("--deep_ckpt", type=str, default=r"output_experiments/tri_modal_kan_mamba_fold4.pth", help="Best deep model checkpoint (choose the one with highest macro‑F1)")
    parser.add_argument("--shallow_ckpt", type=str, default=r"shallow_models_ckpt/GradientBoosting.joblib", help="Best shallow model (GradientBoosting works well)")
    parser.add_argument("--test_size", type=float, default=0.2, help="Proportion of data to hold out for testing")
    args = parser.parse_args()

    # Load full dataframe and split into train/val (as used for training) and test
    df = pd.read_csv(args.csv)
    # Create a temporary dataset to extract labels (since CSV lacks explicit 'label' column)
    temp_dataset = CommodityDataset(df)
    labels = np.array([temp_dataset[i]["label"].item() for i in range(len(temp_dataset))])
    # Use stratified split based on extracted labels
    indices = np.arange(len(df))
    train_val_idx, test_idx = train_test_split(indices, test_size=args.test_size, stratify=labels, random_state=42)
    train_val_df = df.iloc[train_val_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    # Build test dataset for deep model (same preprocessing as training)
    test_dataset = CommodityDataset(test_df)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=64, shuffle=False)

    # ---------- Deep model evaluation ----------
    device = torch.device("cpu")
    deep_model = load_deep_model(args.deep_ckpt, device=device)
    deep_acc, deep_f1, deep_y, deep_pred = evaluate_deep(deep_model, test_loader, device)
    print("--- Deep model (Tri‑Modal KAN‑Mamba) on test set ---")
    print(f"Accuracy : {deep_acc:.2f}%")
    print(f"Macro‑F1 : {deep_f1:.4f}")
    print(classification_report(deep_y, deep_pred, target_names=["Padi","Jagung","Tebu","Lainnya"]))

    # ---------- Shallow model evaluation ----------
    # Build flat feature matrix for shallow models
    X_test = []
    y_test = []
    for i in range(len(test_dataset)):
        item = test_dataset[i]
        X_test.append(build_flat_features(item))
        y_test.append(item["label"].item())
    X_test = np.stack(X_test)
    y_test = np.array(y_test)
    shallow_model = joblib.load(args.shallow_ckpt)
    sh_acc, sh_f1, _, _ = evaluate_shallow(shallow_model, X_test, y_test)
    print("--- Shallow model (GradientBoosting) on test set ---")
    print(f"Accuracy : {sh_acc:.2f}%")
    print(f"Macro‑F1 : {sh_f1:.4f}")
    print(classification_report(y_test, shallow_model.predict(X_test), target_names=["Padi","Jagung","Tebu","Lainnya"]))
