import os
import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple, List, Optional
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt

CLASS_NAMES = ["Padi", "Jagung", "Tebu", "Lainnya"]


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    """Calculate comprehensive evaluation metrics for multi-class classification."""
    acc = accuracy_score(y_true, y_pred) * 100.0
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    macro_prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
    macro_rec = recall_score(y_true, y_pred, average="macro", zero_division=0)

    cm = confusion_matrix(y_true, y_pred, labels=np.arange(len(CLASS_NAMES)))
    cm_df = pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES)

    report_str = classification_report(
        y_true,
        y_pred,
        labels=np.arange(len(CLASS_NAMES)),
        target_names=CLASS_NAMES,
        digits=4,
        zero_division=0
    )

    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "macro_precision": macro_prec,
        "macro_recall": macro_rec,
        "confusion_matrix": cm_df,
        "report_str": report_str
    }


def evaluate_shallow_model(model: Any, X_val: pd.DataFrame, y_val: pd.Series) -> Dict[str, Any]:
    """Evaluate a trained scikit-learn model."""
    y_pred = model.predict(X_val)
    metrics = calculate_metrics(y_val.values, y_pred)
    if hasattr(model, "predict_proba"):
        metrics["y_probs"] = model.predict_proba(X_val)
    return metrics


def evaluate_deep_model(
    model: Any,
    loader: Any,
    device: Any,
    hierarchical: bool = False
) -> Dict[str, Any]:
    """
    Evaluate a PyTorch deep learning model on a DataLoader.
    Supports both direct multiclass and 2-stage hierarchical chained inference.
    """
    import torch
    model.eval()
    all_preds, all_trues = [], []

    with torch.no_grad():
        for batch in loader:
            if isinstance(batch, (list, tuple)):
                # Standard (X, y) tuple from TensorDataset
                X_b, y_b = batch
                X_b = X_b.to(device)
                logits = model(X_b)
                preds = logits.argmax(dim=1).cpu().numpy()
                trues = y_b.numpy()
            elif isinstance(batch, dict):
                # Multi-modal dictionary batch
                labels = batch["label"].numpy()
                x_spec = batch["x_spec"].to(device)
                x_temp = batch["x_temp"].to(device)
                coords = batch["coords"].to(device)
                topo = batch["topo"].to(device)
                chirps = batch["chirps"].to(device)
                cloud_mask = batch["cloud_mask"].to(device)

                out = model(x_spec, x_temp, coords, topo, chirps, cloud_mask)

                if hierarchical and "stage1_logits" in out:
                    s1 = out["stage1_logits"].argmax(dim=1).cpu().numpy()  # 0: Padi, 1: Others
                    s2 = out["stage2_logits"].argmax(dim=1).cpu().numpy()  # 0: Jagung, 1: Tebu, 2: Lainnya
                    preds = np.zeros_like(s1)
                    for i in range(len(s1)):
                        preds[i] = 0 if s1[i] == 0 else (s2[i] + 1)
                else:
                    logits = out.get("logits", out.get("stage1_logits"))
                    preds = logits.argmax(dim=1).cpu().numpy()

                trues = labels

            all_preds.extend(preds)
            all_trues.extend(trues)

    all_preds = np.array(all_preds)
    all_trues = np.array(all_trues)
    metrics = calculate_metrics(all_trues, all_preds)
    metrics["preds"] = all_preds
    metrics["trues"] = all_trues
    return metrics


def aggregate_cv_results(fold_results: List[Dict[str, Any]], model_name: str) -> pd.DataFrame:
    """Compute mean and std metrics across cross-validation folds."""
    records = []
    for f in fold_results:
        records.append({
            "fold": f["fold"],
            "accuracy": f["accuracy"],
            "macro_f1": f["macro_f1"],
            "weighted_f1": f["weighted_f1"]
        })
    df_folds = pd.DataFrame(records)

    mean_acc, std_acc = df_folds["accuracy"].mean(), df_folds["accuracy"].std(ddof=1)
    mean_f1, std_f1 = df_folds["macro_f1"].mean(), df_folds["macro_f1"].std(ddof=1)

    summary_df = pd.DataFrame([{
        "model": model_name,
        "acc_mean": mean_acc,
        "acc_std": std_acc,
        "macro_f1_mean": mean_f1,
        "macro_f1_std": std_f1,
    }])

    return summary_df


def plot_confusion_matrix(cm_df: pd.DataFrame, title: str, save_path: str):
    """Plot and save confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm_df.values, cmap="Blues")

    # Ticks
    ax.set_xticks(np.arange(len(cm_df.columns)))
    ax.set_yticks(np.arange(len(cm_df.index)))
    ax.set_xticklabels(cm_df.columns)
    ax.set_yticklabels(cm_df.index)

    # Values in cells
    for i in range(len(cm_df.index)):
        for j in range(len(cm_df.columns)):
            val = cm_df.values[i, j]
            color = "white" if val > cm_df.values.max() / 2 else "black"
            ax.text(j, i, str(val), ha="center", va="center", color=color, fontweight="bold")

    ax.set_title(title)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    fig.colorbar(im, ax=ax)
    plt.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close()
