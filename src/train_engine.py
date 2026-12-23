import os
import joblib
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Tuple, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import GridSearchCV
from sklearn.utils.class_weight import compute_class_weight

from data_utils import clean_dataset, SpatialSplitManager, extract_features_and_labels, LABEL_NAMES
from models import get_deep_model, get_shallow_models, DEEP_ARCHITECTURES
from evaluator import calculate_metrics, evaluate_deep_model, evaluate_shallow_model, aggregate_cv_results


class FocalLoss(nn.Module):
    """
    Multi-class Focal Loss (Lin et al., 2017) combined with balanced class weights.
    Reference: split save_cnn1d_training_improved_3_spatial.ipynb
    """
    def __init__(self, alpha: Optional[torch.Tensor] = None, gamma: float = 1.5, reduction: str = "mean"):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=1)
        probs = log_probs.exp()
        log_pt = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1)

        focal_term = (1.0 - pt) ** self.gamma
        loss = -focal_term * log_pt

        if self.alpha is not None:
            at = self.alpha.gather(0, targets)
            loss = loss * at

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


class EarlyStopping:
    """Early stopping on validation macro F1-score with best model restoration."""
    def __init__(self, patience: int = 30, min_delta_loss: float = 1e-5, min_delta_f1: float = 1e-4):
        self.patience = patience
        self.min_delta_loss = min_delta_loss
        self.min_delta_f1 = min_delta_f1
        self.counter = 0
        self.best_loss = float("inf")
        self.best_f1_macro = -float("inf")
        self.best_state = None
        self.stop = False

    def step(self, val_loss: float, val_f1_macro: float, model: nn.Module):
        improved_loss = val_loss < self.best_loss - self.min_delta_loss
        improved_f1 = val_f1_macro > self.best_f1_macro + self.min_delta_f1

        if improved_loss:
            self.best_loss = val_loss
        if improved_f1:
            self.best_f1_macro = val_f1_macro
            self.best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if improved_loss or improved_f1:
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.stop = True

    def load_best(self, model: nn.Module):
        if self.best_state is not None:
            model.load_state_dict(self.best_state)


def get_safe_device(force_cpu: bool = False) -> torch.device:
    """Detects whether CUDA is available and compatible with installed PyTorch build."""
    if force_cpu or not torch.cuda.is_available():
        return torch.device("cpu")
    try:
        t = torch.zeros(1, device="cuda")
        _ = t + 1
        return torch.device("cuda")
    except Exception as e:
        print(f"[WARN] GPU error: {e}. Falling back to CPU.")
        return torch.device("cpu")


def make_tensor_loader(X: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    ds = TensorDataset(torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.long))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def train_shallow_pipeline(
    df: pd.DataFrame,
    output_dir: str = "output_shallow",
    n_splits: int = 5,
    fast_mode: bool = False,
    split_file: Optional[str] = None
) -> Dict[str, pd.DataFrame]:
    """
    Train and evaluate shallow machine learning models using Spatial K-Fold CV & GridSearchCV.
    Reference: shallow_learning2.ipynb
    """
    os.makedirs(output_dir, exist_ok=True)
    df_clean = clean_dataset(df)
    X, y, feat_cols = extract_features_and_labels(df_clean)
    print(f"[SHALLOW] Extracted {X.shape[1]} features across {len(X)} samples.")

    split_mgr = SpatialSplitManager(n_splits=n_splits, split_file=split_file)
    folds = split_mgr.get_or_create_splits(df_clean)

    param_grids = get_shallow_models(fast_mode=fast_mode)
    all_summaries = []

    for model_name, config in param_grids.items():
        print(f"\n{'='*20} TRAINING SHALLOW: {model_name} {'='*20}")
        fold_results = []

        for fold_idx, (train_idx, val_idx) in enumerate(folds, start=1):
            X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
            X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]

            grid = GridSearchCV(
                estimator=config['model'],
                param_grid=config['params'],
                cv=3,
                scoring='accuracy',
                n_jobs=1,
                verbose=0
            )
            grid.fit(X_train, y_train)
            best_model = grid.best_estimator_

            # Save best model checkpoint per fold
            model_path = os.path.join(output_dir, f"{model_name}_fold{fold_idx}.joblib")
            joblib.dump(best_model, model_path)

            metrics = evaluate_shallow_model(best_model, X_val, y_val)
            metrics["fold"] = fold_idx
            fold_results.append(metrics)

            print(f"  [Fold {fold_idx}] Val Acc: {metrics['accuracy']:.2f}% | Val Macro F1: {metrics['macro_f1']:.4f}")

        # Aggregate fold metrics
        summary = aggregate_cv_results(fold_results, model_name)
        all_summaries.append(summary)
        print(f"  --> {model_name} Mean Acc: {summary['acc_mean'].values[0]:.2f}% +/- {summary['acc_std'].values[0]:.2f}% | F1: {summary['macro_f1_mean'].values[0]:.4f}")

    combined_summary = pd.concat(all_summaries, ignore_index=True)
    combined_summary.to_csv(os.path.join(output_dir, "shallow_cv_summary.csv"), index=False)
    print(f"\n[INFO] Shallow CV summary saved to: {os.path.join(output_dir, 'shallow_cv_summary.csv')}")
    return {"summary": combined_summary}


def train_deep_pipeline(
    df: pd.DataFrame,
    arch_name: str = "CNN1D",
    hierarchical: bool = False,
    output_dir: str = "output_deep",
    n_splits: int = 5,
    epochs: int = 100,
    batch_size: int = 64,
    lr: float = 1e-3,
    patience: int = 30,
    split_file: Optional[str] = None,
    force_cpu: bool = False
) -> Dict[str, Any]:
    """
    Train and evaluate deep learning models (CNN1D / CNN1D_LSTM_ATT) using Spatial K-Fold CV.
    Reference: split save_cnn1d_training_improved_3_spatial.ipynb
    """
    os.makedirs(output_dir, exist_ok=True)
    device = get_safe_device(force_cpu=force_cpu)
    print(f"[DEEP] Training {arch_name} (Hierarchical={hierarchical}) on {device}")

    df_clean = clean_dataset(df)
    X_df, y_sr, feat_cols = extract_features_and_labels(df_clean)
    X_all = X_df.values.astype(np.float32)
    y_all = y_sr.values.astype(np.int64)
    input_size = X_all.shape[1]

    split_mgr = SpatialSplitManager(n_splits=n_splits, split_file=split_file)
    folds = split_mgr.get_or_create_splits(df_clean)

    fold_results = []

    for fold_idx, (train_idx, val_idx) in enumerate(folds, start=1):
        print(f"\n{'='*20} [{arch_name}] FOLD {fold_idx}/{n_splits} {'='*20}")
        X_tr, X_val = X_all[train_idx], X_all[val_idx]
        y_tr, y_val = y_all[train_idx], y_all[val_idx]

        if not hierarchical:
            # ── MULTICLASS (4 Classes) ──────────────────────────────────
            train_loader = make_tensor_loader(X_tr, y_tr, batch_size=batch_size, shuffle=True)
            val_loader = make_tensor_loader(X_val, y_val, batch_size=batch_size, shuffle=False)

            cw = compute_class_weight("balanced", classes=np.arange(4), y=y_tr)
            alpha = torch.tensor(cw, dtype=torch.float32).to(device)

            model = get_deep_model(arch_name, input_size=input_size, num_classes=4).to(device)
            criterion = FocalLoss(alpha=alpha, gamma=1.5)
            optimizer = torch.optim.Adam(model.parameters(), lr=lr)
            early_stop = EarlyStopping(patience=patience)

            for epoch in range(1, epochs + 1):
                model.train()
                tr_loss = 0.0
                for X_b, y_b in train_loader:
                    X_b, y_b = X_b.to(device), y_b.to(device)
                    optimizer.zero_grad()
                    out = model(X_b)
                    loss = criterion(out, y_b)
                    loss.backward()
                    optimizer.step()
                    tr_loss += loss.item()

                # Evaluate on val_loader
                val_metrics = evaluate_deep_model(model, val_loader, device=device)
                early_stop.step(tr_loss / len(train_loader), val_metrics["macro_f1"], model)

                if epoch % 25 == 0 or epoch == 1:
                    print(f"  Epoch {epoch:3d}/{epochs} | Val Acc: {val_metrics['accuracy']:.2f}% | Val Macro F1: {val_metrics['macro_f1']:.4f}")

                if early_stop.stop:
                    print(f"  [STOP] Early stopping at epoch {epoch}")
                    break

            early_stop.load_best(model)
            model_path = os.path.join(output_dir, f"{arch_name}_multiclass_fold{fold_idx}.pth")
            torch.save(model.state_dict(), model_path)

            final_metrics = evaluate_deep_model(model, val_loader, device=device)
            final_metrics["fold"] = fold_idx
            fold_results.append(final_metrics)

        else:
            # ── HIERARCHICAL (Stage 1: Padi vs Others, Stage 2: Jagung vs Tebu vs Lainnya) ──
            # Stage 1: Padi (0) vs Others (1)
            y_tr_s1 = (y_tr != 0).astype(np.int64)
            y_val_s1 = (y_val != 0).astype(np.int64)
            tr_loader_s1 = make_tensor_loader(X_tr, y_tr_s1, batch_size=batch_size, shuffle=True)
            val_loader_s1 = make_tensor_loader(X_val, y_val_s1, batch_size=batch_size, shuffle=False)

            cw_s1 = compute_class_weight("balanced", classes=np.array([0, 1]), y=y_tr_s1)
            model_s1 = get_deep_model(arch_name, input_size=input_size, num_classes=2).to(device)
            criterion_s1 = FocalLoss(alpha=torch.tensor(cw_s1, dtype=torch.float32).to(device), gamma=2.0)
            optimizer_s1 = torch.optim.Adam(model_s1.parameters(), lr=lr)
            es_s1 = EarlyStopping(patience=patience)

            for epoch in range(1, epochs + 1):
                model_s1.train()
                tr_loss = 0.0
                for X_b, y_b in tr_loader_s1:
                    X_b, y_b = X_b.to(device), y_b.to(device)
                    optimizer_s1.zero_grad()
                    loss = criterion_s1(model_s1(X_b), y_b)
                    loss.backward(); optimizer_s1.step(); tr_loss += loss.item()
                m_s1 = evaluate_deep_model(model_s1, val_loader_s1, device=device)
                es_s1.step(tr_loss / len(tr_loader_s1), m_s1["macro_f1"], model_s1)
                if es_s1.stop: break

            es_s1.load_best(model_s1)
            torch.save(model_s1.state_dict(), os.path.join(output_dir, f"{arch_name}_hierarki_s1_fold{fold_idx}.pth"))

            # Stage 2: Others subset (Jagung:0, Tebu:1, Lainnya:2)
            mask_tr2 = (y_tr != 0)
            mask_val2 = (y_val != 0)
            X_tr2, y_tr2 = X_tr[mask_tr2], y_tr[mask_tr2] - 1
            X_val2, y_val2 = X_val[mask_val2], y_val[mask_val2] - 1

            tr_loader_s2 = make_tensor_loader(X_tr2, y_tr2, batch_size=batch_size, shuffle=True)
            val_loader_s2 = make_tensor_loader(X_val2, y_val2, batch_size=batch_size, shuffle=False)

            cw_s2 = compute_class_weight("balanced", classes=np.array([0, 1, 2]), y=y_tr2)
            model_s2 = get_deep_model(arch_name, input_size=input_size, num_classes=3).to(device)
            criterion_s2 = FocalLoss(alpha=torch.tensor(cw_s2, dtype=torch.float32).to(device), gamma=1.5)
            optimizer_s2 = torch.optim.Adam(model_s2.parameters(), lr=lr)
            es_s2 = EarlyStopping(patience=patience)

            for epoch in range(1, epochs + 1):
                model_s2.train()
                tr_loss = 0.0
                for X_b, y_b in tr_loader_s2:
                    X_b, y_b = X_b.to(device), y_b.to(device)
                    optimizer_s2.zero_grad()
                    loss = criterion_s2(model_s2(X_b), y_b)
                    loss.backward(); optimizer_s2.step(); tr_loss += loss.item()
                m_s2 = evaluate_deep_model(model_s2, val_loader_s2, device=device)
                es_s2.step(tr_loss / len(tr_loader_s2), m_s2["macro_f1"], model_s2)
                if es_s2.stop: break

            es_s2.load_best(model_s2)
            torch.save(model_s2.state_dict(), os.path.join(output_dir, f"{arch_name}_hierarki_s2_fold{fold_idx}.pth"))

            # Chained inference evaluation over full val set
            model_s1.eval()
            model_s2.eval()
            with torch.no_grad():
                X_val_t = torch.tensor(X_val, dtype=torch.float32).to(device)
                pred_s1 = model_s1(X_val_t).argmax(dim=1).cpu().numpy()  # 0: Padi, 1: Others
                others_idx = np.where(pred_s1 == 1)[0]
                final_preds = np.zeros(len(y_val), dtype=np.int64)

                if len(others_idx) > 0:
                    pred_s2 = model_s2(X_val_t[others_idx]).argmax(dim=1).cpu().numpy()
                    final_preds[others_idx] = pred_s2 + 1

            chained_metrics = calculate_metrics(y_val, final_preds)
            chained_metrics["fold"] = fold_idx
            fold_results.append(chained_metrics)
            print(f"  [Fold {fold_idx} Chained] Accuracy: {chained_metrics['accuracy']:.2f}% | Macro F1: {chained_metrics['macro_f1']:.4f}")

    summary = aggregate_cv_results(fold_results, f"{arch_name}_{'hierarchical' if hierarchical else 'multiclass'}")
    summary.to_csv(os.path.join(output_dir, f"{arch_name}_cv_summary.csv"), index=False)
    print(f"\n[INFO] Deep CV summary saved to: {os.path.join(output_dir, f'{arch_name}_cv_summary.csv')}")
    return {"summary": summary, "fold_results": fold_results}
