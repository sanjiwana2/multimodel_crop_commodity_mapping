import os
import argparse
from typing import Tuple, Dict, List, Optional
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score

from dataset import CommodityDataset
from models import TriModalKANMambaModel, MultiTaskCommodityLoss


class FocalLoss(nn.Module):
    """
    Multi-class Focal Loss with class weights alpha.
    Down-weights easy well-classified examples to focus on difficult minority crops.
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
    """Early stopping on validation macro F1-score with model checkpoint saving."""
    def __init__(self, patience: int = 25, min_delta: float = 1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_f1 = -float("inf")
        self.best_state = None
        self.early_stop = False

    def step(self, val_f1: float, model: nn.Module) -> bool:
        if val_f1 > self.best_f1 + self.min_delta:
            self.best_f1 = val_f1
            self.best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            self.counter = 0
            return True
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
            return False

    def load_best(self, model: nn.Module):
        if self.best_state is not None:
            model.load_state_dict(self.best_state)


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device
) -> float:
    model.train()
    total_loss = 0.0

    for batch in loader:
        x_optical = batch["x_optical"].to(device)
        x_sar = batch["x_sar"].to(device)
        x_temp = batch["x_temp"].to(device)
        coords = batch["coords"].to(device)
        topo = batch["topo"].to(device)
        chirps = batch["chirps"].to(device)
        optical_quality = batch["optical_quality"].to(device)
        labels = batch["label"].to(device)  # 0: Padi, 1: Jagung, 2: Tebu, 3: Lainnya

        optimizer.zero_grad()
        out = model(x_optical, x_sar, x_temp, coords, topo, chirps, optical_quality)

        loss = criterion(out["logits"], out.get("aux_padi_logits"), labels)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device
) -> Tuple[float, float, np.ndarray, np.ndarray]:
    model.eval()
    all_preds, all_trues = [], []

    with torch.no_grad():
        for batch in loader:
            x_optical = batch["x_optical"].to(device)
            x_sar = batch["x_sar"].to(device)
            x_temp = batch["x_temp"].to(device)
            coords = batch["coords"].to(device)
            topo = batch["topo"].to(device)
            chirps = batch["chirps"].to(device)
            optical_quality = batch["optical_quality"].to(device)
            labels = batch["label"].numpy()

            out = model(x_optical, x_sar, x_temp, coords, topo, chirps, optical_quality)
            final_preds = out["preds"].cpu().numpy()

            all_preds.extend(final_preds)
            all_trues.extend(labels)

    all_preds = np.array(all_preds)
    all_trues = np.array(all_trues)

    acc = accuracy_score(all_trues, all_preds) * 100.0
    macro_f1 = f1_score(all_trues, all_preds, average="macro", zero_division=0)

    return acc, macro_f1, all_preds, all_trues


def get_device(requested: Optional[str] = None) -> torch.device:
    if requested:
        return torch.device(requested)
    if torch.cuda.is_available():
        try:
            # Check if current PyTorch build supports this GPU's compute capability
            t = torch.zeros(1, device="cuda")
            _ = t + 1
            return torch.device("cuda")
        except Exception as e:
            print(f"[WARN] CUDA error on initialization: {e}")
            print("[WARN] Incompatible GPU architecture (e.g. RTX 50-series sm_120). Falling back to CPU.")
            return torch.device("cpu")
    return torch.device("cpu")


def run_training(
    csv_path: str,
    output_dir: str = "output_experiments",
    n_splits: int = 5,
    epochs: int = 150,
    batch_size: int = 32,
    lr: float = 1e-3,
    hierarchical: bool = True,
    device_name: Optional[str] = None,
    split_file: Optional[str] = None
):
    os.makedirs(output_dir, exist_ok=True)
    device = get_device(device_name)
    print(f"[INFO] Training on device: {device}")

    # 1. Load dataset
    print(f"[INFO] Reading data from {csv_path}...")
    df = pd.read_csv(csv_path)
    full_dataset = CommodityDataset(df)
    print(f"[INFO] Dataset loaded: {len(full_dataset)} total samples across 4 classes.")

    # 2. Spatial Stratified Group K-Fold Cross Validation
    if split_file:
        from data_utils import SpatialSplitManager
        split_mgr = SpatialSplitManager(n_splits=n_splits, split_file=split_file)
        folds = split_mgr.get_or_create_splits(full_dataset.df)
    else:
        groups = full_dataset.grid_ids
        labels = full_dataset.labels
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
        folds = list(sgkf.split(np.arange(len(full_dataset)), labels, groups=groups))

    fold_results = []
    class_names = ["Padi", "Jagung", "Tebu", "Lainnya"]

    for fold, (train_idx, val_idx) in enumerate(folds, 1):
        print(f"\n{'='*25} FOLD {fold}/{n_splits} {'='*25}")
        
        # Spatial leakage verification
        leakage = set(groups[train_idx]) & set(groups[val_idx])
        assert len(leakage) == 0, f"Spatial group leakage detected in fold {fold}!"

        train_sub = Subset(full_dataset, train_idx)
        val_sub = Subset(full_dataset, val_idx)

        train_loader = DataLoader(train_sub, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_sub, batch_size=batch_size, shuffle=False)

        # Compute balanced class weights for Focal Loss
        y_train = labels[train_idx]
        cw_4 = compute_class_weight("balanced", classes=np.arange(4), y=y_train)
        alpha_4 = torch.tensor(cw_4, dtype=torch.float32).to(device)

        # Auxiliary binary weights (Padi vs Others)
        y_train_s1 = (y_train != 0).astype(int)
        cw_s1 = compute_class_weight("balanced", classes=np.array([0, 1]), y=y_train_s1)
        alpha_s1 = torch.tensor(cw_s1, dtype=torch.float32).to(device)

        criterion = MultiTaskCommodityLoss(
            alpha_4c=alpha_4,
            alpha_aux=alpha_s1,
            gamma=1.5,
            aux_weight=0.25
        )

        # Fresh model instance
        model = TriModalKANMambaModel(
            d_model=64,
            d_env=64,
            d_fused=128,
            num_classes=4,
            aux_padi_head=True,
            hierarchical=False
        ).to(device)

        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        early_stopping = EarlyStopping(patience=30)

        for epoch in range(1, epochs + 1):
            train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
            val_acc, val_f1, _, _ = evaluate(model, val_loader, device)
            scheduler.step()

            if epoch % 25 == 0 or epoch == 1:
                print(f"Epoch {epoch:3d}/{epochs} | Loss: {train_loss:.4f} | Val Acc: {val_acc:.2f}% | Val Macro-F1: {val_f1:.4f}")

            improved = early_stopping.step(val_f1, model)
            if early_stopping.early_stop:
                print(f"[STOP] Early stopping at epoch {epoch} (Best Val F1: {early_stopping.best_f1:.4f})")
                break

        # Load best checkpoint and evaluate
        early_stopping.load_best(model)
        torch.save(model.state_dict(), os.path.join(output_dir, f"tri_modal_kan_mamba_fold{fold}.pth"))

        best_acc, best_f1, preds, trues = evaluate(model, val_loader, device)
        print(f"\nFold {fold} Final Evaluation (Best Checkpoint):")
        print(f"Accuracy: {best_acc:.2f}% | Macro F1: {best_f1:.4f}")
        print(classification_report(trues, preds, target_names=class_names, digits=4))
        print("Confusion Matrix:")
        print(pd.DataFrame(confusion_matrix(trues, preds), index=class_names, columns=class_names))

        fold_results.append({
            "fold": fold,
            "val_accuracy": best_acc,
            "val_macro_f1": best_f1
        })

    # Summary
    df_res = pd.DataFrame(fold_results)
    df_res.to_csv(os.path.join(output_dir, "cv_summary.csv"), index=False)
    print("\n" + "="*50)
    print("5-FOLD CROSS-VALIDATION SUMMARY:")
    print("="*50)
    print(f"Mean Accuracy : {df_res['val_accuracy'].mean():.2f}% +/- {df_res['val_accuracy'].std():.2f}%")
    print(f"Mean Macro F1 : {df_res['val_macro_f1'].mean():.4f} +/- {df_res['val_macro_f1'].std():.4f}")
    print(f"Results saved to: {output_dir}")
    return {"summary": df_res, "fold_results": fold_results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Tri-Modal KAN-Mamba Agricultural Commodity Classifier")
    parser.add_argument("--csv", type=str, default=r"Data/Sample komoditas lengkap tanpa interpolasi.csv", help="Path to input dataset CSV")
    parser.add_argument("--output_dir", type=str, default="output_experiments", help="Folder to save checkpoints & logs")
    parser.add_argument("--epochs", type=int, default=150, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    args = parser.parse_args()

    run_training(csv_path=args.csv, output_dir=args.output_dir, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
