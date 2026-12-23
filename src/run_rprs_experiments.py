import os
import sys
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
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from scipy.optimize import minimize
from scipy.special import softmax

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
SRC_DIR = os.path.join(ROOT_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from data_utils import clean_dataset
from dataset import CommodityDataset
from models import CompactGeoMoEModel
from src.run_controlled_benchmark_161 import (
    FEAT_COLS_161,
    compute_all_metrics,
    summarize_folds,
    temporal_interpolate_dataframe,
)

CKPT_DIR = os.path.join(ROOT_DIR, "IJRS_Submission", "v4_package", "checkpoints")
OUT_DIR = os.path.join(ROOT_DIR, "experimental", "rprs_calibration")
os.makedirs(OUT_DIR, exist_ok=True)


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def class_recalls(y_true: np.ndarray, y_pred: np.ndarray):
    recs = []
    for c in range(4):
        m = (y_true == c)
        recs.append(float((y_pred[m] == c).mean() * 100.0) if m.sum() > 0 else 0.0)
    return recs  # Rice, Maize, Sugarcane, Other


class CorrectionGateMLP(nn.Module):
    """Lightweight MLP binary gate predicting whether a sample is Non-Rice (class 1..3)."""
    def __init__(self, in_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, 64),
            nn.SiLU(),
            nn.Dropout(0.20),
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def build_gate_features(p_gb: np.ndarray, p_moe: np.ndarray, w_geo: np.ndarray, z_pca: np.ndarray) -> np.ndarray:
    diff = np.abs(p_gb - p_moe)
    disagree = (p_gb.argmax(1) != p_moe.argmax(1)).astype(np.float32)[:, None]
    s_nr_gb = (p_gb[:, 1:].max(axis=1) - p_gb[:, 0])[:, None]
    s_nr_moe = (p_moe[:, 1:].max(axis=1) - p_moe[:, 0])[:, None]
    return np.hstack([p_gb, p_moe, w_geo, z_pca, diff, disagree, s_nr_gb, s_nr_moe]).astype(np.float32)


def train_gate_mlp(X_tr: np.ndarray, y_bin_tr: np.ndarray, sample_w: np.ndarray, epochs: int = 80, lr: float = 1e-3):
    seed_everything(42)
    scaler = StandardScaler()
    X_s = scaler.fit_transform(X_tr).astype(np.float32)
    model = CorrectionGateMLP(X_s.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    Xt = torch.tensor(X_s)
    yt = torch.tensor(y_bin_tr, dtype=torch.float32)
    wt = torch.tensor(sample_w, dtype=torch.float32)
    bce = nn.BCEWithLogitsLoss(reduction="none")

    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        logits = model(Xt)
        loss = (bce(logits, yt) * wt).mean()
        loss.backward()
        opt.step()

    model.eval()
    return model, scaler


def predict_gate(model, scaler, X: np.ndarray) -> np.ndarray:
    X_s = scaler.transform(X).astype(np.float32)
    with torch.no_grad():
        return torch.sigmoid(model(torch.tensor(X_s))).numpy()


# --- Calibration helpers (fit strictly on OOF tr_idx) ---
def fit_temperature(probs: np.ndarray, y: np.ndarray) -> float:
    eps = 1e-7
    log_p = np.log(np.clip(probs, eps, 1.0))

    def nll(T):
        t = max(float(T[0]), 0.05)
        p_cal = softmax(log_p / t, axis=1)
        return -np.mean(np.log(np.clip(p_cal[np.arange(len(y)), y], eps, 1.0)))

    res = minimize(nll, x0=[1.0], bounds=[(0.1, 10.0)], method="L-BFGS-B")
    return float(res.x[0])


def apply_temperature(probs: np.ndarray, T: float) -> np.ndarray:
    log_p = np.log(np.clip(probs, 1e-7, 1.0))
    return softmax(log_p / T, axis=1)


def fit_ovr_isotonic(probs: np.ndarray, y: np.ndarray):
    cals = []
    for c in range(4):
        ir = IsotonicRegression(out_of_bounds="clip")
        ir.fit(probs[:, c], (y == c).astype(np.float32))
        cals.append(ir)
    return cals


def apply_ovr_isotonic(probs: np.ndarray, cals) -> np.ndarray:
    out = np.column_stack([cals[c].predict(probs[:, c]) for c in range(4)])
    s = np.clip(out.sum(axis=1, keepdims=True), 1e-7, None)
    return out / s


def fit_ovr_platt(probs: np.ndarray, y: np.ndarray):
    cals = []
    for c in range(4):
        lr = LogisticRegression(C=1.0)
        lr.fit(probs[:, [c]], (y == c).astype(np.int64))
        cals.append(lr)
    return cals


def apply_ovr_platt(probs: np.ndarray, cals) -> np.ndarray:
    out = np.column_stack([cals[c].predict_proba(probs[:, [c]])[:, 1] for c in range(4)])
    s = np.clip(out.sum(axis=1, keepdims=True), 1e-7, None)
    return out / s


def rprs_predict(p_primary: np.ndarray, gate_scores: np.ndarray, tau_gate: float = 0.50, p_nr_source: np.ndarray = None) -> np.ndarray:
    if p_nr_source is None:
        p_nr_source = p_primary
    pred = p_primary.argmax(axis=1).copy()
    mask = (pred == 0) & (gate_scores > tau_gate)
    pred[mask] = 1 + p_nr_source[mask, 1:].argmax(axis=1)
    return pred


def rprs_margin_predict(p_cal: np.ndarray, gate_scores: np.ndarray, tau_margin: float, tau_gate: float = 0.50) -> np.ndarray:
    s_nr = p_cal[:, 1:].max(axis=1) - p_cal[:, 0]
    pred = p_cal.argmax(axis=1).copy()
    rice_mask = (pred == 0)
    # Conservative Rice preservation: require BOTH calibrated margin > tau_margin AND gate > tau_gate
    switch_mask = rice_mask & (s_nr > tau_margin) & (gate_scores > tau_gate)
    pred[switch_mask] = 1 + p_cal[switch_mask, 1:].argmax(axis=1)
    return pred


def main():
    seed_everything(42)
    cache_path = os.path.join(OUT_DIR, "oof_cache.npz")

    df_clean = clean_dataset(pd.read_csv(os.path.join(ROOT_DIR, "Data", "Sample komoditas lengkap tanpa interpolasi.csv")))
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    _, te_idx = next(gss.split(df_clean, df_clean["label"], groups=df_clean["id"]))
    df_test_fixed = df_clean.iloc[te_idx].copy().reset_index(drop=True)
    test_tiles = set(df_test_fixed["id"])

    df_raw = clean_dataset(pd.read_csv(os.path.join(ROOT_DIR, "Data", "sample point komoditas_raw.csv")))
    df_tv = temporal_interpolate_dataframe(df_raw[~df_raw["id"].isin(test_tiles)].copy().reset_index(drop=True))

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    cv_folds = list(sgkf.split(df_tv, df_tv["label"], groups=df_tv["id"]))

    med = df_tv[FEAT_COLS_161].median()
    X_tv_raw = df_tv[FEAT_COLS_161].fillna(med).values.astype(np.float32)
    X_te_raw = df_test_fixed[FEAT_COLS_161].fillna(med).values.astype(np.float32)
    y_tv = df_tv["label"].values
    y_te = df_test_fixed["label"].values

    if not os.path.exists(cache_path):
        print("[Step 1] Extracting 5-fold CompactGeoMoE & GB OOF/Test predictions...", flush=True)
        ds_tv = CommodityDataset(df_tv, is_training=True)
        ds_te = CommodityDataset(df_test_fixed, is_training=False, stats=ds_tv.stats)
        test_loader = DataLoader(ds_te, batch_size=64, shuffle=False)

        n_tv = len(df_tv)
        oof_p_moe = np.zeros((n_tv, 4), dtype=np.float32)
        oof_w_moe = np.zeros((n_tv, 4), dtype=np.float32)
        oof_z_moe = np.zeros((n_tv, 192), dtype=np.float32)
        te_p_moe_folds, te_w_moe_folds, te_z_moe_folds = [], [], []

        for fold_idx, (_, val_idx) in enumerate(cv_folds, 1):
            model = CompactGeoMoEModel(num_experts=4, top_k=2, num_classes=4, use_coords=True)
            model.load_state_dict(torch.load(os.path.join(CKPT_DIR, f"CompactGeoMoE_fold{fold_idx}.pth"), map_location="cpu"))
            model.eval()

            def eval_split(loader):
                probs, ws, zs = [], [], []
                with torch.no_grad():
                    for b in loader:
                        out = model(
                            b["x_optical"], b["x_sar"], b["x_temp"],
                            b["coords"], b["topo"], b["chirps"], b["optical_quality"],
                        )
                        probs.append(torch.softmax(out["logits"], dim=-1).numpy())
                        ws.append(out["expert_weights"].numpy())
                        zs.append(out["z"].numpy())
                return np.vstack(probs), np.vstack(ws), np.vstack(zs)

            p_va, w_va, z_va = eval_split(DataLoader(Subset(ds_tv, val_idx), batch_size=64, shuffle=False))
            p_te, w_te, z_te = eval_split(test_loader)
            oof_p_moe[val_idx] = p_va
            oof_w_moe[val_idx] = w_va
            oof_z_moe[val_idx] = z_va
            te_p_moe_folds.append(p_te)
            te_w_moe_folds.append(w_te)
            te_z_moe_folds.append(z_te)

        # Fit 5-fold GB (161 raw) + A1 (185) + A2 (184, no P_MoE_Rice)
        oof_p_gb = np.zeros((n_tv, 4), dtype=np.float32)
        te_p_gb_folds = np.zeros((5, len(y_te), 4), dtype=np.float32)
        oof_p_a1 = np.zeros((n_tv, 4), dtype=np.float32)
        te_p_a1_folds = np.zeros((5, len(y_te), 4), dtype=np.float32)
        oof_p_a2 = np.zeros((n_tv, 4), dtype=np.float32)
        te_p_a2_folds = np.zeros((5, len(y_te), 4), dtype=np.float32)

        te_p_moe_mean = np.mean(te_p_moe_folds, axis=0)
        te_w_moe_mean = np.mean(te_w_moe_folds, axis=0)
        te_z_moe_mean = np.mean(te_z_moe_folds, axis=0)

        for f_i, (tr_idx, val_idx) in enumerate(cv_folds):
            # Pure GB
            clf_gb = GradientBoostingClassifier(n_estimators=400, learning_rate=0.05, max_depth=5, subsample=0.8, random_state=42)
            clf_gb.fit(X_tv_raw[tr_idx], y_tv[tr_idx])
            oof_p_gb[val_idx] = clf_gb.predict_proba(X_tv_raw[val_idx])
            te_p_gb_folds[f_i] = clf_gb.predict_proba(X_te_raw)

            scaler = StandardScaler()
            z_tr_s = scaler.fit_transform(oof_z_moe[tr_idx])
            z_va_s = scaler.transform(oof_z_moe[val_idx])
            z_te_s = scaler.transform(te_z_moe_mean)
            pca = PCA(n_components=16, random_state=42)
            z_tr_p = pca.fit_transform(z_tr_s)
            z_va_p = pca.transform(z_va_s)
            z_te_p = pca.transform(z_te_s)

            # A1: existing Option A1 (max_depth=5)
            X_tr_a1 = np.hstack([X_tv_raw[tr_idx], oof_p_moe[tr_idx], oof_w_moe[tr_idx], z_tr_p])
            X_va_a1 = np.hstack([X_tv_raw[val_idx], oof_p_moe[val_idx], oof_w_moe[val_idx], z_va_p])
            X_te_a1 = np.hstack([X_te_raw, te_p_moe_mean, te_w_moe_mean, z_te_p])
            clf_a1 = GradientBoostingClassifier(n_estimators=400, learning_rate=0.05, max_depth=5, subsample=0.8, random_state=42)
            clf_a1.fit(X_tr_a1, y_tv[tr_idx])
            oof_p_a1[val_idx] = clf_a1.predict_proba(X_va_a1)
            te_p_a1_folds[f_i] = clf_a1.predict_proba(X_te_a1)

            # A2: remove P_MoE_Rice (index 0 of oof_p_moe)
            X_tr_a2 = np.hstack([X_tv_raw[tr_idx], oof_p_moe[tr_idx, 1:], oof_w_moe[tr_idx], z_tr_p])
            X_va_a2 = np.hstack([X_tv_raw[val_idx], oof_p_moe[val_idx, 1:], oof_w_moe[val_idx], z_va_p])
            X_te_a2 = np.hstack([X_te_raw, te_p_moe_mean[:, 1:], te_w_moe_mean, z_te_p])
            clf_a2 = GradientBoostingClassifier(n_estimators=400, learning_rate=0.05, max_depth=5, subsample=0.8, random_state=42)
            clf_a2.fit(X_tr_a2, y_tv[tr_idx])
            oof_p_a2[val_idx] = clf_a2.predict_proba(X_va_a2)
            te_p_a2_folds[f_i] = clf_a2.predict_proba(X_te_a2)
            print(f"  Cached Fold {f_i+1}/5", flush=True)

        np.savez(
            cache_path,
            oof_p_moe=oof_p_moe, oof_w_moe=oof_w_moe, oof_z_moe=oof_z_moe,
            te_p_moe_mean=te_p_moe_mean, te_w_moe_mean=te_w_moe_mean, te_z_moe_mean=te_z_moe_mean,
            oof_p_gb=oof_p_gb, te_p_gb_folds=te_p_gb_folds,
            oof_p_a1=oof_p_a1, te_p_a1_folds=te_p_a1_folds,
            oof_p_a2=oof_p_a2, te_p_a2_folds=te_p_a2_folds,
        )
        print("Saved cache:", cache_path, flush=True)

    d = np.load(cache_path)
    oof_p_moe, oof_w_moe, oof_z_moe = d["oof_p_moe"], d["oof_w_moe"], d["oof_z_moe"]
    te_p_moe_mean, te_w_moe_mean, te_z_moe_mean = d["te_p_moe_mean"], d["te_w_moe_mean"], d["te_z_moe_mean"]
    oof_p_gb, te_p_gb_folds = d["oof_p_gb"], d["te_p_gb_folds"]
    oof_p_a1, te_p_a1_folds = d["oof_p_a1"], d["te_p_a1_folds"]
    oof_p_a2, te_p_a2_folds = d["oof_p_a2"], d["te_p_a2_folds"]

    results = []

    def record(exp_id, name, val_list, te_list, rec_te_list):
        vs = summarize_folds(val_list, "val")
        ts = summarize_folds(te_list, "test")
        recs = np.mean(rec_te_list, axis=0)
        row = {
            "id": exp_id,
            "experiment": name,
            "val_4c_mean": vs["val_acc_4class_mean"],
            "val_4c_std": vs["val_acc_4class_std"],
            "test_4c_mean": ts["test_acc_4class_mean"],
            "test_3c_mean": ts["test_acc_3class_padi_jagung_others_mean"],
            "test_2c_mean": ts["test_acc_2class_padi_others_mean"],
            "test_nr3c_mean": ts["test_acc_non_padi_3class_mean"],
            "test_f1_mean": ts["test_f1_4class_mean"],
            "rice_recall": recs[0],
            "maize_recall": recs[1],
            "sugarcane_recall": recs[2],
            "other_recall": recs[3],
        }
        results.append(row)
        print(
            f"[{exp_id}] {name:38s} | 4C={row['test_4c_mean']:.2f}% | NR3C={row['test_nr3c_mean']:.2f}% | "
            f"F1={row['test_f1_mean']:.4f} | Rice={row['rice_recall']:.1f}% | Maize={row['maize_recall']:.1f}% | "
            f"Sugar={row['sugarcane_recall']:.1f}% | Other={row['other_recall']:.1f}%",
            flush=True
        )

    # Reference GB
    gb_val, gb_te, gb_rec = [], [], []
    a1_val, a1_te, a1_rec = [], [], []
    a2_val, a2_te, a2_rec = [], [], []
    a3_val, a3_te, a3_rec = [], [], []
    a4_val, a4_te, a4_rec = [], [], []
    a5_val, a5_te, a5_rec = [], [], []

    chosen_calibrators = []
    chosen_taus = []

    for f_i, (tr_idx, val_idx) in enumerate(cv_folds):
        # Reference GB
        gb_val.append(compute_all_metrics(y_tv[val_idx], oof_p_gb[val_idx].argmax(1)))
        p_gb_te = te_p_gb_folds[f_i]
        gb_te.append(compute_all_metrics(y_te, p_gb_te.argmax(1)))
        gb_rec.append(class_recalls(y_te, p_gb_te.argmax(1)))

        # A1 Baseline
        a1_val.append(compute_all_metrics(y_tv[val_idx], oof_p_a1[val_idx].argmax(1)))
        p_a1_te = te_p_a1_folds[f_i]
        a1_te.append(compute_all_metrics(y_te, p_a1_te.argmax(1)))
        a1_rec.append(class_recalls(y_te, p_a1_te.argmax(1)))

        # A2 Rice prob ablation
        a2_val.append(compute_all_metrics(y_tv[val_idx], oof_p_a2[val_idx].argmax(1)))
        p_a2_te = te_p_a2_folds[f_i]
        a2_te.append(compute_all_metrics(y_te, p_a2_te.argmax(1)))
        a2_rec.append(class_recalls(y_te, p_a2_te.argmax(1)))

        # Fit PCA inside tr_idx for gate features
        scaler_z = StandardScaler()
        z_tr_s = scaler_z.fit_transform(oof_z_moe[tr_idx])
        z_va_s = scaler_z.transform(oof_z_moe[val_idx])
        z_te_s = scaler_z.transform(te_z_moe_mean)
        pca = PCA(n_components=16, random_state=42)
        z_tr_p = pca.fit_transform(z_tr_s)
        z_va_p = pca.transform(z_va_s)
        z_te_p = pca.transform(z_te_s)

        # A3: RPRS Gate trained strictly on OOF tr_idx
        h_tr = build_gate_features(oof_p_gb[tr_idx], oof_p_moe[tr_idx], oof_w_moe[tr_idx], z_tr_p)
        h_va = build_gate_features(oof_p_gb[val_idx], oof_p_moe[val_idx], oof_w_moe[val_idx], z_va_p)
        h_te = build_gate_features(p_gb_te, te_p_moe_mean, te_w_moe_mean, z_te_p)

        y_bin_tr = (y_tv[tr_idx] != 0).astype(np.float32)
        # Preserve Rice: penalize false Rice->NonRice flips (weight true Rice predicted by GB)
        sw_tr = np.where((y_tv[tr_idx] == 0) & (oof_p_gb[tr_idx].argmax(1) == 0), 2.5, 1.0)
        gate_model, gate_scaler = train_gate_mlp(h_tr, y_bin_tr, sw_tr, epochs=80, lr=1e-3)

        g_tr = predict_gate(gate_model, gate_scaler, h_tr)
        g_va = predict_gate(gate_model, gate_scaler, h_va)
        g_te = predict_gate(gate_model, gate_scaler, h_te)

        # Evaluate A3 (tau_gate = 0.65 for Rice-preserving correction)
        p_nr_va = 0.5 * oof_p_gb[val_idx] + 0.5 * oof_p_moe[val_idx]
        p_nr_te = 0.5 * p_gb_te + 0.5 * te_p_moe_mean

        pred_a3_va = rprs_predict(oof_p_gb[val_idx], g_va, tau_gate=0.65, p_nr_source=p_nr_va)
        pred_a3_te = rprs_predict(p_gb_te, g_te, tau_gate=0.65, p_nr_source=p_nr_te)
        a3_val.append(compute_all_metrics(y_tv[val_idx], pred_a3_va))
        a3_te.append(compute_all_metrics(y_te, pred_a3_te))
        a3_rec.append(class_recalls(y_te, pred_a3_te))

        # A4: Probability Calibration (compare Temp Scaling, Isotonic, Platt strictly on OOF)
        # Blend GB + A2 probs (more Rice-preserving than raw MoE)
        p_blend_tr = 0.75 * oof_p_gb[tr_idx] + 0.25 * oof_p_a2[tr_idx]
        p_blend_va = 0.75 * oof_p_gb[val_idx] + 0.25 * oof_p_a2[val_idx]
        p_blend_te = 0.75 * p_gb_te + 0.25 * p_a2_te

        T_opt = fit_temperature(p_blend_tr, y_tv[tr_idx])
        iso_cals = fit_ovr_isotonic(p_blend_tr, y_tv[tr_idx])
        platt_cals = fit_ovr_platt(p_blend_tr, y_tv[tr_idx])

        cal_candidates = {
            "Temperature": (apply_temperature(p_blend_tr, T_opt), apply_temperature(p_blend_va, T_opt), apply_temperature(p_blend_te, T_opt)),
            "Isotonic": (apply_ovr_isotonic(p_blend_tr, iso_cals), apply_ovr_isotonic(p_blend_va, iso_cals), apply_ovr_isotonic(p_blend_te, iso_cals)),
            "Platt": (apply_ovr_platt(p_blend_tr, platt_cals), apply_ovr_platt(p_blend_va, platt_cals), apply_ovr_platt(p_blend_te, platt_cals)),
        }
        best_cal_name = max(cal_candidates.keys(), key=lambda k: compute_all_metrics(y_tv[tr_idx], cal_candidates[k][0].argmax(1))["f1_4class"])
        chosen_calibrators.append(best_cal_name)

        p_cal_tr, p_cal_va, p_cal_te = cal_candidates[best_cal_name]
        pred_a4_va = rprs_margin_predict(p_cal_va, g_va, tau_margin=0.0, tau_gate=0.50)
        pred_a4_te = rprs_margin_predict(p_cal_te, g_te, tau_margin=0.0, tau_gate=0.50)
        a4_val.append(compute_all_metrics(y_tv[val_idx], pred_a4_va))
        a4_te.append(compute_all_metrics(y_te, pred_a4_te))
        a4_rec.append(class_recalls(y_te, pred_a4_te))

        # A5: Threshold search tau in [-0.30, 0.30] step 0.01 strictly on OOF tr_idx
        best_tau, best_score = 0.0, -1.0
        best_tau_feasible, best_score_feasible = None, -1.0
        for tau in np.round(np.arange(-0.30, 0.301, 0.01), 2):
            pr = rprs_margin_predict(p_cal_tr, g_tr, tau_margin=tau, tau_gate=0.50)
            m = compute_all_metrics(y_tv[tr_idx], pr)
            rec_r = class_recalls(y_tv[tr_idx], pr)[0]
            if m["acc_non_padi_3class"] >= 66.98 and rec_r >= 94.5 and m["acc_4class"] > best_score_feasible:
                best_score_feasible = m["acc_4class"]
                best_tau_feasible = tau
            if m["acc_non_padi_3class"] >= 66.98 and m["acc_4class"] > best_score:
                best_score = m["acc_4class"]
                best_tau = tau
        final_tau = best_tau_feasible if best_tau_feasible is not None else best_tau
        chosen_taus.append(float(final_tau))

        pred_a5_va = rprs_margin_predict(p_cal_va, g_va, tau_margin=final_tau, tau_gate=0.50)
        pred_a5_te = rprs_margin_predict(p_cal_te, g_te, tau_margin=final_tau, tau_gate=0.50)
        a5_val.append(compute_all_metrics(y_tv[val_idx], pred_a5_va))
        a5_te.append(compute_all_metrics(y_te, pred_a5_te))
        a5_rec.append(class_recalls(y_te, pred_a5_te))

    print("\n=== SEQUENTIAL ABLATION SUMMARY (5-Fold Spatial CV Fold-Mean, Combined n=5,138, Test n=634) ===")
    record("GB", "Gradient Boosting (161 Raw Baseline)", gb_val, gb_te, gb_rec)
    record("A1", "Baseline Option A1 (depth=5)", a1_val, a1_te, a1_rec)
    record("A2", "Ablation: Remove P_MoE_Rice (184d)", a2_val, a2_te, a2_rec)
    record("A3", "RPRS (Learned Correction Gate)", a3_val, a3_te, a3_rec)
    record("A4", f"RPRS + Calibration ({chosen_calibrators[0]})", a4_val, a4_te, a4_rec)
    record("A5", f"RPRS + Cal + Threshold (taus={chosen_taus})", a5_val, a5_te, a5_rec)

    out_csv = os.path.join(OUT_DIR, "rprs_ablation_results.csv")
    pd.DataFrame(results).to_csv(out_csv, index=False)
    print("\nSaved results to:", out_csv)


if __name__ == "__main__":
    main()
