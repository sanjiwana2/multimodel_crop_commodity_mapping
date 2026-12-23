import os
import sys
import copy
import joblib
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedGroupKFold, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import f1_score, cohen_kappa_score, precision_recall_fscore_support

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
SRC_DIR = os.path.join(ROOT_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

OUT_DIR = os.path.join(ROOT_DIR, "experimental", "tabpfn_exp")
os.makedirs(OUT_DIR, exist_ok=True)

from data_utils import clean_dataset
from dataset import CommodityDataset
from src.run_controlled_benchmark_161 import (
    FEAT_COLS_161,
    compute_all_metrics,
    temporal_interpolate_dataframe,
    EarlyStoppingState,
)
from src.phenology_features import extract_phenology_features
from models.compact_geomoe_208 import CompactGeoMoE208Model
from models.adaptive_fusion import SampleClassAdaptiveFusion


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class ThreeWaySampleClassFusion(nn.Module):
    """L6 3-Way: Sample-and-class adaptive simplex weights over [GB-208, MM-GeoMoE-208, TabPFN v3.5]."""

    def __init__(self, num_classes: int = 4):
        super().__init__()
        # 28-D input: P_gb(4) + P_moe(4) + P_tab(4) + W_moe(4) + 3 pairwise |diffs|(12)
        self.mlp = nn.Sequential(
            nn.Linear(28, 48),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(48, 24),
            nn.ReLU(),
            nn.Linear(24, num_classes * 3),
        )
        # Initialize bias toward [0.45 GB, 0.10 MoE, 0.45 TabPFN]
        init_b = torch.tensor([0.0, -1.5, 0.0] * num_classes, dtype=torch.float32)
        with torch.no_grad():
            self.mlp[-1].bias.copy_(init_b)

    def forward(self, p_gb, p_moe, p_tab, w_moe):
        h = torch.cat([
            p_gb, p_moe, p_tab, w_moe,
            torch.abs(p_gb - p_moe),
            torch.abs(p_gb - p_tab),
            torch.abs(p_tab - p_moe),
        ], dim=-1)
        logits = self.mlp(h).view(-1, 4, 3)
        weights = torch.softmax(logits, dim=-1)  # (B, 4, 3) -> [GB, MoE, TabPFN]
        stacked = torch.stack([p_gb, p_moe, p_tab], dim=-1)  # (B, 4, 3)
        q = (weights * stacked).sum(dim=-1)
        p_final = q / (q.sum(dim=1, keepdim=True) + 1e-8)
        return p_final, weights


def train_2way_fold(p1_tr, p2_tr, w2_tr, y_tr, groups_tr, beta=0.5):
    seed_everything(42)
    sgkf_in = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=42)
    fit_sub, es_sub = next(sgkf_in.split(p1_tr, y_tr, groups=groups_tr))

    p1_f, p2_f, w2_f = map(lambda a: torch.tensor(a[fit_sub], dtype=torch.float32), (p1_tr, p2_tr, w2_tr))
    y_f = torch.tensor(y_tr[fit_sub], dtype=torch.long)
    p1_v, p2_v, w2_v = map(lambda a: torch.tensor(a[es_sub], dtype=torch.float32), (p1_tr, p2_tr, w2_tr))
    y_v = torch.tensor(y_tr[es_sub], dtype=torch.long)

    model = SampleClassAdaptiveFusion(16, 4, 0.10)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best_loss, best_state, no_imp = float("inf"), copy.deepcopy(model.state_dict()), 0

    for _ in range(200):
        model.train()
        opt.zero_grad()
        p_out, lam = model(p1_f, p2_f, w2_f)
        loss = -torch.log(torch.gather(p_out, 1, y_f[:, None]).clamp(min=1e-7)).mean() + beta * ((lam - 0.10) ** 2).mean()
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            pv, _ = model(p1_v, p2_v, w2_v)
            vl = float(-torch.log(torch.gather(pv, 1, y_v[:, None]).clamp(min=1e-7)).mean())
        if vl < best_loss - 1e-5:
            best_loss, best_state, no_imp = vl, copy.deepcopy(model.state_dict()), 0
        else:
            no_imp += 1
            if no_imp >= 25:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model


def train_3way_fold(pgb_tr, pmoe_tr, ptab_tr, wmoe_tr, y_tr, groups_tr, beta=0.5):
    seed_everything(42)
    sgkf_in = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=42)
    fit_sub, es_sub = next(sgkf_in.split(pgb_tr, y_tr, groups=groups_tr))

    pgb_f, pmoe_f, ptab_f, w_f = map(lambda a: torch.tensor(a[fit_sub], dtype=torch.float32), (pgb_tr, pmoe_tr, ptab_tr, wmoe_tr))
    y_f = torch.tensor(y_tr[fit_sub], dtype=torch.long)
    pgb_v, pmoe_v, ptab_v, w_v = map(lambda a: torch.tensor(a[es_sub], dtype=torch.float32), (pgb_tr, pmoe_tr, ptab_tr, wmoe_tr))
    y_v = torch.tensor(y_tr[es_sub], dtype=torch.long)

    prior = torch.tensor([0.45, 0.10, 0.45], dtype=torch.float32).view(1, 1, 3)
    model = ThreeWaySampleClassFusion(4)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best_loss, best_state, no_imp = float("inf"), copy.deepcopy(model.state_dict()), 0

    for _ in range(200):
        model.train()
        opt.zero_grad()
        p_out, wts = model(pgb_f, pmoe_f, ptab_f, w_f)
        loss = -torch.log(torch.gather(p_out, 1, y_f[:, None]).clamp(min=1e-7)).mean() + beta * ((wts - prior) ** 2).mean()
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            pv, _ = model(pgb_v, pmoe_v, ptab_v, w_v)
            vl = float(-torch.log(torch.gather(pv, 1, y_v[:, None]).clamp(min=1e-7)).mean())
        if vl < best_loss - 1e-5:
            best_loss, best_state, no_imp = vl, copy.deepcopy(model.state_dict()), 0
        else:
            no_imp += 1
            if no_imp >= 25:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model


def get_clean_gb_and_moe208(df_clean_tv, df_test, device):
    cache_path = os.path.join(OUT_DIR, "clean_gb_moe208_preds.npz")
    if os.path.exists(cache_path):
        d = np.load(cache_path)
        return d["oof_gb"], d["te_gb_folds"], d["oof_moe"], d["oof_w"], d["te_moe_folds"], d["te_w_folds"]

    y_tv, groups_tv = df_clean_tv["label"].values, df_clean_tv["id"].values
    med = df_clean_tv[FEAT_COLS_161].median()
    X_tv_161 = df_clean_tv[FEAT_COLS_161].fillna(med).values.astype(np.float32)
    X_te_161 = df_test[FEAT_COLS_161].fillna(med).values.astype(np.float32)
    X_tv_ph, _ = extract_phenology_features(df_clean_tv)
    X_te_ph, _ = extract_phenology_features(df_test)
    X_tv_208 = np.hstack([X_tv_161, X_tv_ph])
    X_te_208 = np.hstack([X_te_161, X_te_ph])

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    cv_folds = list(sgkf.split(df_clean_tv, y_tv, groups=groups_tv))

    ds_tv = CommodityDataset(df_clean_tv, is_training=True)
    ds_te = CommodityDataset(df_test, is_training=False, stats=ds_tv.stats)

    oof_gb = np.zeros((len(y_tv), 4), dtype=np.float32)
    oof_moe = np.zeros((len(y_tv), 4), dtype=np.float32)
    oof_w = np.zeros((len(y_tv), 4), dtype=np.float32)
    te_gb_folds, te_moe_folds, te_w_folds = [], [], []

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    for f_i, (tr_idx, val_idx) in enumerate(cv_folds, 1):
        clf = GradientBoostingClassifier(n_estimators=400, learning_rate=0.05, max_depth=5, subsample=0.8, random_state=42)
        clf.fit(X_tv_208[tr_idx], y_tv[tr_idx])
        oof_gb[val_idx] = clf.predict_proba(X_tv_208[val_idx])
        te_gb_folds.append(clf.predict_proba(X_te_208))

        scaler = StandardScaler()
        ph_tv_s = np.zeros_like(X_tv_ph, dtype=np.float32)
        ph_tv_s[tr_idx] = scaler.fit_transform(X_tv_ph[tr_idx])
        ph_tv_s[val_idx] = scaler.transform(X_tv_ph[val_idx])
        ph_te_s = scaler.transform(X_te_ph).astype(np.float32)
        ph_tv_t = torch.tensor(ph_tv_s, dtype=torch.float32, device=device)
        ph_te_t = torch.tensor(ph_te_s, dtype=torch.float32, device=device)

        model = CompactGeoMoE208Model(num_classes=4, pheno_dim=X_tv_ph.shape[1], num_experts=4, top_k=2).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=60)
        es = EarlyStoppingState(patience=18)

        for _ in range(60):
            model.train()
            perm = np.random.permutation(tr_idx)
            for s in range(0, len(perm), 32):
                idx_b = perm[s:s + 32]
                items = [ds_tv[int(j)] for j in idx_b]
                opt.zero_grad()
                out = model(
                    torch.stack([b["x_optical"] for b in items]).to(device),
                    torch.stack([b["x_sar"] for b in items]).to(device),
                    torch.stack([b["x_temp"] for b in items]).to(device),
                    torch.stack([b["coords"] for b in items]).to(device),
                    torch.stack([b["topo"] for b in items]).to(device),
                    torch.stack([b["chirps"] for b in items]).to(device),
                    ph_tv_t[idx_b],
                    torch.stack([b["optical_quality"] for b in items]).to(device),
                )
                loss = criterion(out["logits"], torch.stack([b["label"] for b in items]).to(device)) + 0.01 * out["balance_loss"]
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                opt.step()
            sched.step()

            model.eval()
            vp, vt = [], []
            with torch.no_grad():
                for s in range(0, len(val_idx), 64):
                    idx_b = val_idx[s:s + 64]
                    items = [ds_tv[int(j)] for j in idx_b]
                    out = model(
                        torch.stack([b["x_optical"] for b in items]).to(device),
                        torch.stack([b["x_sar"] for b in items]).to(device),
                        torch.stack([b["x_temp"] for b in items]).to(device),
                        torch.stack([b["coords"] for b in items]).to(device),
                        torch.stack([b["topo"] for b in items]).to(device),
                        torch.stack([b["chirps"] for b in items]).to(device),
                        ph_tv_t[idx_b],
                        torch.stack([b["optical_quality"] for b in items]).to(device),
                    )
                    vp.extend(out["preds"].cpu().numpy())
                    vt.extend([int(b["label"]) for b in items])
            es.step(f1_score(vt, vp, average="macro", zero_division=0), model)
            if es.stop:
                break

        model.load_state_dict(es.best_state)
        model.eval()

        def eval_idx(ds, indices, ph_t):
            probs, ws = [], []
            with torch.no_grad():
                for s in range(0, len(indices), 64):
                    idx_b = indices[s:s + 64]
                    items = [ds[int(j)] for j in idx_b]
                    out = model(
                        torch.stack([b["x_optical"] for b in items]).to(device),
                        torch.stack([b["x_sar"] for b in items]).to(device),
                        torch.stack([b["x_temp"] for b in items]).to(device),
                        torch.stack([b["coords"] for b in items]).to(device),
                        torch.stack([b["topo"] for b in items]).to(device),
                        torch.stack([b["chirps"] for b in items]).to(device),
                        ph_t[idx_b],
                        torch.stack([b["optical_quality"] for b in items]).to(device),
                    )
                    probs.append(torch.softmax(out["logits"], dim=-1).cpu().numpy())
                    ws.append(out["expert_weights"].cpu().numpy())
            return np.vstack(probs), np.vstack(ws)

        p_va, w_va = eval_idx(ds_tv, val_idx, ph_tv_t)
        p_te, w_te = eval_idx(ds_te, np.arange(len(ds_te)), ph_te_t)
        oof_moe[val_idx] = p_va
        oof_w[val_idx] = w_va
        te_moe_folds.append(p_te)
        te_w_folds.append(w_te)
        print(f"  [Clean Base] Fold {f_i}/5 ready.", flush=True)

    np.savez(cache_path, oof_gb=oof_gb, te_gb_folds=np.array(te_gb_folds), oof_moe=oof_moe, oof_w=oof_w, te_moe_folds=np.array(te_moe_folds), te_w_folds=np.array(te_w_folds))
    return oof_gb, np.array(te_gb_folds), oof_moe, oof_w, np.array(te_moe_folds), np.array(te_w_folds)


def get_combined_gb_and_moe208(df_comb_tv, df_test, device):
    y_tv, groups_tv = df_comb_tv["label"].values, df_comb_tv["id"].values
    med = df_comb_tv[FEAT_COLS_161].median()
    X_tv_161 = df_comb_tv[FEAT_COLS_161].fillna(med).values.astype(np.float32)
    X_te_161 = df_test[FEAT_COLS_161].fillna(med).values.astype(np.float32)
    X_tv_ph, _ = extract_phenology_features(df_comb_tv)
    X_te_ph, _ = extract_phenology_features(df_test)
    X_tv_208 = np.hstack([X_tv_161, X_tv_ph])
    X_te_208 = np.hstack([X_te_161, X_te_ph])

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    cv_folds = list(sgkf.split(df_comb_tv, y_tv, groups=groups_tv))

    ds_tv = CommodityDataset(df_comb_tv, is_training=True)
    ds_te = CommodityDataset(df_test, is_training=False, stats=ds_tv.stats)

    GB_DIR = os.path.join(ROOT_DIR, "experimental", "l5_pheno_adaptive_fusion")
    MOE_DIR = os.path.join(ROOT_DIR, "experimental", "geomoe208_l5")

    oof_gb = np.zeros((len(y_tv), 4), dtype=np.float32)
    oof_moe = np.zeros((len(y_tv), 4), dtype=np.float32)
    oof_w = np.zeros((len(y_tv), 4), dtype=np.float32)
    te_gb_folds, te_moe_folds, te_w_folds = [], [], []

    for f_i, (tr_idx, val_idx) in enumerate(cv_folds, 1):
        clf = joblib.load(os.path.join(GB_DIR, f"gb_208_fold{f_i}.joblib"))
        oof_gb[val_idx] = clf.predict_proba(X_tv_208[val_idx])
        te_gb_folds.append(clf.predict_proba(X_te_208))

        scaler = StandardScaler()
        ph_tv_s = np.zeros_like(X_tv_ph, dtype=np.float32)
        ph_tv_s[tr_idx] = scaler.fit_transform(X_tv_ph[tr_idx])
        ph_tv_s[val_idx] = scaler.transform(X_tv_ph[val_idx])
        ph_te_s = scaler.transform(X_te_ph).astype(np.float32)
        ph_tv_t = torch.tensor(ph_tv_s, dtype=torch.float32, device=device)
        ph_te_t = torch.tensor(ph_te_s, dtype=torch.float32, device=device)

        model = CompactGeoMoE208Model(num_classes=4, pheno_dim=X_tv_ph.shape[1], num_experts=4, top_k=2).to(device)
        model.load_state_dict(torch.load(os.path.join(MOE_DIR, f"CompactGeoMoE208_fold{f_i}.pth"), map_location=device, weights_only=True))
        model.eval()

        def eval_idx(ds, indices, ph_t):
            probs, ws = [], []
            with torch.no_grad():
                for s in range(0, len(indices), 64):
                    idx_b = indices[s:s + 64]
                    items = [ds[int(j)] for j in idx_b]
                    out = model(
                        torch.stack([b["x_optical"] for b in items]).to(device),
                        torch.stack([b["x_sar"] for b in items]).to(device),
                        torch.stack([b["x_temp"] for b in items]).to(device),
                        torch.stack([b["coords"] for b in items]).to(device),
                        torch.stack([b["topo"] for b in items]).to(device),
                        torch.stack([b["chirps"] for b in items]).to(device),
                        ph_t[idx_b],
                        torch.stack([b["optical_quality"] for b in items]).to(device),
                    )
                    probs.append(torch.softmax(out["logits"], dim=-1).cpu().numpy())
                    ws.append(out["expert_weights"].cpu().numpy())
            return np.vstack(probs), np.vstack(ws)

        p_va, w_va = eval_idx(ds_tv, val_idx, ph_tv_t)
        p_te, w_te = eval_idx(ds_te, np.arange(len(ds_te)), ph_te_t)
        oof_moe[val_idx] = p_va
        oof_w[val_idx] = w_va
        te_moe_folds.append(p_te)
        te_w_folds.append(w_te)

    return oof_gb, np.array(te_gb_folds), oof_moe, oof_w, np.array(te_moe_folds), np.array(te_w_folds)


def eval_l6_suite(ds_name, y_tv, groups_tv, y_te, oof_gb, te_gb_folds, oof_moe, oof_w, te_moe_folds, te_w_folds):
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    cv_folds = list(sgkf.split(y_tv, y_tv, groups=groups_tv))
    rows = []

    for tab_tag in ["TabPFN_v3.5_161", "TabPFN_v3.5_208"]:
        td = np.load(os.path.join(OUT_DIR, f"{tab_tag}_{ds_name}_preds.npz"))
        oof_tab, te_tab_folds = td["oof_p"], td["te_p_folds"]

        # L6 2-Way: TabPFN + MM-GeoMoE-208
        va_2, te_2, rc_2, kp_2 = [], [], [], []
        # L6 3-Way: GB-208 + MM-GeoMoE-208 + TabPFN
        va_3, te_3, rc_3, kp_3 = [], [], [], []

        for f_i, (tr_idx, val_idx) in enumerate(cv_folds):
            # 2-Way
            m2 = train_2way_fold(oof_tab[tr_idx], oof_moe[tr_idx], oof_w[tr_idx], y_tv[tr_idx], groups_tv[tr_idx])
            with torch.no_grad():
                pva2, _ = m2(torch.tensor(oof_tab[val_idx], dtype=torch.float32), torch.tensor(oof_moe[val_idx], dtype=torch.float32), torch.tensor(oof_w[val_idx], dtype=torch.float32))
                pte2, _ = m2(torch.tensor(te_tab_folds[f_i], dtype=torch.float32), torch.tensor(te_moe_folds[f_i], dtype=torch.float32), torch.tensor(te_w_folds[f_i], dtype=torch.float32))
            va_2.append(compute_all_metrics(y_tv[val_idx], pva2.numpy().argmax(1)))
            te_2.append(compute_all_metrics(y_te, pte2.numpy().argmax(1)))
            rc_2.append(precision_recall_fscore_support(y_te, pte2.numpy().argmax(1), labels=[0,1,2,3], zero_division=0)[1] * 100)
            kp_2.append(cohen_kappa_score(y_te, pte2.numpy().argmax(1)))

            # 3-Way
            m3 = train_3way_fold(oof_gb[tr_idx], oof_moe[tr_idx], oof_tab[tr_idx], oof_w[tr_idx], y_tv[tr_idx], groups_tv[tr_idx])
            with torch.no_grad():
                pva3, _ = m3(torch.tensor(oof_gb[val_idx], dtype=torch.float32), torch.tensor(oof_moe[val_idx], dtype=torch.float32), torch.tensor(oof_tab[val_idx], dtype=torch.float32), torch.tensor(oof_w[val_idx], dtype=torch.float32))
                pte3, _ = m3(torch.tensor(te_gb_folds[f_i], dtype=torch.float32), torch.tensor(te_moe_folds[f_i], dtype=torch.float32), torch.tensor(te_tab_folds[f_i], dtype=torch.float32), torch.tensor(te_w_folds[f_i], dtype=torch.float32))
            va_3.append(compute_all_metrics(y_tv[val_idx], pva3.numpy().argmax(1)))
            te_3.append(compute_all_metrics(y_te, pte3.numpy().argmax(1)))
            rc_3.append(precision_recall_fscore_support(y_te, pte3.numpy().argmax(1), labels=[0,1,2,3], zero_division=0)[1] * 100)
            kp_3.append(cohen_kappa_score(y_te, pte3.numpy().argmax(1)))

        for label, va_l, te_l, rc_l, kp_l in [
            (f"L6_2Way ({tab_tag} + MoE208)", va_2, te_2, rc_2, kp_2),
            (f"L6_3Way (GB208 + MoE208 + {tab_tag})", va_3, te_3, rc_3, kp_3),
        ]:
            rm = np.mean(rc_l, axis=0)
            row = {
                "model": label,
                "dataset": ds_name,
                "val_4c": f"{np.mean([m['acc_4class'] for m in va_l]):.2f} ± {np.std([m['acc_4class'] for m in va_l]):.2f}",
                "test_4c": round(float(np.mean([m["acc_4class"] for m in te_l])), 2),
                "test_3c": round(float(np.mean([m["acc_3class_padi_jagung_others"] for m in te_l])), 2),
                "test_2c": round(float(np.mean([m["acc_2class_padi_others"] for m in te_l])), 2),
                "non_rice_3c": round(float(np.mean([m["acc_non_padi_3class"] for m in te_l])), 2),
                "macro_f1": round(float(np.mean([m["f1_4class"] for m in te_l])), 4),
                "kappa": round(float(np.mean(kp_l)), 4),
                "rice": round(float(rm[0]), 1),
                "maize": round(float(rm[1]), 1),
                "sugar": round(float(rm[2]), 1),
                "other": round(float(rm[3]), 1),
            }
            rows.append(row)
            print(f"  [{ds_name:8s} | {label:42s}] Test4C={row['test_4c']:.2f}% | NR3C={row['non_rice_3c']:.2f}% | F1={row['macro_f1']:.4f} | R={row['rice']}% M={row['maize']}% S={row['sugar']}% O={row['other']}%", flush=True)
    return rows


def main():
    seed_everything(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running L6 2-Way & 3-Way Fusion on {device}", flush=True)

    df_clean = clean_dataset(pd.read_csv(os.path.join(ROOT_DIR, "Data", "Sample komoditas lengkap tanpa interpolasi.csv")))
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    tr_c_idx, te_c_idx = next(gss.split(df_clean, df_clean["label"], groups=df_clean["id"]))
    df_clean_tv = df_clean.iloc[tr_c_idx].copy().reset_index(drop=True)
    df_test = df_clean.iloc[te_c_idx].copy().reset_index(drop=True)
    test_tiles = set(df_test["id"])

    df_raw = clean_dataset(pd.read_csv(os.path.join(ROOT_DIR, "Data", "sample point komoditas_raw.csv")))
    df_comb_tv = temporal_interpolate_dataframe(df_raw[~df_raw["id"].isin(test_tiles)].copy().reset_index(drop=True))

    y_te = df_test["label"].values
    all_rows = []

    print("\n--- CLEAN DATASET ---")
    c_gb, c_tgb, c_moe, c_w, c_tmoe, _ = get_clean_gb_and_moe208(df_clean_tv, df_test, device)
    all_rows.extend(eval_l6_suite("Clean", df_clean_tv["label"].values, df_clean_tv["id"].values, y_te, c_gb, c_tgb, c_moe, c_w, c_tmoe, _))

    print("\n--- COMBINED DATASET ---")
    m_gb, m_tgb, m_moe, m_w, m_tmoe, _ = get_combined_gb_and_moe208(df_comb_tv, df_test, device)
    all_rows.extend(eval_l6_suite("Combined", df_comb_tv["label"].values, df_comb_tv["id"].values, y_te, m_gb, m_tgb, m_moe, m_w, m_tmoe, _))

    out_csv = os.path.join(OUT_DIR, "l6_tabpfn_fusion_results.csv")
    pd.DataFrame(all_rows).to_csv(out_csv, index=False)
    print("\nSaved L6 results to:", out_csv, flush=True)


if __name__ == "__main__":
    main()
