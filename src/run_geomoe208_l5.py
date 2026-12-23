import os
import sys
import copy
import joblib
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import StratifiedGroupKFold, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, cohen_kappa_score, precision_recall_fscore_support

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
SRC_DIR = os.path.join(ROOT_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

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

GB_DIR = os.path.join(ROOT_DIR, "experimental", "l5_pheno_adaptive_fusion")
OUT_DIR = os.path.join(ROOT_DIR, "experimental", "geomoe208_l5")
os.makedirs(OUT_DIR, exist_ok=True)


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_l5_fold(p_gb_tr, p_moe_tr, w_moe_tr, y_tr, groups_tr, beta=0.5):
    seed_everything(42)
    sgkf_in = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=42)
    fit_sub, es_sub = next(sgkf_in.split(p_gb_tr, y_tr, groups=groups_tr))

    pgb_f = torch.tensor(p_gb_tr[fit_sub], dtype=torch.float32)
    pmoe_f = torch.tensor(p_moe_tr[fit_sub], dtype=torch.float32)
    wmoe_f = torch.tensor(w_moe_tr[fit_sub], dtype=torch.float32)
    y_f = torch.tensor(y_tr[fit_sub], dtype=torch.long)

    pgb_v = torch.tensor(p_gb_tr[es_sub], dtype=torch.float32)
    pmoe_v = torch.tensor(p_moe_tr[es_sub], dtype=torch.float32)
    wmoe_v = torch.tensor(w_moe_tr[es_sub], dtype=torch.float32)
    y_v = torch.tensor(y_tr[es_sub], dtype=torch.long)

    model = SampleClassAdaptiveFusion(16, 4, 0.10)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best_loss, best_state, no_imp = float("inf"), copy.deepcopy(model.state_dict()), 0

    for _ in range(200):
        model.train()
        opt.zero_grad()
        p_out, lam = model(pgb_f, pmoe_f, wmoe_f)
        loss = -torch.log(torch.gather(p_out, 1, y_f[:, None]).clamp(min=1e-7)).mean() + beta * ((lam - 0.10) ** 2).mean()
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            pv, _ = model(pgb_v, pmoe_v, wmoe_v)
            vl = float(-torch.log(torch.gather(pv, 1, y_v[:, None]).clamp(min=1e-7)).mean())
        if vl < best_loss - 1e-5:
            best_loss = vl
            best_state = copy.deepcopy(model.state_dict())
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= 25:
                break

    model.load_state_dict(best_state)
    model.eval()
    return model


def main():
    seed_everything(42)
    device = torch.device("cpu")

    df_clean = clean_dataset(pd.read_csv(os.path.join(ROOT_DIR, "Data", "Sample komoditas lengkap tanpa interpolasi.csv")))
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    _, te_idx = next(gss.split(df_clean, df_clean["label"], groups=df_clean["id"]))
    df_test = df_clean.iloc[te_idx].copy().reset_index(drop=True)
    test_tiles = set(df_test["id"])

    df_raw = clean_dataset(pd.read_csv(os.path.join(ROOT_DIR, "Data", "sample point komoditas_raw.csv")))
    df_tv = temporal_interpolate_dataframe(df_raw[~df_raw["id"].isin(test_tiles)].copy().reset_index(drop=True))
    y_tv, groups_tv, y_te = df_tv["label"].values, df_tv["id"].values, df_test["label"].values

    X_tv_ph, _ = extract_phenology_features(df_tv)
    X_te_ph, _ = extract_phenology_features(df_test)

    med = df_tv[FEAT_COLS_161].median()
    X_tv_208 = np.hstack([df_tv[FEAT_COLS_161].fillna(med).values.astype(np.float32), X_tv_ph])
    X_te_208 = np.hstack([df_test[FEAT_COLS_161].fillna(med).values.astype(np.float32), X_te_ph])

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    cv_folds = list(sgkf.split(df_tv, y_tv, groups=groups_tv))

    ds_tv = CommodityDataset(df_tv, is_training=True)
    ds_te = CommodityDataset(df_test, is_training=False, stats=ds_tv.stats)

    n_tv = len(df_tv)
    oof_p_moe208 = np.zeros((n_tv, 4), dtype=np.float32)
    oof_w_moe208 = np.zeros((n_tv, 4), dtype=np.float32)
    te_p_moe_folds, te_w_moe_folds = [], []
    moe_va_l, moe_te_l, moe_rec = [], [], []

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    epochs, patience, balance_weight = 60, 18, 0.01

    for f_i, (tr_idx, val_idx) in enumerate(cv_folds, 1):
        scaler = StandardScaler()
        ph_tv_s = np.zeros_like(X_tv_ph, dtype=np.float32)
        ph_tv_s[tr_idx] = scaler.fit_transform(X_tv_ph[tr_idx])
        ph_tv_s[val_idx] = scaler.transform(X_tv_ph[val_idx])
        ph_te_s = scaler.transform(X_te_ph).astype(np.float32)

        tr_loader = DataLoader(Subset(ds_tv, tr_idx), batch_size=32, shuffle=True)
        val_loader = DataLoader(Subset(ds_tv, val_idx), batch_size=64, shuffle=False)
        test_loader = DataLoader(ds_te, batch_size=64, shuffle=False)

        # Map original indices for x_phys lookup
        model = CompactGeoMoE208Model(num_classes=4, pheno_dim=X_tv_ph.shape[1], num_experts=4, top_k=2).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        es = EarlyStoppingState(patience=patience)

        # Build index-aware tensors for fast training
        ph_tv_t = torch.tensor(ph_tv_s, dtype=torch.float32)
        ph_te_t = torch.tensor(ph_te_s, dtype=torch.float32)

        def get_phys(indices):
            return ph_tv_t[indices]

        for epoch in range(1, epochs + 1):
            model.train()
            perm = np.random.permutation(tr_idx)
            for s in range(0, len(perm), 32):
                idx_b = perm[s:s + 32]
                batch_items = [ds_tv[int(j)] for j in idx_b]
                x_opt = torch.stack([b["x_optical"] for b in batch_items])
                x_sar = torch.stack([b["x_sar"] for b in batch_items])
                x_tmp = torch.stack([b["x_temp"] for b in batch_items])
                coords = torch.stack([b["coords"] for b in batch_items])
                topo = torch.stack([b["topo"] for b in batch_items])
                chirps = torch.stack([b["chirps"] for b in batch_items])
                oq = torch.stack([b["optical_quality"] for b in batch_items])
                yb = torch.stack([b["label"] for b in batch_items])

                opt.zero_grad()
                out = model(x_opt, x_sar, x_tmp, coords, topo, chirps, ph_tv_t[idx_b], oq)
                loss = criterion(out["logits"], yb) + balance_weight * out["balance_loss"]
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                opt.step()
            sched.step()

            model.eval()
            vp, vt = [], []
            with torch.no_grad():
                for s in range(0, len(val_idx), 64):
                    idx_b = val_idx[s:s + 64]
                    batch_items = [ds_tv[int(j)] for j in idx_b]
                    out = model(
                        torch.stack([b["x_optical"] for b in batch_items]),
                        torch.stack([b["x_sar"] for b in batch_items]),
                        torch.stack([b["x_temp"] for b in batch_items]),
                        torch.stack([b["coords"] for b in batch_items]),
                        torch.stack([b["topo"] for b in batch_items]),
                        torch.stack([b["chirps"] for b in batch_items]),
                        ph_tv_t[idx_b],
                        torch.stack([b["optical_quality"] for b in batch_items]),
                    )
                    vp.extend(out["preds"].numpy())
                    vt.extend([int(b["label"]) for b in batch_items])
            es.step(f1_score(vt, vp, average="macro", zero_division=0), model)
            if es.stop:
                break

        model.load_state_dict(es.best_state)
        model.eval()
        torch.save(es.best_state, os.path.join(OUT_DIR, f"CompactGeoMoE208_fold{f_i}.pth"))

        def eval_indices(dataset, indices, phys_tensor):
            probs, ws = [], []
            with torch.no_grad():
                for s in range(0, len(indices), 64):
                    idx_b = indices[s:s + 64]
                    batch_items = [dataset[int(j)] for j in idx_b]
                    out = model(
                        torch.stack([b["x_optical"] for b in batch_items]),
                        torch.stack([b["x_sar"] for b in batch_items]),
                        torch.stack([b["x_temp"] for b in batch_items]),
                        torch.stack([b["coords"] for b in batch_items]),
                        torch.stack([b["topo"] for b in batch_items]),
                        torch.stack([b["chirps"] for b in batch_items]),
                        phys_tensor[idx_b],
                        torch.stack([b["optical_quality"] for b in batch_items]),
                    )
                    probs.append(torch.softmax(out["logits"], dim=-1).numpy())
                    ws.append(out["expert_weights"].numpy())
            return np.vstack(probs), np.vstack(ws)

        p_va, w_va = eval_indices(ds_tv, val_idx, ph_tv_t)
        p_te, w_te = eval_indices(ds_te, np.arange(len(ds_te)), ph_te_t)
        oof_p_moe208[val_idx] = p_va
        oof_w_moe208[val_idx] = w_va
        te_p_moe_folds.append(p_te)
        te_w_moe_folds.append(w_te)

        moe_va_l.append(compute_all_metrics(y_tv[val_idx], p_va.argmax(1)))
        moe_te_l.append(compute_all_metrics(y_te, p_te.argmax(1)))
        moe_rec.append(precision_recall_fscore_support(y_te, p_te.argmax(1), labels=[0,1,2,3], zero_division=0)[1] * 100)
        print(f"  [CompactGeoMoE_208] Fold {f_i}/5: Val4C={moe_va_l[-1]['acc_4class']:.2f}%, Test4C={moe_te_l[-1]['acc_4class']:.2f}%", flush=True)

    # Load saved GB_208 models and run L5 fusion with CompactGeoMoE_208
    oof_p_gb208 = np.zeros((n_tv, 4), dtype=np.float32)
    te_p_gb208 = []
    for f_i, (_, val_idx) in enumerate(cv_folds, 1):
        clf = joblib.load(os.path.join(GB_DIR, f"gb_208_fold{f_i}.joblib"))
        oof_p_gb208[val_idx] = clf.predict_proba(X_tv_208[val_idx])
        te_p_gb208.append(clf.predict_proba(X_te_208))

    te_p_moe_mean = np.mean(te_p_moe_folds, axis=0)
    te_w_moe_mean = np.mean(te_w_moe_folds, axis=0)
    l5_va_l, l5_te_l, l5_rec, l5_kap = [], [], [], []
    for f_i, (tr_idx, val_idx) in enumerate(cv_folds):
        fus = train_l5_fold(oof_p_gb208[tr_idx], oof_p_moe208[tr_idx], oof_w_moe208[tr_idx], y_tv[tr_idx], groups_tv[tr_idx])
        with torch.no_grad():
            p_va, _ = fus(torch.tensor(oof_p_gb208[val_idx], dtype=torch.float32), torch.tensor(oof_p_moe208[val_idx], dtype=torch.float32), torch.tensor(oof_w_moe208[val_idx], dtype=torch.float32))
            p_te, _ = fus(torch.tensor(te_p_gb208[f_i], dtype=torch.float32), torch.tensor(te_p_moe_mean, dtype=torch.float32), torch.tensor(te_w_moe_mean, dtype=torch.float32))
        pr_va = p_va.numpy().argmax(1)
        pr_te = p_te.numpy().argmax(1)
        l5_va_l.append(compute_all_metrics(y_tv[val_idx], pr_va))
        l5_te_l.append(compute_all_metrics(y_te, pr_te))
        l5_rec.append(precision_recall_fscore_support(y_te, pr_te, labels=[0,1,2,3], zero_division=0)[1] * 100)
        l5_kap.append(cohen_kappa_score(y_te, pr_te))

    rows = []
    for name, va_l, te_l, rc_l, kap_l in [
        ("CompactGeoMoE_208_Standalone", moe_va_l, moe_te_l, moe_rec, [0.0]*5),
        ("L5_PhenoGB_MoE208", l5_va_l, l5_te_l, l5_rec, l5_kap),
    ]:
        rm = np.mean(rc_l, axis=0)
        row = {
            "model": name,
            "val_4c": float(np.mean([x["acc_4class"] for x in va_l])),
            "test_4c": float(np.mean([x["acc_4class"] for x in te_l])),
            "non_rice_3c": float(np.mean([x["acc_non_padi_3class"] for x in te_l])),
            "macro_f1": float(np.mean([x["f1_4class"] for x in te_l])),
            "kappa": float(np.mean(kap_l)),
            "rice_recall": rm[0], "maize_recall": rm[1], "sugar_recall": rm[2], "other_recall": rm[3],
        }
        rows.append(row)
        print(f"[{name:28s}] Val4C={row['val_4c']:.2f}% | Test4C={row['test_4c']:.2f}% | NR3C={row['non_rice_3c']:.2f}% | F1={row['macro_f1']:.4f} | R={rm[0]:.1f}% M={rm[1]:.1f}% S={rm[2]:.1f}% O={rm[3]:.1f}%", flush=True)

    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "geomoe208_l5_results.csv"), index=False)


if __name__ == "__main__":
    main()
