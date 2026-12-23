import os
import sys
import gc
import time
import copy
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedGroupKFold, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import f1_score, cohen_kappa_score, precision_recall_fscore_support

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
SRC_DIR = os.path.join(ROOT_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

OUT_DIR = os.path.join(ROOT_DIR, "experimental", "tabpfn_exp")
os.makedirs(OUT_DIR, exist_ok=True)
os.environ["SKB_DATA_DIRECTORY"] = os.path.join(OUT_DIR, "skrub_cache")

from tabpfn import TabPFNClassifier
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

WEIGHT_PATH = os.path.join(ROOT_DIR, "TabFPN", "tabpfn-v3.5-20260909.safetensors")


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def cleanup_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def run_tabpfn_cv(tag, ds_name, X_tv, y_tv, groups_tv, X_te, device="cuda"):
    cache_path = os.path.join(OUT_DIR, f"{tag}_{ds_name}_preds.npz")
    if os.path.exists(cache_path):
        d = np.load(cache_path)
        print(f"  [Cached {tag} | {ds_name}]", flush=True)
        return d["oof_p"], d["te_p_folds"]

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    oof_p = np.zeros((len(y_tv), 4), dtype=np.float32)
    te_p_folds = []
    for f_i, (tr_idx, val_idx) in enumerate(sgkf.split(X_tv, y_tv, groups=groups_tv), 1):
        clf = TabPFNClassifier(
            model_path=WEIGHT_PATH,
            device=device,
            ignore_pretraining_limits=True,
            n_estimators=4,
            fit_mode="low_memory",
            memory_saving_mode=True,
            keep_cache_on_device=False,
            inference_precision="autocast",
            n_preprocessing_jobs=1,
            random_state=42,
        )
        clf.fit(X_tv[tr_idx], y_tv[tr_idx])
        oof_p[val_idx] = clf.predict_proba(X_tv[val_idx]).astype(np.float32)
        te_p_folds.append(clf.predict_proba(X_te).astype(np.float32))
        del clf
        cleanup_memory()
        time.sleep(0.5)
        print(f"    [{tag} | {ds_name}] Fold {f_i}/5 done", flush=True)

    te_p_folds = np.array(te_p_folds)
    np.savez(cache_path, oof_p=oof_p, te_p_folds=te_p_folds)
    return oof_p, te_p_folds


class ModalityAdaptiveGate(nn.Module):
    """3-Way sample-and-class adaptive fusion over [Optical, SAR, EnvSpatial] TabPFN probabilities."""

    def __init__(self, num_classes=4):
        super().__init__()
        # 24-D: P_opt(4), P_sar(4), P_env(4), |P_opt-P_sar|(4), |P_opt-P_env|(4), |P_sar-P_env|(4)
        self.mlp = nn.Sequential(
            nn.Linear(24, 48),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(48, 24),
            nn.ReLU(),
            nn.Linear(24, num_classes * 3),
        )
        # Initialize bias toward [0.50 Opt, 0.30 SAR, 0.20 Env]
        init_b = torch.tensor([0.5, 0.0, -0.4] * num_classes, dtype=torch.float32)
        with torch.no_grad():
            self.mlp[-1].bias.copy_(init_b)

    def forward(self, p_opt, p_sar, p_env):
        h = torch.cat([
            p_opt, p_sar, p_env,
            torch.abs(p_opt - p_sar),
            torch.abs(p_opt - p_env),
            torch.abs(p_sar - p_env),
        ], dim=-1)
        w = torch.softmax(self.mlp(h).view(-1, 4, 3), dim=-1)
        q = (w * torch.stack([p_opt, p_sar, p_env], dim=-1)).sum(dim=-1)
        return q / (q.sum(dim=1, keepdim=True) + 1e-8), w


def train_mod_gate(p1_tr, p2_tr, p3_tr, y_tr, groups_tr, beta=0.2):
    seed_everything(42)
    sgkf_in = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=42)
    fit_sub, es_sub = next(sgkf_in.split(p1_tr, y_tr, groups=groups_tr))

    f_t = [torch.tensor(a[fit_sub], dtype=torch.float32) for a in (p1_tr, p2_tr, p3_tr)]
    y_f = torch.tensor(y_tr[fit_sub], dtype=torch.long)
    v_t = [torch.tensor(a[es_sub], dtype=torch.float32) for a in (p1_tr, p2_tr, p3_tr)]
    y_v = torch.tensor(y_tr[es_sub], dtype=torch.long)

    model = ModalityAdaptiveGate(4)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best_loss, best_state, no_imp = float("inf"), copy.deepcopy(model.state_dict()), 0

    for _ in range(200):
        model.train()
        opt.zero_grad()
        p_out, w = model(*f_t)
        loss = -torch.log(torch.gather(p_out, 1, y_f[:, None]).clamp(min=1e-7)).mean() + beta * ((w - 1.0 / 3.0) ** 2).mean()
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            pv, _ = model(*v_t)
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


def get_moe208_latents(ds_name, df_tv, df_test, X_tv_ph, X_te_ph, device):
    cache_path = os.path.join(OUT_DIR, f"moe208_latents_{ds_name}.npz")
    if os.path.exists(cache_path):
        d = np.load(cache_path)
        return d["oof_z"], d["oof_p"], d["oof_w"], d["te_z_folds"], d["te_p_folds"], d["te_w_folds"]

    y_tv, groups_tv = df_tv["label"].values, df_tv["id"].values
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    cv_folds = list(sgkf.split(df_tv, y_tv, groups=groups_tv))

    ds_tv = CommodityDataset(df_tv, is_training=True)
    ds_te = CommodityDataset(df_test, is_training=False, stats=ds_tv.stats)

    # Pre-stack tensors for fast GPU batching
    tv_opt = torch.tensor(ds_tv.x_optical, dtype=torch.float32)
    tv_sar = torch.tensor(ds_tv.x_sar, dtype=torch.float32)
    tv_tmp = torch.tensor(ds_tv.x_temp, dtype=torch.float32)
    tv_crd = torch.tensor(ds_tv.coords, dtype=torch.float32)
    tv_top = torch.tensor(ds_tv.topo, dtype=torch.float32)
    tv_chp = torch.tensor(ds_tv.chirps, dtype=torch.float32)
    tv_oq = torch.tensor(ds_tv.optical_quality, dtype=torch.float32)
    tv_y = torch.tensor(ds_tv.labels, dtype=torch.long)

    te_opt = torch.tensor(ds_te.x_optical, dtype=torch.float32)
    te_sar = torch.tensor(ds_te.x_sar, dtype=torch.float32)
    te_tmp = torch.tensor(ds_te.x_temp, dtype=torch.float32)
    te_crd = torch.tensor(ds_te.coords, dtype=torch.float32)
    te_top = torch.tensor(ds_te.topo, dtype=torch.float32)
    te_chp = torch.tensor(ds_te.chirps, dtype=torch.float32)
    te_oq = torch.tensor(ds_te.optical_quality, dtype=torch.float32)

    oof_z = np.zeros((len(y_tv), 224), dtype=np.float32)
    oof_p = np.zeros((len(y_tv), 4), dtype=np.float32)
    oof_w = np.zeros((len(y_tv), 4), dtype=np.float32)
    te_z_folds, te_p_folds, te_w_folds = [], [], []

    MOE_DIR = os.path.join(ROOT_DIR, "experimental", "geomoe208_l5")
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    for f_i, (tr_idx, val_idx) in enumerate(cv_folds, 1):
        scaler = StandardScaler()
        ph_tv_s = np.zeros_like(X_tv_ph, dtype=np.float32)
        ph_tv_s[tr_idx] = scaler.fit_transform(X_tv_ph[tr_idx])
        ph_tv_s[val_idx] = scaler.transform(X_tv_ph[val_idx])
        ph_te_s = scaler.transform(X_te_ph).astype(np.float32)
        ph_tv_t = torch.tensor(ph_tv_s, dtype=torch.float32)
        ph_te_t = torch.tensor(ph_te_s, dtype=torch.float32)

        model = CompactGeoMoE208Model(num_classes=4, pheno_dim=X_tv_ph.shape[1], num_experts=4, top_k=2).to(device)
        ckpt = os.path.join(MOE_DIR, f"CompactGeoMoE208_fold{f_i}.pth")
        if ds_name == "Combined" and os.path.exists(ckpt):
            model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        else:
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=60)
            es = EarlyStoppingState(patience=18)
            for _ in range(60):
                model.train()
                perm = np.random.permutation(tr_idx)
                for s in range(0, len(perm), 32):
                    idx_b = perm[s:s + 32]
                    opt.zero_grad()
                    out = model(
                        tv_opt[idx_b].to(device), tv_sar[idx_b].to(device), tv_tmp[idx_b].to(device),
                        tv_crd[idx_b].to(device), tv_top[idx_b].to(device), tv_chp[idx_b].to(device),
                        ph_tv_t[idx_b].to(device), tv_oq[idx_b].to(device),
                    )
                    loss = criterion(out["logits"], tv_y[idx_b].to(device)) + 0.01 * out["balance_loss"]
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                    opt.step()
                sched.step()
                model.eval()
                vp = []
                with torch.no_grad():
                    for s in range(0, len(val_idx), 128):
                        idx_b = val_idx[s:s + 128]
                        out = model(
                            tv_opt[idx_b].to(device), tv_sar[idx_b].to(device), tv_tmp[idx_b].to(device),
                            tv_crd[idx_b].to(device), tv_top[idx_b].to(device), tv_chp[idx_b].to(device),
                            ph_tv_t[idx_b].to(device), tv_oq[idx_b].to(device),
                        )
                        vp.extend(out["preds"].cpu().numpy())
                es.step(f1_score(y_tv[val_idx], vp, average="macro", zero_division=0), model)
                if es.stop:
                    break
            model.load_state_dict(es.best_state)

        model.eval()
        def extract_batch(opt_t, sar_t, tmp_t, crd_t, top_t, chp_t, ph_t, oq_t, indices):
            zs, ps, ws = [], [], []
            with torch.no_grad():
                for s in range(0, len(indices), 128):
                    idx_b = indices[s:s + 128]
                    out = model(
                        opt_t[idx_b].to(device), sar_t[idx_b].to(device), tmp_t[idx_b].to(device),
                        crd_t[idx_b].to(device), top_t[idx_b].to(device), chp_t[idx_b].to(device),
                        ph_t[idx_b].to(device), oq_t[idx_b].to(device),
                    )
                    zs.append(out["z"].cpu().numpy())
                    ps.append(torch.softmax(out["logits"], dim=-1).cpu().numpy())
                    ws.append(out["expert_weights"].cpu().numpy())
            return np.vstack(zs), np.vstack(ps), np.vstack(ws)

        z_va, p_va, w_va = extract_batch(tv_opt, tv_sar, tv_tmp, tv_crd, tv_top, tv_chp, ph_tv_t, tv_oq, val_idx)
        z_te, p_te, w_te = extract_batch(te_opt, te_sar, te_tmp, te_crd, te_top, te_chp, ph_te_t, te_oq, np.arange(len(ds_te)))
        oof_z[val_idx], oof_p[val_idx], oof_w[val_idx] = z_va, p_va, w_va
        te_z_folds.append(z_te)
        te_p_folds.append(p_te)
        te_w_folds.append(w_te)
        del model
        cleanup_memory()
        print(f"  [MoE208 Latents | {ds_name}] Fold {f_i}/5 ready.", flush=True)

    te_z_folds, te_p_folds, te_w_folds = map(np.array, (te_z_folds, te_p_folds, te_w_folds))
    np.savez(cache_path, oof_z=oof_z, oof_p=oof_p, oof_w=oof_w, te_z_folds=te_z_folds, te_p_folds=te_p_folds, te_w_folds=te_w_folds)
    return oof_z, oof_p, oof_w, te_z_folds, te_p_folds, te_w_folds


def summarize_row(model_name, ds_name, va_l, te_l, rc_l, kp_l):
    rm = np.mean(rc_l, axis=0)
    row = {
        "model": model_name,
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
    print(f"  ==> [{ds_name:8s} | {model_name:34s}] Test4C={row['test_4c']:.2f}% | NR3C={row['non_rice_3c']:.2f}% | F1={row['macro_f1']:.4f} | R={row['rice']}% M={row['maize']}% S={row['sugar']}% O={row['other']}%", flush=True)
    return row


def run_dataset(ds_name, df_tv, df_test, device):
    y_tv, groups_tv, y_te = df_tv["label"].values, df_tv["id"].values, df_test["label"].values
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    cv_folds = list(sgkf.split(df_tv, y_tv, groups=groups_tv))

    med = df_tv[FEAT_COLS_161].median()
    X_tv_161 = df_tv[FEAT_COLS_161].fillna(med).values.astype(np.float32)
    X_te_161 = df_test[FEAT_COLS_161].fillna(med).values.astype(np.float32)
    X_tv_ph, ph_names = extract_phenology_features(df_tv)
    X_te_ph, _ = extract_phenology_features(df_test)
    X_tv_208 = np.hstack([X_tv_161, X_tv_ph])
    X_te_208 = np.hstack([X_te_161, X_te_ph])

    # Partition 47 phenology features by modality
    sar_ph_idx = [i for i, n in enumerate(ph_names) if n.startswith(("vv_", "vh_"))]
    env_ph_idx = [i for i, n in enumerate(ph_names) if n.startswith(("chirps_", "wet_"))]
    opt_ph_idx = [i for i in range(len(ph_names)) if i not in set(sar_ph_idx) | set(env_ph_idx)]

    X_tv_opt = np.hstack([X_tv_161[:, :120], X_tv_ph[:, opt_ph_idx]])
    X_te_opt = np.hstack([X_te_161[:, :120], X_te_ph[:, opt_ph_idx]])
    X_tv_sar = np.hstack([X_tv_161[:, 120:144], X_tv_ph[:, sar_ph_idx]])
    X_te_sar = np.hstack([X_te_161[:, 120:144], X_te_ph[:, sar_ph_idx]])
    X_tv_env = np.hstack([X_tv_161[:, 144:161], X_tv_ph[:, env_ph_idx]])
    X_te_env = np.hstack([X_te_161[:, 144:161], X_te_ph[:, env_ph_idx]])

    rows = []

    # --- OPTION 1: Modality-Split Multi-Modal TabPFN ---
    print(f"\n[{ds_name}] Option 1: Modality-Split TabPFN (Opt={X_tv_opt.shape[1]}, SAR={X_tv_sar.shape[1]}, Env={X_tv_env.shape[1]})", flush=True)
    oof_opt, te_opt = run_tabpfn_cv("TabPFN_Opt", ds_name, X_tv_opt, y_tv, groups_tv, X_te_opt, device=device)
    oof_sar, te_sar = run_tabpfn_cv("TabPFN_SAR", ds_name, X_tv_sar, y_tv, groups_tv, X_te_sar, device=device)
    oof_env, te_env = run_tabpfn_cv("TabPFN_Env", ds_name, X_tv_env, y_tv, groups_tv, X_te_env, device=device)

    for tag, oof_m, te_m in [("Opt1_Optical_TabPFN", oof_opt, te_opt), ("Opt1_SAR_TabPFN", oof_sar, te_sar), ("Opt1_Env_TabPFN", oof_env, te_env)]:
        va_l, te_l, rc_l, kp_l = [], [], [], []
        for f_i, (_, val_idx) in enumerate(cv_folds):
            va_l.append(compute_all_metrics(y_tv[val_idx], oof_m[val_idx].argmax(1)))
            pr_te = te_m[f_i].argmax(1)
            te_l.append(compute_all_metrics(y_te, pr_te))
            rc_l.append(precision_recall_fscore_support(y_te, pr_te, labels=[0,1,2,3], zero_division=0)[1] * 100)
            kp_l.append(cohen_kappa_score(y_te, pr_te))
        rows.append(summarize_row(tag, ds_name, va_l, te_l, rc_l, kp_l))

    # Option 1a: Adaptive Gate Fusion of [Opt, SAR, Env]
    va_g, te_g, rc_g, kp_g = [], [], [], []
    # Option 1b: Meta-TabPFN over [Opt, SAR, Env] probabilities (12-D)
    va_mt, te_mt, rc_mt, kp_mt = [], [], [], []

    for f_i, (tr_idx, val_idx) in enumerate(cv_folds):
        gate = train_mod_gate(oof_opt[tr_idx], oof_sar[tr_idx], oof_env[tr_idx], y_tv[tr_idx], groups_tv[tr_idx])
        with torch.no_grad():
            pva, _ = gate(torch.tensor(oof_opt[val_idx]), torch.tensor(oof_sar[val_idx]), torch.tensor(oof_env[val_idx]))
            pte, _ = gate(torch.tensor(te_opt[f_i]), torch.tensor(te_sar[f_i]), torch.tensor(te_env[f_i]))
        va_g.append(compute_all_metrics(y_tv[val_idx], pva.numpy().argmax(1)))
        pr_te = pte.numpy().argmax(1)
        te_g.append(compute_all_metrics(y_te, pr_te))
        rc_g.append(precision_recall_fscore_support(y_te, pr_te, labels=[0,1,2,3], zero_division=0)[1] * 100)
        kp_g.append(cohen_kappa_score(y_te, pr_te))

        X_meta_tr = np.hstack([oof_opt[tr_idx], oof_sar[tr_idx], oof_env[tr_idx]])
        X_meta_va = np.hstack([oof_opt[val_idx], oof_sar[val_idx], oof_env[val_idx]])
        X_meta_te = np.hstack([te_opt[f_i], te_sar[f_i], te_env[f_i]])
        mclf = TabPFNClassifier(
            model_path=WEIGHT_PATH, device=device, ignore_pretraining_limits=True,
            n_estimators=4, fit_mode="low_memory", memory_saving_mode=True,
            keep_cache_on_device=False, inference_precision="autocast", n_preprocessing_jobs=1, random_state=42,
        )
        mclf.fit(X_meta_tr, y_tv[tr_idx])
        pva_mt = mclf.predict_proba(X_meta_va)
        pte_mt = mclf.predict_proba(X_meta_te)
        del mclf
        cleanup_memory()
        va_mt.append(compute_all_metrics(y_tv[val_idx], pva_mt.argmax(1)))
        te_mt.append(compute_all_metrics(y_te, pte_mt.argmax(1)))
        rc_mt.append(precision_recall_fscore_support(y_te, pte_mt.argmax(1), labels=[0,1,2,3], zero_division=0)[1] * 100)
        kp_mt.append(cohen_kappa_score(y_te, pte_mt.argmax(1)))

    rows.append(summarize_row("Opt1_MM_TabPFN_AdaptiveGate", ds_name, va_g, te_g, rc_g, kp_g))
    rows.append(summarize_row("Opt1_MM_TabPFN_MetaTabPFN", ds_name, va_mt, te_mt, rc_mt, kp_mt))

    # --- OPTION 2: Deep-Latent Multi-Modal TabPFN (208 + PCA16(z) + P_moe + W_moe = 232-D) ---
    print(f"\n[{ds_name}] Option 2: Deep-Latent MM-TabPFN (208 + PCA16(MoE208) + P_moe + W_moe)", flush=True)
    oof_z, oof_pm, oof_wm, te_z_f, te_pm_f, te_wm_f = get_moe208_latents(ds_name, df_tv, df_test, X_tv_ph, X_te_ph, device)

    va_l2, te_l2, rc_l2, kp_l2 = [], [], [], []
    for f_i, (tr_idx, val_idx) in enumerate(cv_folds):
        pca = PCA(n_components=16, random_state=42)
        z_tr = pca.fit_transform(oof_z[tr_idx]).astype(np.float32)
        z_va = pca.transform(oof_z[val_idx]).astype(np.float32)
        z_te = pca.transform(te_z_f[f_i]).astype(np.float32)

        X_tr_232 = np.hstack([X_tv_208[tr_idx], z_tr, oof_pm[tr_idx], oof_wm[tr_idx]])
        X_va_232 = np.hstack([X_tv_208[val_idx], z_va, oof_pm[val_idx], oof_wm[val_idx]])
        X_te_232 = np.hstack([X_te_208, z_te, te_pm_f[f_i], te_wm_f[f_i]])

        clf = TabPFNClassifier(
            model_path=WEIGHT_PATH, device=device, ignore_pretraining_limits=True,
            n_estimators=4, fit_mode="low_memory", memory_saving_mode=True,
            keep_cache_on_device=False, inference_precision="autocast", n_preprocessing_jobs=1, random_state=42,
        )
        clf.fit(X_tr_232, y_tv[tr_idx])
        pva2 = clf.predict_proba(X_va_232)
        pte2 = clf.predict_proba(X_te_232)
        del clf
        cleanup_memory()
        time.sleep(0.5)

        va_l2.append(compute_all_metrics(y_tv[val_idx], pva2.argmax(1)))
        pr_te2 = pte2.argmax(1)
        te_l2.append(compute_all_metrics(y_te, pr_te2))
        rc_l2.append(precision_recall_fscore_support(y_te, pr_te2, labels=[0,1,2,3], zero_division=0)[1] * 100)
        kp_l2.append(cohen_kappa_score(y_te, pr_te2))

    rows.append(summarize_row("Opt2_DeepLatent_TabPFN_232", ds_name, va_l2, te_l2, rc_l2, kp_l2))
    return rows


def main():
    seed_everything(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.75, 0)
    print(f"Running Multi-Modal TabPFN Options 1 & 2 on {device}", flush=True)

    df_clean = clean_dataset(pd.read_csv(os.path.join(ROOT_DIR, "Data", "Sample komoditas lengkap tanpa interpolasi.csv")))
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    tr_c_idx, te_c_idx = next(gss.split(df_clean, df_clean["label"], groups=df_clean["id"]))
    df_clean_tv = df_clean.iloc[tr_c_idx].copy().reset_index(drop=True)
    df_test = df_clean.iloc[te_c_idx].copy().reset_index(drop=True)
    test_tiles = set(df_test["id"])

    df_raw = clean_dataset(pd.read_csv(os.path.join(ROOT_DIR, "Data", "sample point komoditas_raw.csv")))
    df_comb_tv = temporal_interpolate_dataframe(df_raw[~df_raw["id"].isin(test_tiles)].copy().reset_index(drop=True))

    all_rows = []
    all_rows.extend(run_dataset("Clean", df_clean_tv, df_test, device))
    all_rows.extend(run_dataset("Combined", df_comb_tv, df_test, device))

    out_csv = os.path.join(OUT_DIR, "multimodal_tabpfn_results.csv")
    pd.DataFrame(all_rows).to_csv(out_csv, index=False)
    print("\nSaved Multi-Modal TabPFN results to:", out_csv, flush=True)


if __name__ == "__main__":
    main()
