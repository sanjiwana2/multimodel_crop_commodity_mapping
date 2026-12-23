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
from sklearn.cluster import KMeans
from sklearn.metrics import cohen_kappa_score, precision_recall_fscore_support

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
from src.run_controlled_benchmark_161 import FEAT_COLS_161, compute_all_metrics, temporal_interpolate_dataframe
from src.phenology_features import extract_phenology_features
from models.adaptive_fusion import SampleClassAdaptiveFusion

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


class GeoTabPFNRouter(nn.Module):
    """SpatialEnvRouter (Top-2 over 4 Regional TabPFN Experts)."""

    def __init__(self, env_dim=17, num_experts=4, top_k=2):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.net = nn.Sequential(
            nn.Linear(env_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(32, num_experts),
        )

    def forward(self, x_env, expert_probs):
        # x_env: (B, env_dim), expert_probs: (B, E, C)
        logits = self.net(x_env)
        probs_all = torch.softmax(logits, dim=-1)
        topk_vals, topk_idx = torch.topk(logits, self.top_k, dim=-1)
        mask = torch.full_like(logits, float("-inf"))
        mask.scatter_(1, topk_idx, topk_vals)
        w = torch.softmax(mask, dim=-1)  # (B, E)

        # Load-balancing loss
        top1_idx = probs_all.argmax(dim=-1)
        f_e = torch.zeros(self.num_experts, device=x_env.device)
        for e in range(self.num_experts):
            f_e[e] = (top1_idx == e).float().mean()
        p_bar = probs_all.mean(dim=0)
        bal_loss = self.num_experts * (f_e * p_bar).sum()

        p_mix = (w.unsqueeze(-1) * expert_probs).sum(dim=1)  # (B, C)
        p_mix = p_mix / (p_mix.sum(dim=1, keepdim=True) + 1e-8)
        return p_mix, w, bal_loss


def extract_regional_expert_oofs(tag, ds_name, X_tv, X_env_tv, y_tv, groups_tv, X_te, X_env_te, device="cuda"):
    cache_path = os.path.join(OUT_DIR, f"geomoe_experts_{tag}_{ds_name}.npz")
    if os.path.exists(cache_path):
        d = np.load(cache_path)
        print(f"  [Cached Regional Experts {tag} | {ds_name}]", flush=True)
        return d["oof_exp"], d["te_exp_folds"]

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    n_tv = len(y_tv)
    oof_exp = np.zeros((n_tv, 4, 4), dtype=np.float32)  # (N, E=4, C=4)
    te_exp_folds = []

    for f_i, (tr_idx, val_idx) in enumerate(sgkf.split(X_tv, y_tv, groups=groups_tv), 1):
        scaler = StandardScaler()
        env_tr = scaler.fit_transform(X_env_tv[tr_idx])
        km = KMeans(n_clusters=4, random_state=42, n_init=10).fit(env_tr)
        # Distances from each training point to each of the 4 regional centroids
        dists = km.transform(env_tr)  # (N_tr, 4)
        k_keep = max(int(0.50 * len(tr_idx)), 400)

        val_exp_p = np.zeros((len(val_idx), 4, 4), dtype=np.float32)
        te_exp_p = np.zeros((len(X_te), 4, 4), dtype=np.float32)

        for e in range(4):
            local_order = np.argsort(dists[:, e])[:k_keep]
            sub_idx = tr_idx[local_order]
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
                random_state=42 + e,
            )
            clf.fit(X_tv[sub_idx], y_tv[sub_idx])
            val_exp_p[:, e, :] = clf.predict_proba(X_tv[val_idx]).astype(np.float32)
            te_exp_p[:, e, :] = clf.predict_proba(X_te).astype(np.float32)
            del clf
            cleanup_memory()

        oof_exp[val_idx] = val_exp_p
        te_exp_folds.append(te_exp_p)
        print(f"    [Regional Experts {tag} | {ds_name}] Fold {f_i}/5 done", flush=True)

    te_exp_folds = np.array(te_exp_folds)
    np.savez(cache_path, oof_exp=oof_exp, te_exp_folds=te_exp_folds)
    return oof_exp, te_exp_folds


def train_router_fold(env_tr, exp_tr, y_tr, groups_tr):
    seed_everything(42)
    sgkf_in = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=42)
    fit_sub, es_sub = next(sgkf_in.split(env_tr, y_tr, groups=groups_tr))

    scaler = StandardScaler()
    ef = torch.tensor(scaler.fit_transform(env_tr[fit_sub]), dtype=torch.float32)
    ev = torch.tensor(scaler.transform(env_tr[es_sub]), dtype=torch.float32)
    pf = torch.tensor(exp_tr[fit_sub], dtype=torch.float32)
    pv = torch.tensor(exp_tr[es_sub], dtype=torch.float32)
    yf = torch.tensor(y_tr[fit_sub], dtype=torch.long)
    yv = torch.tensor(y_tr[es_sub], dtype=torch.long)

    router = GeoTabPFNRouter(env_dim=env_tr.shape[1], num_experts=4, top_k=2)
    opt = torch.optim.AdamW(router.parameters(), lr=5e-3, weight_decay=1e-3)
    best_loss, best_state, no_imp = float("inf"), copy.deepcopy(router.state_dict()), 0

    for _ in range(250):
        router.train()
        opt.zero_grad()
        p_out, _, bal = router(ef, pf)
        loss = -torch.log(torch.gather(p_out, 1, yf[:, None]).clamp(min=1e-7)).mean() + 0.01 * bal
        loss.backward()
        opt.step()

        router.eval()
        with torch.no_grad():
            p_val, _, _ = router(ev, pv)
            vl = float(-torch.log(torch.gather(p_val, 1, yv[:, None]).clamp(min=1e-7)).mean())
        if vl < best_loss - 1e-5:
            best_loss, best_state, no_imp = vl, copy.deepcopy(router.state_dict()), 0
        else:
            no_imp += 1
            if no_imp >= 30:
                break

    router.load_state_dict(best_state)
    router.eval()
    return router, scaler


def train_blend_fold(p_glob_tr, p_gmoe_tr, w_gmoe_tr, y_tr, groups_tr, beta=0.5):
    seed_everything(42)
    sgkf_in = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=42)
    fit_sub, es_sub = next(sgkf_in.split(p_glob_tr, y_tr, groups=groups_tr))

    pg_f, pm_f, wm_f = map(lambda a: torch.tensor(a[fit_sub], dtype=torch.float32), (p_glob_tr, p_gmoe_tr, w_gmoe_tr))
    y_f = torch.tensor(y_tr[fit_sub], dtype=torch.long)
    pg_v, pm_v, wm_v = map(lambda a: torch.tensor(a[es_sub], dtype=torch.float32), (p_glob_tr, p_gmoe_tr, w_gmoe_tr))
    y_v = torch.tensor(y_tr[es_sub], dtype=torch.long)

    fus = SampleClassAdaptiveFusion(16, 4, 0.25)
    opt = torch.optim.Adam(fus.parameters(), lr=1e-3, weight_decay=1e-4)
    best_loss, best_state, no_imp = float("inf"), copy.deepcopy(fus.state_dict()), 0

    for _ in range(200):
        fus.train()
        opt.zero_grad()
        p_out, lam = fus(pg_f, pm_f, wm_f)
        loss = -torch.log(torch.gather(p_out, 1, y_f[:, None]).clamp(min=1e-7)).mean() + beta * ((lam - 0.25) ** 2).mean()
        loss.backward()
        opt.step()

        fus.eval()
        with torch.no_grad():
            pv, _ = fus(pg_v, pm_v, wm_v)
            vl = float(-torch.log(torch.gather(pv, 1, y_v[:, None]).clamp(min=1e-7)).mean())
        if vl < best_loss - 1e-5:
            best_loss, best_state, no_imp = vl, copy.deepcopy(fus.state_dict()), 0
        else:
            no_imp += 1
            if no_imp >= 25:
                break
    fus.load_state_dict(best_state)
    fus.eval()
    return fus


def summarize(name, ds_name, va_l, te_l, rc_l, kp_l):
    rm = np.mean(rc_l, axis=0)
    row = {
        "model": name,
        "dataset": ds_name,
        "val_4c": f"{np.mean([m['acc_4class'] for m in va_l]):.2f} ± {np.std([m['acc_4class'] for m in va_l]):.2f}",
        "test_4c": round(float(np.mean([m["acc_4class"] for m in te_l])), 2),
        "non_rice_3c": round(float(np.mean([m["acc_non_padi_3class"] for m in te_l])), 2),
        "macro_f1": round(float(np.mean([m["f1_4class"] for m in te_l])), 4),
        "kappa": round(float(np.mean(kp_l)), 4),
        "rice": round(float(rm[0]), 1),
        "maize": round(float(rm[1]), 1),
        "sugar": round(float(rm[2]), 1),
        "other": round(float(rm[3]), 1),
    }
    print(f"  ==> [{ds_name:8s} | {name:38s}] Test4C={row['test_4c']:.2f}% | NR3C={row['non_rice_3c']:.2f}% | F1={row['macro_f1']:.4f} | R={row['rice']}% M={row['maize']}% S={row['sugar']}% O={row['other']}%", flush=True)
    return row


def main():
    seed_everything(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.75, 0)
    print(f"Running GeoMoE-TabPFN on {device}", flush=True)

    df_clean = clean_dataset(pd.read_csv(os.path.join(ROOT_DIR, "Data", "Sample komoditas lengkap tanpa interpolasi.csv")))
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    tr_c_idx, te_c_idx = next(gss.split(df_clean, df_clean["label"], groups=df_clean["id"]))
    df_clean_tv = df_clean.iloc[tr_c_idx].copy().reset_index(drop=True)
    df_test = df_clean.iloc[te_c_idx].copy().reset_index(drop=True)
    test_tiles = set(df_test["id"])

    df_raw = clean_dataset(pd.read_csv(os.path.join(ROOT_DIR, "Data", "sample point komoditas_raw.csv")))
    df_comb_tv = temporal_interpolate_dataframe(df_raw[~df_raw["id"].isin(test_tiles)].copy().reset_index(drop=True))

    all_rows = []
    for ds_name, df_tv in [("Clean", df_clean_tv), ("Combined", df_comb_tv)]:
        y_tv, groups_tv, y_te = df_tv["label"].values, df_tv["id"].values, df_test["label"].values
        med = df_tv[FEAT_COLS_161].median()
        X_tv_161 = df_tv[FEAT_COLS_161].fillna(med).values.astype(np.float32)
        X_te_161 = df_test[FEAT_COLS_161].fillna(med).values.astype(np.float32)
        X_tv_ph, _ = extract_phenology_features(df_tv)
        X_te_ph, _ = extract_phenology_features(df_test)
        X_tv_208 = np.hstack([X_tv_161, X_tv_ph])
        X_te_208 = np.hstack([X_te_161, X_te_ph])

        X_env_tv = X_tv_161[:, 144:161]
        X_env_te = X_te_161[:, 144:161]
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
        cv_folds = list(sgkf.split(df_tv, y_tv, groups=groups_tv))

        print(f"\n--- {ds_name} ---", flush=True)
        for tag, X_tr_full, X_te_full, glob_tag in [
            ("161", X_tv_161, X_te_161, "TabPFN_v3.5_161"),
            ("208", X_tv_208, X_te_208, "TabPFN_v3.5_208"),
        ]:
            oof_exp, te_exp_folds = extract_regional_expert_oofs(
                tag, ds_name, X_tr_full, X_env_tv, y_tv, groups_tv, X_te_full, X_env_te, device=device
            )
            gd = np.load(os.path.join(OUT_DIR, f"{glob_tag}_{ds_name}_preds.npz"))
            oof_glob, te_glob_folds = gd["oof_p"], gd["te_p_folds"]

            # 1) GeoMoE-TabPFN (Top-2 SpatialEnvRouter)
            oof_gmoe = np.zeros((len(y_tv), 4), dtype=np.float32)
            oof_w = np.zeros((len(y_tv), 4), dtype=np.float32)
            te_gmoe_f, te_w_f = [], []
            va_g, te_g, rc_g, kp_g = [], [], [], []

            for f_i, (tr_idx, val_idx) in enumerate(cv_folds):
                router, sc = train_router_fold(X_env_tv[tr_idx], oof_exp[tr_idx], y_tv[tr_idx], groups_tv[tr_idx])
                with torch.no_grad():
                    pva, wva, _ = router(torch.tensor(sc.transform(X_env_tv[val_idx]), dtype=torch.float32), torch.tensor(oof_exp[val_idx], dtype=torch.float32))
                    pte, wte, _ = router(torch.tensor(sc.transform(X_env_te), dtype=torch.float32), torch.tensor(te_exp_folds[f_i], dtype=torch.float32))
                oof_gmoe[val_idx], oof_w[val_idx] = pva.numpy(), wva.numpy()
                te_gmoe_f.append(pte.numpy())
                te_w_f.append(wte.numpy())
                va_g.append(compute_all_metrics(y_tv[val_idx], oof_gmoe[val_idx].argmax(1)))
                pr_te = te_gmoe_f[-1].argmax(1)
                te_g.append(compute_all_metrics(y_te, pr_te))
                rc_g.append(precision_recall_fscore_support(y_te, pr_te, labels=[0,1,2,3], zero_division=0)[1] * 100)
                kp_g.append(cohen_kappa_score(y_te, pr_te))

            all_rows.append(summarize(f"GeoMoE_TabPFN_{tag} (Top2 Router)", ds_name, va_g, te_g, rc_g, kp_g))

            # 2) Global TabPFN + GeoMoE-TabPFN (L6 Adaptive Blend)
            va_b, te_b, rc_b, kp_b = [], [], [], []
            for f_i, (tr_idx, val_idx) in enumerate(cv_folds):
                fus = train_blend_fold(oof_glob[tr_idx], oof_gmoe[tr_idx], oof_w[tr_idx], y_tv[tr_idx], groups_tv[tr_idx])
                with torch.no_grad():
                    pva, _ = fus(torch.tensor(oof_glob[val_idx]), torch.tensor(oof_gmoe[val_idx]), torch.tensor(oof_w[val_idx]))
                    pte, _ = fus(torch.tensor(te_glob_folds[f_i]), torch.tensor(te_gmoe_f[f_i]), torch.tensor(te_w_f[f_i]))
                va_b.append(compute_all_metrics(y_tv[val_idx], pva.numpy().argmax(1)))
                pr_te = pte.numpy().argmax(1)
                te_b.append(compute_all_metrics(y_te, pr_te))
                rc_b.append(precision_recall_fscore_support(y_te, pr_te, labels=[0,1,2,3], zero_division=0)[1] * 100)
                kp_b.append(cohen_kappa_score(y_te, pr_te))

            all_rows.append(summarize(f"Global+GeoMoE_TabPFN_{tag}", ds_name, va_b, te_b, rc_b, kp_b))

    out_csv = os.path.join(OUT_DIR, "geomoe_tabpfn_results.csv")
    pd.DataFrame(all_rows).to_csv(out_csv, index=False)
    print("\nSaved GeoMoE-TabPFN results to:", out_csv, flush=True)


if __name__ == "__main__":
    main()
