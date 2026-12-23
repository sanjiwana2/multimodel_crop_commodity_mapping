# --------------------------------------------------------------
# train_shallow.py – Fit shallow classifiers and save them
# --------------------------------------------------------------
import os
import joblib
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from dataset import CommodityDataset
from models.shallow_models import get_shallow_models

# ------------------- Configuration -------------------
CSV_PATH   = r"Data/Sample komoditas lengkap tanpa interpolasi.csv"
OUT_DIR    = "shallow_models_ckpt"
FAST_MODE  = True          # True → tiny grid for quick sanity‑check
INCLUDE_MLP = True         # Skip MLP on Windows to avoid OpenBLAS segfaults
N_SPLITS   = 5
RANDOM_SEED = 42
# ---------------------------------------------------

os.makedirs(OUT_DIR, exist_ok=True)

# Load data (the same preprocessing used by the deep model)
df = pd.read_csv(CSV_PATH)
dataset = CommodityDataset(df)

# Build a flat feature matrix by concatenating all modality tensors per sample
import numpy as np
X_list = []
y = []
for i in range(len(dataset)):
    item = dataset[i]
    # Flatten each tensor (except label) and concatenate
    feats = []
    # optical (12,10) -> flatten
    feats.append(item["x_optical"].numpy().reshape(-1))
    # SAR (12,2)
    feats.append(item["x_sar"].numpy().reshape(-1))
    # Temp (12,13)
    feats.append(item["x_temp"].numpy().reshape(-1))
    # coords (2)
    feats.append(item["coords"].numpy())
    # topo (3)
    feats.append(item["topo"].numpy())
    # chirps (12)
    feats.append(item["chirps"].numpy())
    # optical quality (12,1)
    feats.append(item["optical_quality"].numpy().reshape(-1))
    X_list.append(np.concatenate(feats))
    y.append(item["label"].item())
X = np.stack(X_list)
# Labels already collected in y

y = dataset.labels
groups = dataset.grid_ids

# Cross‑validation splitter (identical to the deep model)
sgkf = StratifiedGroupKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_SEED,
)

# Get the model dictionary + hyper‑parameter grids
param_grids = get_shallow_models(fast_mode=FAST_MODE,
                                 include_mlp=INCLUDE_MLP)

for name, spec in param_grids.items():
    print(f"\n=== Training {name} ===")
    clf = spec["model"]
    grid = spec["params"]

    gs = GridSearchCV(
        estimator=clf,
        param_grid=grid,
        cv=list(sgkf.split(X, y, groups)),
        scoring="f1_macro",
        n_jobs=-1,
        verbose=1,
    )
    gs.fit(X, y)

    best = gs.best_estimator_
    print(f"Best macro‑F1 for {name}: {gs.best_score_:.4f}")
    joblib.dump(best, os.path.join(OUT_DIR, f"{name}.joblib"))
    print(f"Saved → {OUT_DIR}/{name}.joblib")

