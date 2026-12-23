import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHAP_DIR = os.path.join(ROOT_DIR, "experiments", "new_results", "shap_analysis")

df_top = pd.read_csv(os.path.join(SHAP_DIR, "shap_top20_per_model.csv"))

MODALITY_COLORS = {
    "Optical Bands (S2)": "#2ca02c",
    "Optical Indices (NDVI/NDWI)": "#98df8a",
    "SAR Backscatter (S1 VV/VH)": "#1f77b4",
    "Precipitation (CHIRPS)": "#17becf",
    "Topography (SRTM)": "#ff7f0e",
    "Coordinates (Lat/Lon)": "#9467bd",
}

panels = [
    ("GradientBoosting", "Gradient Boosting (Best Shallow ML)"),
    ("RandomForest", "Random Forest (Shallow ML)"),
    ("CNN1D_LSTM_ATT_Hierarchical", "CNN1D-LSTM-Attention (Deep 1D)"),
    ("TriModal_KAN_Mamba", "Tri-Modal KAN-Mamba (Proposed)"),
]

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
for ax, (mkey, title) in zip(axes.flat, panels):
    sub = df_top[df_top["model"] == mkey].head(15).iloc[::-1]
    colors = [MODALITY_COLORS.get(m, "#7f7f7f") for m in sub["modality"]]
    ax.barh(sub["feature"], sub["importance_pct"], color=colors, edgecolor="none")
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel("Share of Total |SHAP| Importance (%)")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    for bar, val in zip(ax.patches, sub["importance_pct"]):
        ax.text(val + 0.08, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=8)
    ax.set_xlim(0, max(sub["importance_pct"]) * 1.18)

legend_handles = [Patch(facecolor=c, label=k) for k, c in MODALITY_COLORS.items()]
fig.legend(handles=legend_handles, loc="lower center", ncol=3, frameon=True, fontsize=9, bbox_to_anchor=(0.5, -0.01))
fig.suptitle("Top-15 Most Influential Variables per Model (161-Variable SHAP Analysis)", fontsize=13, fontweight="bold", y=0.98)
plt.tight_layout(rect=[0, 0.05, 1, 0.96])
out_path = os.path.join(SHAP_DIR, "shap_per_model_top15.png")
plt.savefig(out_path, dpi=220, bbox_inches="tight")
plt.close()
print("Saved:", out_path)
