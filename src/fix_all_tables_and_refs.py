import os
import pandas as pd
from docx import Document

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOC_PATH = os.path.join(ROOT_DIR, "Draft", "AE_Draft_Paper.docx")

df_clean = pd.read_csv(os.path.join(ROOT_DIR, "experiments", "new_results", "clean_data", "master_benchmark_summary.csv"))
df_comb = pd.read_csv(os.path.join(ROOT_DIR, "experiments", "new_results", "interpolated_combined", "master_benchmark_summary.csv"))
df_shap_mod = pd.read_csv(os.path.join(ROOT_DIR, "experiments", "new_results", "shap_analysis", "shap_modality_importance_pct.csv")).set_index("modality")

doc = Document(DOC_PATH)

# 1. Remove blank row R1 from T2 (Ablation Studies in Methods)
t2 = doc.tables[2]
if all(c.text.strip() == "" for c in t2.rows[1].cells):
    tr = t2.rows[1]._tr
    tr.getparent().remove(tr)

# 2. Populate T3 (Clean) and T4 (Combined) with ALL 12 models and English headers
model_order_12 = [
    ("RandomForest", "Shallow ML"),
    ("ExtraTrees", "Shallow ML"),
    ("GradientBoosting", "Shallow ML"),
    ("SVC", "Shallow ML"),
    ("CNN1D_Hierarchical", "Deep 1D"),
    ("CNN1D_LSTM_ATT_Hierarchical", "Deep 1D"),
    ("TriModal_SharedTokens_Coords_CE", "Tri-Modal (Primary)"),
    ("TriModal_Streamlined_160d", "Tri-Modal (Compact)"),
    ("TriModal_NoCoords_CE", "Tri-Modal Ablation"),
    ("TriModal_RadiometricOnly", "Tri-Modal Ablation"),
    ("TriModal_TemporalOnly", "Tri-Modal Ablation"),
    ("TriModal_Focal_AuxLoss", "Tri-Modal Ablation"),
]

def populate_full_table(tbl, df_res):
    # Ensure exact row count = 1 + 12 = 13
    while len(tbl.rows) < 13:
        tbl.add_row()
    headers = ["Model", "Paradigm", "4C Val (%)", "4C Test (%)", "4C F1", "2C Rice (%)", "Non-Rice 3C (%)"]
    for j, h in enumerate(headers):
        tbl.rows[0].cells[j].text = h
    for r_idx, (mname, paradigm) in enumerate(model_order_12, start=1):
        r = df_res[df_res["model"] == mname].iloc[0]
        c = tbl.rows[r_idx].cells
        c[0].text = mname
        c[1].text = paradigm
        c[2].text = f"{r['val_acc_4class_mean']:.2f} ± {r['val_acc_4class_std']:.2f}"
        c[3].text = f"{r['test_acc_4class_mean']:.2f}"
        c[4].text = f"{r['test_f1_4class_mean']:.4f}"
        c[5].text = f"{r['test_acc_2class_padi_others_mean']:.2f}"
        c[6].text = f"{r['test_acc_non_padi_3class_mean']:.2f}"

populate_full_table(doc.tables[3], df_clean)
populate_full_table(doc.tables[4], df_comb)

# 3. Verify & update T6 (Ablation table) header to English
doc.tables[6].rows[0].cells[5].text = "Combined Non-Rice (%)"

# 4. Update captions sequentially (Table 1 .. Table 8)
doc.paragraphs[57].text = "Table 3. Ablation Studies for Proposed Multi-Modal Deep Learning Model"
doc.paragraphs[75].text = (
    "All models were evaluated using 5-fold Spatial Stratified Group Cross-Validation (~10 km tiles) and an identical, "
    "spatially disjoint 20% cloud-free holdout test set (n = 634, 254 tiles) under two training regimes: non-interpolated "
    "cloud-free training (n = 2,962; Table 4) and combined non-interpolated plus linearly interpolated training (n = 5,138; Table 5)."
)
doc.paragraphs[76].text = "Table 4. Non-interpolated cloud-free training results (n_train/val = 2,962; n_test = 634)."
doc.paragraphs[78].text = "Table 5. Combined non-interpolated plus linearly interpolated training results (n_train/val = 5,138; same n_test = 634)."
doc.paragraphs[82].text = "Table 6. Aggregated accuracy summary across Shallow ML (n = 4) and Deep Learning (n = 8) models."
doc.paragraphs[86].text = "Table 7. Tri-Modal ablation results on the fixed 634-sample cloud-free holdout test set."
doc.paragraphs[91].text = "Table 8. Modality-level SHAP importance (% of total |SHAP|) across shallow and deep models (161 variables)."

# 5. Update exact aggregated numbers & Table references in P84, P88, P90
doc.paragraphs[84].text = (
    "Across all 161-variable experiments (Table 6), deep learning models exhibited substantially lower cross-model variance than "
    "shallow ML (which suffered from SVC underperformance at 67.29%–67.76%) and achieved higher mean accuracy than shallow ML "
    "across all four classification schemes under combined interpolated training, notably 58.66% vs. 36.18% on non-rice upland "
    "crop discrimination and 85.17% vs. 79.42% on binary rice mapping. Furthermore, deep multimodal models showed stronger "
    "data-scaling gains when moving from non-interpolated (n = 2,962) to combined interpolated training (n = 5,138), with "
    "TriModal_Streamlined_160d gaining +3.38% compared to +1.76% for Gradient Boosting, indicating that larger labeled archives "
    "increasingly favor representation-learning architectures."
)
doc.paragraphs[88].text = doc.paragraphs[88].text.replace("(Table 5)", "(Table 7)")
doc.paragraphs[90].text = doc.paragraphs[90].text.replace("(Table 6,", "(Table 8,")

doc.save(DOC_PATH)
print("All tables, captions, and cross-references updated cleanly!")
