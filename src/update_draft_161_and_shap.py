import os
import shutil
import numpy as np
import pandas as pd
from docx import Document
from docx.shared import Inches, Pt

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOC_PATH = os.path.join(ROOT_DIR, "Draft", "AE_Draft_Paper.docx")
BACKUP_PATH = os.path.join(ROOT_DIR, "Draft", "AE_Draft_Paper_backup_pre161.docx")

shutil.copy2(DOC_PATH, BACKUP_PATH)

df_clean = pd.read_csv(os.path.join(ROOT_DIR, "experiments", "new_results", "clean_data", "master_benchmark_summary.csv"))
df_comb = pd.read_csv(os.path.join(ROOT_DIR, "experiments", "new_results", "interpolated_combined", "master_benchmark_summary.csv"))
df_shap_mod = pd.read_csv(os.path.join(ROOT_DIR, "experiments", "new_results", "shap_analysis", "shap_modality_importance_pct.csv")).set_index("modality")

doc = Document(DOC_PATH)

# 1. Remove duplicate appended Methods at the end (paragraphs 101..105 and Table 6)
for idx in range(len(doc.paragraphs) - 1, 98, -1):
    p = doc.paragraphs[idx]
    p._element.getparent().remove(p._element)
if len(doc.tables) > 6:
    t_last = doc.tables[-1]
    t_last._element.getparent().remove(t_last._element)

# 2. Update Abstract (Paragraph 13)
abstract_text = (
    "Accurate and timely information on agricultural commodity distribution is essential for national food security and "
    "agricultural planning. However, national-scale crop mapping in tropical regions remains challenging due to persistent "
    "cloud cover, fragmented smallholder fields, and limited parcel-level annotations. This study develops a national-scale, "
    "point-based spatiotemporal framework for mapping rice, maize, sugarcane, and other commodities across Indonesia using "
    "161 harmonized predictors from 12-month Sentinel-2 optical bands and vegetation/water indices, Sentinel-1 SAR backscatter, "
    "CHIRPS precipitation, SRTM topography, and geographic coordinates. Using 5-fold Spatial Stratified Group Cross-Validation "
    "(~10 km tiles) and a spatially disjoint 20% cloud-free holdout test set (n = 634), we compared non-interpolated training "
    "(n = 2,962) against combined non-interpolated plus linearly interpolated training (n = 5,138) under strict 161-variable "
    "parity across shallow ensembles (Random Forest, Extra Trees, Gradient Boosting, SVC), hierarchical 1D deep baselines "
    "(CNN1D, CNN1D-LSTM-Attention), and a proposed Tri-Modal KAN-Mamba architecture (integrating FastKAN radiometric encoding, "
    "a Mamba3 state-space temporal branch, and bounded Fourier environmental-spatial FiLM fusion). Adding interpolated training "
    "samples improved test accuracy across major models: Gradient Boosting increased from 81.39% to 83.15% (macro F1 = 0.73), "
    "and streamlined Tri-Modal KAN-Mamba increased from 76.15% to 79.53% (macro F1 = 0.67), outperforming Random Forest (78.83%), "
    "Extra Trees (77.22%), CNN1D (74.70%), and CNN1D-LSTM-Attention (74.23%). Notably, Tri-Modal KAN-Mamba with Focal and "
    "auxiliary rice supervision achieved the highest non-rice upland crop accuracy (65.28% vs. 59.91% for Gradient Boosting). "
    "SHAP attribution analysis revealed that top tree ensembles rely primarily on Sentinel-2 optical features (49.7%–62.2%) and "
    "precipitation, whereas Tri-Modal KAN-Mamba effectively balances Sentinel-1 SAR (43.8%), optical/indices (36.8%), and "
    "spatial coordinates (6.1%), providing an interpretable, spatially generalizable foundation for operational crop monitoring."
)
doc.paragraphs[13].text = abstract_text

# 3. Update Methods (Paragraphs 50, 55, 57)
doc.paragraphs[50].text = (
    "All shallow and deep learning models were evaluated on the exact same 161 input variables (120 Sentinel-2 optical and "
    "index channels, 24 Sentinel-1 VV/VH channels, 12 CHIRPS precipitation channels, 3 SRTM topographic variables, and 2 geographic "
    "coordinates), without handcrafted SAR summary statistics. An independent 20% spatial holdout test set (n = 634 across 254 "
    "~10 km tiles) was reserved via GroupShuffleSplit, and the remaining training/validation pool was partitioned via 5-fold "
    "StratifiedGroupKFold. All experiments were implemented in Python 3.11 using PyTorch 2.x, scikit-learn, NumPy, pandas, shap, "
    "and joblib with a fixed random seed (42)."
)
doc.paragraphs[55].text = (
    "Shallow Learning Setup: All shallow classifiers were trained in scikit-learn on the exact 161 tabular features using "
    "training-fold median imputation: Random Forest and Extra Trees (200 trees, max_depth = 20), Gradient Boosting "
    "(100 estimators, learning_rate = 0.1, max_depth = 5), and SVC (RBF kernel, C = 10.0)."
)
doc.paragraphs[57].text = (
    "Evaluation Metrics & SHAP Attribution: Model performance was quantified using Overall Accuracy (%) and Macro F1-score "
    "(mean ± SD across 5 spatial folds) across four classification schemes: full 4-class, 3-class (rice, maize, others), "
    "binary 2-class (rice vs. non-rice), and 3-class non-rice upland crops (maize vs. sugarcane vs. others). Feature and "
    "modality importance were quantified on the holdout test set using SHAP (TreeExplainer for Random Forest and Extra Trees; "
    "PermutationExplainer for Gradient Boosting, SVC, CNN1D, CNN1D-LSTM-Attention, and Tri-Modal KAN-Mamba)."
)

# 4. Update Table 2 (clean_data) & Table 3 (interpolated_combined)
def fill_benchmark_table(table, df_res):
    # Keep header row, replace rows 1..10 (exclude Streamlined/Ablations or keep top 10 matching existing 11-row table)
    model_order = [
        ("RandomForest", "Shallow ML"),
        ("ExtraTrees", "Shallow ML"),
        ("GradientBoosting", "Shallow ML"),
        ("SVC", "Shallow ML"),
        ("CNN1D_Hierarchical", "Deep 1D"),
        ("CNN1D_LSTM_ATT_Hierarchical", "Deep 1D"),
        ("TriModal_SharedTokens_Coords_CE", "Tri-Modal"),
        ("TriModal_Streamlined_160d", "Tri-Modal (160d)"),
        ("TriModal_NoCoords_CE", "Tri-Modal Ablation"),
        ("TriModal_Focal_AuxLoss", "Tri-Modal Ablation"),
    ]
    for r_idx, (mname, paradigm) in enumerate(model_order, start=1):
        row_df = df_res[df_res["model"] == mname]
        if len(row_df) == 0:
            continue
        r = row_df.iloc[0]
        cells = table.rows[r_idx].cells
        cells[0].text = mname
        cells[1].text = paradigm
        cells[2].text = f"{r['val_acc_4class_mean']:.2f} ± {r['val_acc_4class_std']:.2f}"
        cells[3].text = f"{r['test_acc_4class_mean']:.2f}"
        cells[4].text = f"{r['test_f1_4class_mean']:.4f}"
        cells[5].text = f"{r['test_acc_2class_padi_others_mean']:.2f}"
        cells[6].text = f"{r['test_acc_non_padi_3class_mean']:.2f}"

fill_benchmark_table(doc.tables[2], df_clean)
fill_benchmark_table(doc.tables[3], df_comb)

# 5. Update Table 4 (Aggregated Paradigm Comparison: Shallow ML n=4 vs Deep Learning n=8)
def agg_group(df_res, models, col):
    vals = df_res[df_res["model"].isin(models)][col].values
    return f"{vals.mean():.2f} ± {vals.std():.2f}", f"{vals.min():.2f}–{vals.max():.2f}"

shallow_names = ["RandomForest", "ExtraTrees", "GradientBoosting", "SVC"]
deep_names = [m for m in df_clean["model"].tolist() if m not in shallow_names]
schemes = [
    ("4-Class", "acc_4class"),
    ("3-Class", "acc_3class_padi_jagung_others"),
    ("2-Class (Rice)", "acc_2class_padi_others"),
    ("Non-Rice 3C", "acc_non_padi_3class"),
]
r_idx = 1
for reg_label, df_reg in [("Non-Interpolated", df_clean), ("Combined Interp.", df_comb)]:
    for grp_label, m_list in [("Shallow ML", shallow_names), ("Deep Learning", deep_names)]:
        for sch_label, col_suffix in schemes:
            if r_idx < len(doc.tables[4].rows):
                c = doc.tables[4].rows[r_idx].cells
                v_msd, v_mm = agg_group(df_reg, m_list, f"val_{col_suffix}_mean")
                t_msd, t_mm = agg_group(df_reg, m_list, f"test_{col_suffix}_mean")
                c[0].text = reg_label
                c[1].text = grp_label
                c[2].text = sch_label
                c[3].text = v_msd
                c[4].text = v_mm
                c[5].text = t_msd
                c[6].text = t_mm
                r_idx += 1

# 6. Update Results and Discussion Narrative (Paragraphs 66, 70, 74)
doc.paragraphs[66].text = (
    "Under strict 161-variable parity across both training regimes, Gradient Boosting achieved the highest four-class holdout "
    "test accuracy (81.39% non-interpolated; 83.15% combined) and macro F1-score (0.7075 clean; 0.7330 combined). Excluding the "
    "22 handcrafted SAR summary statistics reduced Random Forest (78.90% to 77.38% clean; 79.75% to 78.83% combined) and Extra "
    "Trees (78.20% to 77.38% clean; 78.58% to 77.22% combined), particularly on non-rice upland crops (Random Forest dropped "
    "from 47.64% to 40.57% clean and 50.47% to 42.64% combined). Adding interpolated training samples improved holdout test "
    "accuracy across all major models: Gradient Boosting (+1.76%), Random Forest (+1.45%), CNN1D_Hierarchical (+2.33%), "
    "CNN1D_LSTM_ATT_Hierarchical (+4.29%), TriModal_SharedTokens_Coords_CE (+2.36%), and TriModal_Streamlined_160d (+3.38%). "
    "Under combined training, TriModal_SharedTokens_Coords_CE achieved the highest 5-fold validation accuracy overall (79.54%), "
    "TriModal_Streamlined_160d reached 79.53% test accuracy (outperforming Random Forest, Extra Trees, and all 1D deep baselines), "
    "and TriModal_Focal_AuxLoss achieved the highest non-rice upland accuracy overall (65.28% vs. 59.91% for Gradient Boosting)."
)

doc.paragraphs[70].text = (
    "Across all 161-variable experiments (Table 4), deep learning models exhibited substantially lower cross-model variance "
    "than shallow ML (which suffered from SVC underperformance at 67.29%–67.76%) and achieved higher mean accuracy than shallow "
    "ML across all four classification schemes under combined interpolated training, notably 58.31% vs. 36.18% on non-rice upland "
    "crop discrimination and 84.74% vs. 79.42% on binary rice mapping."
)

# 7. Insert Section 4.4 SHAP Analysis right before Conclusion (Paragraph 75)
conc_para = doc.paragraphs[75]
p_h = conc_para.insert_paragraph_before("4.4. SHAP Feature and Modality Attribution")
p_h.runs[0].bold = True
p_txt = conc_para.insert_paragraph_before(
    "To interpret variable contributions under the 161-variable setup, SHAP attributions were computed on the fixed holdout test "
    "set across all shallow and deep models (Table 6). Tree ensembles allocated the largest importance share to Sentinel-2 optical "
    "bands and indices (Gradient Boosting: 49.72%; Random Forest: 55.28%; Extra Trees: 62.24%), followed by Sentinel-1 SAR "
    "(17.98%–25.72%) and CHIRPS precipitation (11.74%–16.61%), with CHIRPS_m8, VH_m11, Slope, CHIRPS_m3, and DEM ranking highest "
    "in Gradient Boosting. In contrast, unstandardized 1D baselines (SVC, CNN1D, CNN1D-LSTM-Attention) were heavily dominated by "
    "large-magnitude topographic and rainfall features (CHIRPS + Topography + SAR > 76%–94%) while under-utilizing optical "
    "indices (0.26%–8.54%). By decoupling modalities into dedicated branches, Tri-Modal KAN-Mamba balanced Sentinel-1 SAR "
    "(43.75%; led by VH_m11, VH_m1, VH_m10), Sentinel-2 optical bands and indices (36.83%), topography (8.34%; Slope 6.75%), "
    "and geographic coordinates (6.08%; Longitude 3.51%, Latitude 2.58%), explaining its consistent advantage over 1D deep baselines "
    "and superior non-rice upland discrimination."
)
p_cap = conc_para.insert_paragraph_before("Table 6. Modality-level SHAP importance (% of total |SHAP|) across shallow and deep models (161 variables).")
p_cap.runs[0].italic = True

# Add Table 6 right before Conclusion
shap_tbl = doc.add_table(rows=1, cols=8)
headers = ["Modality", "RF", "ET", "GB", "SVC", "CNN1D", "CNN1D-LSTM", "TriModal"]
for j, h in enumerate(headers):
    shap_tbl.rows[0].cells[j].text = h

mod_cols = ["RandomForest", "ExtraTrees", "GradientBoosting", "SVC", "CNN1D_Hierarchical", "CNN1D_LSTM_ATT_Hierarchical", "TriModal_KAN_Mamba"]
for mod_name in df_shap_mod.index:
    row = shap_tbl.add_row().cells
    row[0].text = mod_name
    for j, mc in enumerate(mod_cols, start=1):
        row[j].text = f"{df_shap_mod.loc[mod_name, mc]:.2f}%"

conc_para._element.addprevious(shap_tbl._element)

doc.save(DOC_PATH)
print("Successfully updated AE_Draft_Paper.docx!")
