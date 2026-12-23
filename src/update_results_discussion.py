import os
from docx import Document
from docx.shared import Inches

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOC_PATH = os.path.join(ROOT_DIR, "Draft", "AE_Draft_Paper.docx")
SHAP_DIR = os.path.join(ROOT_DIR, "experiments", "new_results", "shap_analysis")

doc = Document(DOC_PATH)

# 1. Remove duplicate SHAP sentence in P71
doc.paragraphs[71].text = (
    "We measured model performance using Overall Accuracy (%) and Macro F1-score "
    "(reported as mean ± standard deviation across the 5 spatial folds) across all four classification tasks."
)

# 2. Enrich 4.1 discussion (P80)
doc.paragraphs[80].text = (
    "Under strict 161-variable parity across both training regimes, Gradient Boosting achieved the highest four-class holdout "
    "test accuracy (81.39% non-interpolated; 83.15% combined) and macro F1-score (0.7075 clean; 0.7330 combined), reflecting the "
    "well-known strength of gradient-boosted decision trees on medium-sized tabular datasets (n = 3,000–5,000) where sharp "
    "threshold splits can directly isolate key seasonal indicators. Excluding the 22 handcrafted SAR summary statistics reduced "
    "Random Forest (78.90% to 77.38% clean; 79.75% to 78.83% combined) and Extra Trees (78.20% to 77.38% clean; 78.58% to 77.22% "
    "combined), particularly on non-rice upland crops (Random Forest dropped from 47.64% to 40.57% clean and 50.47% to 42.64% "
    "combined), showing that bagging ensembles previously relied heavily on pre-aggregated SAR summary features. Adding "
    "interpolated training samples improved holdout test accuracy across all major models: Gradient Boosting (+1.76%), Random "
    "Forest (+1.45%), CNN1D_Hierarchical (+2.33%), CNN1D_LSTM_ATT_Hierarchical (+4.29%), TriModal_SharedTokens_Coords_CE "
    "(+2.36%), and TriModal_Streamlined_160d (+3.38%). Notably, under combined training, TriModal_SharedTokens_Coords_CE achieved "
    "the highest 5-fold spatial validation accuracy overall (79.54%), TriModal_Streamlined_160d reached 79.53% test accuracy "
    "(outperforming Random Forest, Extra Trees, and all 1D deep baselines), and TriModal_Focal_AuxLoss achieved the highest "
    "non-rice upland crop accuracy overall (65.28% vs. 59.91% for Gradient Boosting)."
)

# 3. Enrich 4.2 discussion (P84)
doc.paragraphs[84].text = (
    "Across all 161-variable experiments (Table 4), deep learning models exhibited substantially lower cross-model variance than "
    "shallow ML (which suffered from SVC underperformance at 67.29%–67.76%) and achieved higher mean accuracy than shallow ML "
    "across all four classification schemes under combined interpolated training, notably 58.31% vs. 36.18% on non-rice upland "
    "crop discrimination and 84.74% vs. 79.42% on binary rice mapping. Furthermore, deep multimodal models showed stronger "
    "data-scaling gains when moving from non-interpolated (n = 2,962) to combined interpolated training (n = 5,138), with "
    "TriModal_Streamlined_160d gaining +3.38% compared to +1.76% for Gradient Boosting, indicating that larger labeled archives "
    "increasingly favor representation-learning architectures."
)

# 4. Enrich 4.3 discussion (P88)
doc.paragraphs[88].text = (
    "In modality ablations (Table 5), TriModal_RadiometricOnly outperformed TriModal_TemporalOnly (combined F1: 0.6807 vs. "
    "0.6451), demonstrating that FastKAN spectral-radar encoding provides a stronger standalone representation than raw temporal "
    "sequence modeling alone, while combining both branches via shared tokens yielded the highest spatial validation accuracy "
    "(79.54%). Removing geographic coordinates (TriModal_NoCoords_CE: 76.75% clean; 78.14% combined) confirmed that predictions "
    "rely primarily on physical crop phenology rather than spatial memorization, with Bounded Fourier coordinates contributing "
    "+0.91% under combined training. Finally, Focal Loss with auxiliary rice supervision (TriModal_Focal_AuxLoss) achieved the "
    "highest non-rice upland accuracy (65.28%, +5.37% above Gradient Boosting), whereas TriModal_Streamlined_160d achieved the "
    "highest Tri-Modal four-class test accuracy (79.53%) with a compact architecture suited for national-scale inference."
)

# 5. Enrich 4.4 SHAP discussion (P90) and embed Figures 2 & 3 before Conclusion (P92)
doc.paragraphs[90].text = (
    "To interpret variable contributions under the 161-variable setup, SHAP attributions were computed on the fixed holdout test "
    "set across all shallow and deep models (Table 6, Figure 2, Figure 3). Tree ensembles allocated the largest importance share "
    "to Sentinel-2 optical bands and indices (Gradient Boosting: 49.72%; Random Forest: 55.28%; Extra Trees: 62.24%), followed by "
    "Sentinel-1 SAR (17.98%–25.72%) and CHIRPS precipitation (11.74%–16.61%), with CHIRPS_m8, VH_m11, Slope, CHIRPS_m3, and DEM "
    "ranking highest in Gradient Boosting. In contrast, unstandardized 1D baselines (SVC, CNN1D, CNN1D-LSTM-Attention) were "
    "heavily dominated by large-magnitude topographic and rainfall features (CHIRPS + Topography + SAR > 76%–94%) while "
    "under-utilizing optical indices (0.26%–8.54%). By decoupling modalities into dedicated branches, Tri-Modal KAN-Mamba "
    "balanced Sentinel-1 SAR (43.75%; led by VH_m11, VH_m1, VH_m10), Sentinel-2 optical bands and indices (36.83%), topography "
    "(8.34%; Slope 6.75%), and geographic coordinates (6.08%; Longitude 3.51%, Latitude 2.58%). This complementary modality "
    "reliance—optical-dominant in Gradient Boosting versus SAR- and phenology-balanced in Tri-Modal KAN-Mamba—explains "
    "Tri-Modal's advantage over 1D deep baselines and its superior performance on minority non-rice upland crops."
)

conc_para = doc.paragraphs[92]
fig2_path = os.path.join(SHAP_DIR, "shap_modality_comparison.png")
fig3_path = os.path.join(SHAP_DIR, "shap_per_model_top15.png")

if os.path.exists(fig2_path):
    p_img2 = conc_para.insert_paragraph_before()
    p_img2.add_run().add_picture(fig2_path, width=Inches(6.2))
    p_cap2 = conc_para.insert_paragraph_before("Figure 2. Modality-level SHAP importance (% of total |SHAP|) across shallow and deep learning models (161 variables).")
    p_cap2.runs[0].italic = True

if os.path.exists(fig3_path):
    p_img3 = conc_para.insert_paragraph_before()
    p_img3.add_run().add_picture(fig3_path, width=Inches(6.4))
    p_cap3 = conc_para.insert_paragraph_before("Figure 3. Top-15 most influential individual variables per model from SHAP analysis across Gradient Boosting, Random Forest, CNN1D-LSTM-Attention, and Tri-Modal KAN-Mamba.")
    p_cap3.runs[0].italic = True

doc.save(DOC_PATH)
print("Successfully updated Results and Discussion + embedded SHAP figures in AE_Draft_Paper.docx!")
