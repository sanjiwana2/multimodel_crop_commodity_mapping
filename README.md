# Exploring Shallow, Deep Multimodal, and Foundation Models with Geographic Mixture-of-Experts for Crop Commodity Mapping in Indonesia

This repository contains the source code, model architectures, training/benchmarking pipelines, ablation scripts, and 5-model inference package for national-scale crop commodity mapping (**Rice**, **Maize**, **Sugarcane**, and **Other**) across Indonesia using multisource remote sensing predictors (**Sentinel-2**, **Sentinel-1 SAR**, **CHIRPS**, **SRTM**, and **47 derived phenology descriptors**).

> **Data & Weights Notice:** Field survey datasets, geospatial rasters, and trained model weights are **excluded** from this repository due to data-sharing restrictions. Only source code, model definitions, and inference pipelines are provided.

---

## Repository Structure

```text
.
├── models/                       # Core neural & hybrid fusion architectures
│   ├── compact_geomoe_208.py     # MM-GeoMoE-208 (5-branch FastKAN + Mamba-3 + Top-2 Geographic MoE)
│   ├── adaptive_fusion.py        # Sample- and class-adaptive gating (2-way & 3-way fusion)
│   └── tri_modal_kan_mamba.py    # Tri-modal KAN-Mamba architecture
├── Reference/                    # Custom neural building blocks
│   ├── fastKAN.py                # Fast Kolmogorov-Arnold Network (RBF-based)
│   ├── Mamba3.py                 # Mamba-3 selective state-space temporal block
│   └── mamba_wrapper.py          # Sequence wrapper utilities
├── src/                          # Data preprocessing, phenology, training & benchmarking
│   ├── data_utils.py             # Dataset cleaning & harmonization
│   ├── dataset.py                # PyTorch multimodal CommodityDataset
│   ├── phenology_features.py     # 47 physical phenology descriptors (harmonics, peaks, SAR flood dip)
│   ├── run_controlled_benchmark_161.py
│   └── ...
├── experimental/tabpfn_exp/      # TabPFN v3.5, MM-GeoTabPFN, hybrid fusion & Shapley ablation scripts
│   ├── run_all_tabpfn_nest16_classbal.py
│   ├── run_geomoe_tabpfn.py
│   ├── run_l6_tabpfn_fusion.py
│   └── run_modality_ablation_shapley.py
├── inference_v6_5models/         # Inference pipeline for the 5 representative models
│   ├── predict.py                # Point/table inference (GB-208, MM-GeoMoE-208, MM-TabPFN-208, MM-TabFuse-208, MM-GeoTabPFN-208)
│   ├── predict_raster.py         # Wall-to-wall GeoTIFF tile inference
│   └── code/                     # Self-contained inference dependencies
├── results/                      # Aggregated benchmark, ablation, Shapley & timing summary tables (no raw data)
├── figures/                      # Architecture, benchmark progression, ablation & inference map figures
├── requirement.md                # Detailed hardware, Python & package requirements
├── requirements.txt
├── CITATION.cff                  # Citation metadata
└── LICENSE                       # MIT License
└── .gitignore
```

---

## Evaluated Model Families

1. **Shallow Learning (`SL`):** Random Forest, Extra Trees, Support Vector Machine, and Gradient Boosting (`GB-208`).
2. **Multimodal Deep Learning (`MM-DL`):** `MM-GeoMoE-208` combining a FastKAN spectral–radar encoder, Mamba-3 temporal encoder, Fourier environmental–spatial branch, residual tabular skip, FastKAN phenology encoder, and a Top-2 `SpatialEnvRouter` over 4 geographic MLP experts.
3. **Tabular Foundation Model (`FM`):** Pretrained `TabPFN v3.5` (`n_estimators = 16`).
4. **Adaptive Hybrid & Geographic Foundation Models:**
   - **MM-TabFuse-208:** Sample- and class-adaptive fusion of `TabPFN v3.5` and `MM-GeoMoE-208`.
   - **MM-TriFuse-208:** Three-way adaptive fusion of `GB-208`, `MM-GeoMoE-208`, and `TabPFN v3.5`.
   - **MM-GeoTabPFN-208:** Global `MM-TabPFN` fused with 4 class-balanced regional `R-GeoTabPFN` experts via `SpatialEnvRouter` and a sample-class adaptive gate.

---

## Installation

```bash
python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

---

## Usage (With Authorized Local Data & Weights)

1. Place authorized training CSVs in `Data/` (ignored by `.gitignore`).
2. Place trained model weights and TabPFN v3.5 checkpoint in `inference_v6_5models/weights/` (ignored by `.gitignore`).
3. **Run benchmarks / TabPFN + GeoTabPFN experiments:**
   ```bash
   python experimental/tabpfn_exp/run_all_tabpfn_nest16_classbal.py
   ```
4. **Run 5-model inference on tabular data or GeoTIFF tiles:**
   ```bash
   python inference_v6_5models/predict.py --help
   python inference_v6_5models/predict_raster.py --help
   ```

---

## Key Architectures & Results

### Model Architectures
![MM-GeoMoE-208 Architecture](figures/Figure_2_v6_MM_GeoMoE_clean.png)

![Hybrid and Geographic Foundation Fusion Architectures](figures/Figure_3_v6_Hybrid_Architectures_clean.png)

### Holdout Performance Progression & Ablation Summary
![Model Performance Progression](figures/Figure_4_v6_Progression.png)

![Controlled Ablation and Shapley Modality Attribution](figures/Figure_5_v6_Ablation_2x2.png)

### Wall-to-Wall 2024 Inference Map (Majalengka Regency, West Java)
![Majalengka 5-Model Wall-to-Wall Crop Classification](figures/Figure_7_v6_Majalengka_5models.png)

---

## Authors

**Sanjiwana Arjasakusuma**<sup>a,*</sup>, **Nur Laila Eka Utami**<sup>a</sup>, **Marzuki**<sup>b</sup>, **Maulydia Febrianti Pratiwi**<sup>b</sup>, **Tsamarah Huwaida**<sup>a</sup>, **Daniel Valerie Sahat Hutahaean**<sup>a</sup>, **Ageng Haryo Widagdo**<sup>a</sup>, **Maria Rini**<sup>c</sup>, **Ade Febri Sandhini**<sup>d</sup>, and **Ammar Abdul Aziz**<sup>e</sup>

- <sup>a</sup> Department of Geographic Information Science, Faculty of Geography, Universitas Gadjah Mada, Yogyakarta, Indonesia
- <sup>b</sup> Archindo Geointelligence, Yogyakarta, Indonesia
- <sup>c</sup> Indonesia Agrichemical Research Institute, PT Pupuk Indonesia (Persero), Jakarta, Indonesia
- <sup>d</sup> Department of Earth Technology, Vocational School, Universitas Gadjah Mada, Yogyakarta, Indonesia
- <sup>e</sup> School of Agriculture and Food Sustainability, The University of Queensland, Brisbane, Australia
- <sup>*</sup> Corresponding author: `sanjiwana.arjasakusuma@ugm.ac.id`

---

## Citation

If you use this code, please cite our software/manuscript (see [`CITATION.cff`](CITATION.cff)):

```bibtex
@software{arjasakusuma2026crop,
  author  = {Arjasakusuma, Sanjiwana and Utami, Nur Laila Eka and Marzuki and Pratiwi, Maulydia Febrianti and Huwaida, Tsamarah and Hutahaean, Daniel Valerie Sahat and Widagdo, Ageng Haryo and Rini, Maria and Sandhini, Ade Febri and Aziz, Ammar Abdul},
  title   = {Exploring Shallow, Deep Multimodal, and Foundation Models with Geographic Mixture-of-Experts for Crop Commodity Mapping in Indonesia},
  year    = {2026},
  url     = {https://github.com/sanjiwana2/multimodel_crop_commodity_mapping}
}
```

---

## Acknowledgements & Funding

The authors thank Universitas Gadjah Mada, especially the Research Directorate (Direktorat Penelitian) through the **Academic Excellence Scheme A (2026)** funding, and the participating partner institutions (**PT Pupuk Indonesia** and **Indonesian Agrichemical Research Institute (IARI)**) for supporting field data collection and computational experiments.

---

## License

This project is licensed under the MIT License — see [`LICENSE`](LICENSE) for details.
