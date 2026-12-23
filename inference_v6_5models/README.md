# `inference_v6_5models` — Self-Contained 5-Model Crop Commodity Inference Package

This folder contains everything needed to run **CSV** and **GeoTIFF raster** inference for the **5 selected models** from the v6 study:
- **3 Best Foundation / Hybrid Models** (`n_estimators = 16`, Class-Balanced GeoMoE)
- **1 Best Shallow Learning Model** (`GB-208`)
- **1 Best Deep Learning Model** (`MM-GeoMoE-208`)

---

## 1. Included Models (Holdout `n = 634`)

| `--model` | Manuscript Name | Family | Regime | 4C Test (%) | NR-3C (%) | Macro F1 | Compute Notes |
|---|---|---|---|---:|---:|---:|---|
| `mm_tabfuse_208` *(default)* | **MM-TabFuse-208** | Hybrid (`FM + MM-DL`) | Clean | **88.30** | 76.60 | 0.8287 | **#1 overall 4C**; GPU recommended |
| `mm_geotabpfn_208` | **MM-GeoTabPFN-208** | Geo-Foundation (`ClassBal`) | Clean | 88.11 | **78.02** | **0.8293** | **#1 NR-3C & Macro F1**; GPU recommended (~5× slower) |
| `mm_tabpfn_208` | **MM-TabPFN-208** | Foundation (`FM`) | Combined | 88.08 | 76.04 | 0.8262 | Fastest TabPFN option; GPU recommended |
| `gb_208` | **GB-208** | Shallow (`SL*`) | Combined | 85.11 | 65.66 | 0.7794 | Ultra-fast on CPU (~126k samples/s) |
| `mm_geomoe_208` | **MM-GeoMoE-208** | Deep (`MM-DL*`) | Combined | 81.99 | 67.74 | 0.7358 | Best standalone DL upland model (CPU or GPU) |

---

## 2. Environment Setup

```bash
pip install -r requirements.txt
```
*(Requires Python 3.10–3.11 and PyTorch with CUDA 12.x if running TabPFN models on GPU. No HuggingFace login or internet access is required—`weights/tabpfn/tabpfn-v3.5-20260909.safetensors` and all fold bundles are already included.)*

---

## 3. Required Input GeoTIFF Band Order (`161` bands, or `159` without `lat/lon`)

1. **Bands 1–120 (Sentinel-2, 10 variables × 12 months):**
   `m1_B2..m12_B2`, `m1_B3..m12_B3`, `m1_B4..m12_B4`, `m1_B5..m12_B5`, `m1_B6..m12_B6`, `m1_B7..m12_B7`, `m1_B8..m12_B8`, `m1_B8A..m12_B8A`, `m1_NDVI..m12_NDVI`, `m1_NDWI..m12_NDWI`
2. **Bands 121–144 (Sentinel-1 SAR):** `m1_VV..m12_VV`, `m1_VH..m12_VH`
3. **Bands 145–156 (CHIRPS Rainfall):** `m1_CHIRPS..m12_CHIRPS`
4. **Bands 157–159 (SRTM Terrain):** `DEM`, `Slope`, `Aspect`
5. **Bands 160–161 (Optional if 159 bands):** `lat`, `lon` *(automatically computed from GeoTIFF CRS/transform if omitted)*

---

## 4. How to Run Inference

### A. GeoTIFF Raster Inference
```bash
cd inference_v6_5models

# 1. Run #1 Overall Model (MM-TabFuse-208, fast single fold)
python predict_raster.py --input tile.tif --output out_tabfuse.tif --probs-out out_tabfuse_probs.tif --mask lbs_mask.tif --model mm_tabfuse_208 --folds 1

# 2. Run #1 Upland / F1 Model (MM-GeoTabPFN-208, Class-Balanced)
python predict_raster.py --input tile.tif --output out_geotabpfn.tif --mask lbs_mask.tif --model mm_geotabpfn_208 --folds 1

# 3. Run Fast CPU Shallow Model (GB-208, 5-fold ensemble)
python predict_raster.py --input tile.tif --output out_gb.tif --mask lbs_mask.tif --model gb_208 --folds all

# 4. Run ALL 5 MODELS at once into an output directory
python predict_raster.py --input tile.tif --output ./outputs_5models --probs-out yes --mask lbs_mask.tif --model all --folds 1
```

### B. CSV Point / Table Inference
```bash
python predict.py --input samples.csv --output predictions.csv --model mm_tabfuse_208 --folds all
```

---

## 5. Output Class Legend
- `0`: **Rice** (`Padi`)
- `1`: **Maize** (`Jagung`)
- `2`: **Sugarcane** (`Tebu`)
- `3`: **Other** (`Lainnya`)
- `255`: **NoData / Masked out**
