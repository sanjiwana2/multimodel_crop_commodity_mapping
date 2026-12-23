# System & Software Requirements

## 1. Python & Environment
- **Python:** `>= 3.10` (tested on Python `3.11`)
- **Package Manager:** `pip` or `conda` / `uv`

---

## 2. Hardware Recommendations
- **Shallow & Multimodal Deep Models (`GB-208`, `MM-GeoMoE-208`):**
  - Runs efficiently on **CPU** (multi-core x86_64) or **CUDA GPU**.
  - RAM: `>= 8 GB`.
- **Tabular Foundation & Hybrid Models (`MM-TabPFN-208`, `MM-TabFuse-208`, `MM-GeoTabPFN-208`):**
  - **Recommended:** NVIDIA GPU with `>= 8 GB` VRAM (`CUDA >= 11.8` / `12.x`) for practical point and wall-to-wall raster inference.
  - **CPU fallback:** Supported (`inference_precision="auto"`), though inference latency is substantially higher for large support sets or full raster tiles.
  - RAM: `>= 16 GB` recommended for raster tile processing.

---

## 3. Python Dependencies

Install all required packages from [`requirements.txt`](requirements.txt):

```bash
pip install -r requirements.txt
```

| Package | Minimum Version | Purpose |
| :--- | :--- | :--- |
| `numpy` | `>= 1.24` | Array operations & feature engineering |
| `pandas` | `>= 2.0` | Tabular sample loading & summary exports |
| `scipy` | `>= 1.10` | Savitzky–Golay temporal gap-filling & signal metrics |
| `scikit-learn` | `>= 1.3` | Shallow baselines (`GB-208`, `RF`, `ET`, `SVM`), K-Means, CV splits |
| `joblib` | `>= 1.3` | Serialization of preprocessing & shallow model artifacts |
| `torch` | `>= 2.5` | `MM-GeoMoE-208`, FastKAN, Mamba-3, adaptive fusion gates |
| `tabpfn` | `>= 10.0` | `TabPFN v3.5` tabular foundation model & `MM-GeoTabPFN-208` |
| `rasterio` | `>= 1.3` | Reading/writing GeoTIFF tiles in `predict_raster.py` |
| `matplotlib` | `>= 3.7` | Result & ablation visualization |
| `shap` | `>= 0.44` | Feature/modality attribution utilities |

*(For inference-only deployment using the 5-model package, [`inference_v6_5models/requirements.txt`](inference_v6_5models/requirements.txt) lists the minimal runtime dependencies.)*

---

## 4. External Weights & Data Setup (Not Included)
Because field survey data and pretrained checkpoints are excluded from this repository:
1. Obtain the `TabPFN v3.5` checkpoint (`tabpfn-v3.5-20260909.safetensors`) via the official `tabpfn` distribution / Hugging Face and place it under `inference_v6_5models/weights/tabpfn/`.
2. Place authorized training tables under `Data/` and trained fold checkpoints (available upon request by emailing `sanjiwana.arjasakusuma@ugm.ac.id`) under `inference_v6_5models/weights/` before running training or inference scripts.
