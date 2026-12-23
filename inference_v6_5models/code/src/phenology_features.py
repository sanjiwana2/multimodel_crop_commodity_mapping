import numpy as np
import pandas as pd

MONTHS = [f"m{i}" for i in range(1, 13)]


def _get_series(df: pd.DataFrame, prefix: str) -> np.ndarray:
    cols = [f"{prefix}_{m}" for m in MONTHS]
    return np.column_stack([pd.to_numeric(df[c], errors="coerce").values for c in cols]).astype(np.float32)


def _harmonic_features(arr: np.ndarray, prefix: str) -> dict:
    t = np.arange(12, dtype=np.float32) * (2.0 * np.pi / 12.0)
    return {
        f"{prefix}_h_mean": np.nanmean(arr, axis=1),
        f"{prefix}_h_c1": np.nanmean(arr * np.cos(t)[None, :], axis=1),
        f"{prefix}_h_s1": np.nanmean(arr * np.sin(t)[None, :], axis=1),
        f"{prefix}_h_c2": np.nanmean(arr * np.cos(2 * t)[None, :], axis=1),
        f"{prefix}_h_s2": np.nanmean(arr * np.sin(2 * t)[None, :], axis=1),
    }


def extract_phenology_features(df: pd.DataFrame):
    """Extract 47 physically motivated phenology, SAR flooding, red-edge, and climate features."""
    ndvi = _get_series(df, "NDVI")
    ndwi = _get_series(df, "NDWI")
    vv = _get_series(df, "VV")
    vh = _get_series(df, "VH")
    b5 = _get_series(df, "B5")
    b7 = _get_series(df, "B7")
    b8a = _get_series(df, "B8A")
    chirps = _get_series(df, "CHIRPS")

    for arr in (ndvi, ndwi, vv, vh, b5, b7, b8a, chirps):
        med = np.nanmedian(arr, axis=1, keepdims=True)
        med = np.where(np.isnan(med), 0.0, med)
        mask = np.isnan(arr)
        arr[:] = np.where(mask, med, arr)

    feats = {}
    feats.update(_harmonic_features(ndvi, "ndvi"))
    feats.update(_harmonic_features(vv, "vv"))
    feats.update(_harmonic_features(vh, "vh"))

    ndvi_max = ndvi.max(axis=1)
    ndvi_min = ndvi.min(axis=1)
    ndvi_amp = ndvi_max - ndvi_min
    diff_ndvi = np.diff(ndvi, axis=1, prepend=ndvi[:, -1:])
    row_mean = ndvi.mean(axis=1, keepdims=True)
    num_peaks = ((ndvi > np.roll(ndvi, 1, axis=1)) & (ndvi >= np.roll(ndvi, -1, axis=1)) & (ndvi > row_mean)).sum(axis=1).astype(np.float32)

    feats.update({
        "ndvi_max": ndvi_max,
        "ndvi_min": ndvi_min,
        "ndvi_amp": ndvi_amp,
        "ndvi_auc": ndvi.sum(axis=1),
        "ndvi_peak_m": ndvi.argmax(axis=1).astype(np.float32) + 1.0,
        "ndvi_trough_m": ndvi.argmin(axis=1).astype(np.float32) + 1.0,
        "ndvi_greenup": diff_ndvi.max(axis=1),
        "ndvi_senesc": diff_ndvi.min(axis=1),
        "ndvi_num_peaks": num_peaks,
    })

    ratio_vh_vv = vh - vv
    feats.update({
        "vh_vv_mean": ratio_vh_vv.mean(axis=1),
        "vh_vv_min": ratio_vh_vv.min(axis=1),
        "vh_vv_max": ratio_vh_vv.max(axis=1),
        "vh_vv_amp": ratio_vh_vv.max(axis=1) - ratio_vh_vv.min(axis=1),
        "vv_min": vv.min(axis=1),
        "vv_min_m": vv.argmin(axis=1).astype(np.float32) + 1.0,
        "vv_amp": vv.max(axis=1) - vv.min(axis=1),
        "vh_min": vh.min(axis=1),
        "vh_min_m": vh.argmin(axis=1).astype(np.float32) + 1.0,
        "vh_amp": vh.max(axis=1) - vh.min(axis=1),
    })

    cire = np.clip((b7 / (np.abs(b5) + 1e-4)) - 1.0, -5.0, 20.0)
    ndre = np.clip((b8a - b5) / (np.abs(b8a + b5) + 1e-4), -1.0, 1.0)
    season_len = (ndvi > (ndvi_min[:, None] + 0.5 * ndvi_amp[:, None])).sum(axis=1).astype(np.float32)
    feats.update({
        "cire_mean": cire.mean(axis=1), "cire_max": cire.max(axis=1), "cire_amp": cire.max(axis=1) - cire.min(axis=1),
        "ndre_mean": ndre.mean(axis=1), "ndre_max": ndre.max(axis=1), "ndre_amp": ndre.max(axis=1) - ndre.min(axis=1),
        "ndwi_max": ndwi.max(axis=1), "ndwi_amp": ndwi.max(axis=1) - ndwi.min(axis=1),
        "ndvi_season_len": season_len,
    })

    wet_ndvi = np.where(chirps >= 100.0, ndvi, np.nan)
    wet_ndvi_mean = np.where(np.all(np.isnan(wet_ndvi), axis=1), ndvi.mean(axis=1), np.nanmean(wet_ndvi, axis=1))
    feats.update({
        "chirps_sum": chirps.sum(axis=1),
        "chirps_max": chirps.max(axis=1),
        "chirps_dry_months": (chirps < 60.0).sum(axis=1).astype(np.float32),
        "wet_ndvi_mean": wet_ndvi_mean,
    })

    df_out = pd.DataFrame(feats)
    return df_out.fillna(0.0).values.astype(np.float32), list(df_out.columns)
