import os
import sys
import argparse
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window
from rasterio.warp import transform as rio_transform

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)
CODE_DIR = os.path.join(BASE_DIR, "code")
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)
SRC_DIR = os.path.join(CODE_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from run_controlled_benchmark_161 import FEAT_COLS_161
from predict import ALL_MODELS, predict as predict_df


def compute_lat_lon_grid(src, window: Window):
    rows, cols = np.meshgrid(
        np.arange(window.row_off, window.row_off + window.height),
        np.arange(window.col_off, window.col_off + window.width),
        indexing="ij",
    )
    xs, ys = rasterio.transform.xy(src.transform, rows.ravel(), cols.ravel())
    if src.crs and str(src.crs).upper() != "EPSG:4326":
        lons, lats = rio_transform(src.crs, "EPSG:4326", xs, ys)
    else:
        lons, lats = xs, ys
    return np.asarray(lats, dtype=np.float32), np.asarray(lons, dtype=np.float32)


def run_raster_inference(
    input_tif: str,
    output_tif: str,
    model_name: str = "mm_tabfuse_208",
    probs_tif: str = None,
    mask_tif: str = None,
    tile_size: int = 256,
    chunk_size: int = 1024,
    folds: str = "1",
    interpolate: bool = True,
):
    with rasterio.open(input_tif) as src:
        nbands = src.count
        if nbands not in (159, 161):
            raise ValueError(f"Expected 159 or 161 bands, got {nbands} in {input_tif}")

        profile = src.profile.copy()
        out_profile = profile.copy()
        out_profile.update(count=1, dtype="uint8", nodata=255, compress="lzw")

        if probs_tif:
            prob_profile = profile.copy()
            prob_profile.update(count=4, dtype="float32", nodata=-9999.0, compress="lzw")

        os.makedirs(os.path.dirname(os.path.abspath(output_tif)), exist_ok=True)
        msk_src = rasterio.open(mask_tif) if mask_tif else None
        dst_prob = rasterio.open(probs_tif, "w", **prob_profile) if probs_tif else None

        with rasterio.open(output_tif, "w", **out_profile) as dst:
            for row_off in range(0, src.height, tile_size):
                win_h = min(tile_size, src.height - row_off)
                for col_off in range(0, src.width, tile_size):
                    win_w = min(tile_size, src.width - col_off)
                    window = Window(col_off, row_off, win_w, win_h)
                    block = src.read(window=window).astype(np.float32)

                    if src.nodata is not None:
                        valid = ~np.all(block == src.nodata, axis=0)
                    else:
                        valid = ~np.all(np.isnan(block), axis=0)

                    if msk_src is not None:
                        m = msk_src.read(1, window=window)
                        valid = valid & (m > 0)

                    out_cls = np.full((win_h, win_w), 255, dtype=np.uint8)
                    out_prb = np.full((4, win_h, win_w), -9999.0, dtype=np.float32)

                    flat_valid = valid.ravel()
                    if np.any(flat_valid):
                        data_2d = block.reshape(nbands, -1).T[flat_valid]
                        if nbands == 159:
                            lats, lons = compute_lat_lon_grid(src, window)
                            data_2d = np.column_stack([data_2d, lats[flat_valid], lons[flat_valid]])

                        df_tile = pd.DataFrame(data_2d, columns=FEAT_COLS_161)
                        res = predict_df(df_tile, model_name=model_name, interpolate=interpolate, folds=folds, chunk_size=chunk_size)

                        cls_flat = out_cls.ravel()
                        cls_flat[flat_valid] = res["pred_id"].values.astype(np.uint8)
                        out_cls = cls_flat.reshape(win_h, win_w)

                        if dst_prob is not None:
                            prb_flat = out_prb.reshape(4, -1)
                            prb_flat[:, flat_valid] = res[["prob_Rice", "prob_Maize", "prob_Sugarcane", "prob_Other"]].values.T.astype(np.float32)
                            out_prb = prb_flat.reshape(4, win_h, win_w)

                    dst.write(out_cls, 1, window=window)
                    if dst_prob is not None:
                        dst_prob.write(out_prb, window=window)

        if msk_src is not None:
            msk_src.close()
        if dst_prob is not None:
            dst_prob.close()

    print(f"Saved GeoTIFF prediction ({model_name}) to {output_tif}")


def main():
    parser = argparse.ArgumentParser(description="v6 5-Model GeoTIFF Raster Inference")
    parser.add_argument("--input", required=True, help="Input GeoTIFF (161 bands or 159 without lat/lon)")
    parser.add_argument("--output", required=True, help="Output GeoTIFF path (or directory when --model all)")
    parser.add_argument("--probs-out", default=None, help="Optional 4-band probability GeoTIFF path")
    parser.add_argument("--mask", default=None, help="Optional binary crop mask GeoTIFF (>0 predicted)")
    parser.add_argument("--model", default="mm_tabfuse_208", choices=ALL_MODELS + ["all"])
    parser.add_argument("--folds", default="1", choices=["1", "all"], help="1 (fast) or all (5-fold ensemble)")
    parser.add_argument("--tile-size", type=int, default=256)
    parser.add_argument("--chunk-size", type=int, default=1024)
    parser.add_argument("--no-interpolate", action="store_true")
    args = parser.parse_args()

    if args.model == "all":
        os.makedirs(args.output, exist_ok=True)
        stem = os.path.splitext(os.path.basename(args.input))[0]
        for m in ALL_MODELS:
            out_tif = os.path.join(args.output, f"{stem}_{m}_class.tif")
            prb_tif = os.path.join(args.output, f"{stem}_{m}_probs.tif") if args.probs_out else None
            run_raster_inference(
                input_tif=args.input, output_tif=out_tif, model_name=m,
                probs_tif=prb_tif, mask_tif=args.mask, tile_size=args.tile_size,
                chunk_size=args.chunk_size, folds=args.folds, interpolate=not args.no_interpolate,
            )
    else:
        run_raster_inference(
            input_tif=args.input, output_tif=args.output, model_name=args.model,
            probs_tif=args.probs_out, mask_tif=args.mask, tile_size=args.tile_size,
            chunk_size=args.chunk_size, folds=args.folds, interpolate=not args.no_interpolate,
        )


if __name__ == "__main__":
    main()
