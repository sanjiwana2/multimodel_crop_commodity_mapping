import os
import argparse
import pandas as pd
import torch

from data_utils import clean_dataset
from train_engine import train_shallow_pipeline, train_deep_pipeline
from inference import CommodityInferenceEngine


def run_benchmark(
    csv_path: str,
    mode: str = "all",           # "shallow", "deep", or "all"
    output_dir: str = "benchmark_results",
    fast_mode: bool = True,
    deep_arch: str = "CNN1D",   # "CNN1D", "CNN1D_LSTM_ATT", or "all"
    hierarchical: bool = True,
    epochs: int = 5,
    force_cpu: bool = False
):
    os.makedirs(output_dir, exist_ok=True)
    split_file = os.path.join(output_dir, "spatial_kfold_splits.csv")

    print(f"\n========================================================")
    print(f"COMMODITY MAPPING BENCHMARK SUITE")
    print(f"Mode: {mode.upper()} | Fast: {fast_mode} | Hierarchical: {hierarchical}")
    print(f"Dataset: {csv_path}")
    print(f"========================================================")

    df = pd.read_csv(csv_path)
    df = clean_dataset(df)
    print(f"[INFO] Loaded clean dataset: {df.shape[0]} samples, {df.shape[1]} columns.")

    # 1. SHALLOW LEARNING
    if mode in ["shallow", "all"]:
        print("\n>>> STARTING SHALLOW LEARNING EXPERIMENTS >>>")
        shallow_out = os.path.join(output_dir, "shallow_models")
        train_shallow_pipeline(
            df=df,
            output_dir=shallow_out,
            n_splits=3 if fast_mode else 5,
            fast_mode=fast_mode,
            split_file=split_file
        )

        # Test inference with first trained fold of RandomForest
        rf_path = os.path.join(shallow_out, "RandomForest_fold1.joblib")
        if os.path.exists(rf_path):
            print("\n>>> TESTING INFERENCE ENGINE ON SHALLOW MODEL (RandomForest) >>>")
            inf = CommodityInferenceEngine(
                model_type="shallow",
                arch_name="RandomForest",
                checkpoint_path=rf_path
            )
            sample_df = df.head(10).copy()
            preds = inf.predict(sample_df)
            print(f"Inference on 10 samples successful! Predictions: {preds['commodity_names']}")

    # 2. DEEP LEARNING
    if mode in ["deep", "all"]:
        print("\n>>> STARTING DEEP LEARNING EXPERIMENTS >>>")
        deep_out = os.path.join(output_dir, "deep_models")
        architectures = ["CNN1D", "CNN1D_LSTM_ATT"] if deep_arch == "all" else [deep_arch]

        for arch in architectures:
            train_deep_pipeline(
                df=df,
                arch_name=arch,
                hierarchical=hierarchical,
                output_dir=deep_out,
                n_splits=3 if fast_mode else 5,
                epochs=epochs,
                batch_size=64,
                split_file=split_file,
                force_cpu=force_cpu
            )

            # Test inference on the trained deep model
            print(f"\n>>> TESTING INFERENCE ENGINE ON DEEP MODEL ({arch}) >>>")
            if hierarchical:
                s1_path = os.path.join(deep_out, f"{arch}_hierarki_s1_fold1.pth")
                s2_path = os.path.join(deep_out, f"{arch}_hierarki_s2_fold1.pth")
                if os.path.exists(s1_path) and os.path.exists(s2_path):
                    feat_cols_count = len([c for c in df.columns if c not in ["fid", "id", "Komoditas", "Latitude", "Longitude", "Kode", "label", "Interpolasi"]])
                    inf = CommodityInferenceEngine(
                        model_type="deep",
                        arch_name=arch,
                        stage1_path=s1_path,
                        stage2_path=s2_path,
                        input_size=feat_cols_count,
                        device="cpu" if force_cpu else "auto"
                    )
                    sample_df = df.head(10).copy()
                    preds = inf.predict(sample_df)
                    print(f"Hierarchical Inference on 10 samples successful! Predictions: {preds['commodity_names']}")
            else:
                pth_path = os.path.join(deep_out, f"{arch}_multiclass_fold1.pth")
                if os.path.exists(pth_path):
                    feat_cols_count = len([c for c in df.columns if c not in ["fid", "id", "Komoditas", "Latitude", "Longitude", "Kode", "label", "Interpolasi"]])
                    inf = CommodityInferenceEngine(
                        model_type="deep",
                        arch_name=arch,
                        checkpoint_path=pth_path,
                        input_size=feat_cols_count,
                        device="cpu" if force_cpu else "auto"
                    )
                    sample_df = df.head(10).copy()
                    preds = inf.predict(sample_df)
                    print(f"Multiclass Inference on 10 samples successful! Predictions: {preds['commodity_names']}")

    print("\n" + "="*50)
    print("ALL TESTS AND BENCHMARKS COMPLETED SUCCESSFULLY!")
    print(f"Artifacts and summaries are located in: {output_dir}")
    print("="*50)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test Shallow and Deep Learning Pipelines")
    parser.add_argument("--csv", type=str, default=r"Data/Sample komoditas lengkap tanpa interpolasi.csv", help="Dataset CSV path")
    parser.add_argument("--mode", type=str, default="all", choices=["shallow", "deep", "all"], help="Execution mode")
    parser.add_argument("--deep_arch", type=str, default="CNN1D", choices=["CNN1D", "CNN1D_LSTM_ATT", "all"], help="Deep learning architecture")
    parser.add_argument("--hierarchical", action="store_true", default=True, help="Use 2-stage hierarchical classification for deep learning")
    parser.add_argument("--fast", action="store_true", default=True, help="Fast mode with reduced folds and epochs for verification")
    parser.add_argument("--epochs", type=int, default=3, help="Number of epochs for deep learning")
    parser.add_argument("--output_dir", type=str, default="benchmark_results", help="Output directory")
    parser.add_argument("--force_cpu", action="store_true", default=False, help="Force CPU execution")
    args = parser.parse_args()

    run_benchmark(
        csv_path=args.csv,
        mode=args.mode,
        output_dir=args.output_dir,
        fast_mode=args.fast,
        deep_arch=args.deep_arch,
        hierarchical=args.hierarchical,
        epochs=args.epochs,
        force_cpu=args.force_cpu
    )
