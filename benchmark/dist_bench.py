import argparse
import json
import time as tm
import numpy as np
import pandas as pd
import random
import sys
import os
import traceback
from sklearn.preprocessing import LabelEncoder
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from pytskit.transform.normalization import create_normalizer
from pytskit.utils.helpers.tools import create_directory
from pytskit.utils.data.dataset_factory import create_numpy_dataset
from pytskit.distance.method_factory import ALL_MEASURES

def load_measure_config(config_path):
    if config_path is None:
        return {}
    with open(config_path, "r") as f:
        return json.load(f)


def load_dataset(
    data_root: str,
    problem: str,
    normalization: str = "zscore",
):
    """
    Load real dataset using create_numpy_dataset and apply normalization.

    Returns
    -------
    X_all : np.ndarray, shape=(N, C, L)
        Multivariate time series batch (C=1 if univariate).
    y_all_enc : np.ndarray, shape=(N,)
        Encoded integer labels.
    ds_info : dict
        Dataset metadata.
    """
    module = "DistanceBenchmark"
    data_path = data_root
    print("[{}] Loading data".format(module))

    X_train, y_train, X_test, y_test = create_numpy_dataset(
        name=problem,
        path=data_path,
    )
    print("[{}] X_train: {}".format(module, X_train.shape))
    print("[{}] X_test:  {}".format(module, X_test.shape))

    # Use train split (can extend to train+test if you want)
    X_list = [X_train]
    y_list = [y_train]
    X_all = np.concatenate(X_list, axis=0)
    y_all = np.concatenate(y_list, axis=0)

    # Ensure (N, C, L) shape
    if X_all.ndim == 2:
        # (N, L) -> (N, 1, L)
        X_all = X_all[:, None, :]

    if normalization is not None and normalization.lower() != "none":
        print("[{}] Applying normalization: {}".format(module, normalization))
        normalizer, _ = create_normalizer(normalization, X_all)
        X_all = normalizer.transform(X_all)
    else:
        print("[{}] Skipping normalization (norm='{}')".format(module, normalization))

    label_encode = LabelEncoder()
    y_all_enc = label_encode.fit_transform(y_all)

    ds_info = {
        "n_series": X_all.shape[0],
        "n_channels": X_all.shape[1],
        "length": X_all.shape[2],
        "n_classes": len(label_encode.classes_),
        "classes": label_encode.classes_,
        "normalization": normalization,
    }

    print("=======================================================================")
    print("[{}] Dataset loaded".format(module))
    print("[{}] Problem: {}".format(module, problem))
    print("[{}] X_all shape: {} (N, C, L)".format(module, X_all.shape))
    print("[{}] #series: {}".format(module, ds_info["n_series"]))
    print("[{}] #channels: {}".format(module, ds_info["n_channels"]))
    print("[{}] length: {}".format(module, ds_info["length"]))
    print("[{}] #classes: {}".format(module, ds_info["n_classes"]))
    print("[{}] Label classes: {}".format(module, ds_info["classes"]))
    print("[{}] Normalization: {}".format(module, normalization))
    print("=======================================================================")

    return X_all, y_all_enc, ds_info


def sample_batch(X_all: np.ndarray, batch_size: int, rng: np.random.Generator):
    """
    Sample 2 * batch_size series from X_all and split into (X, Y).

    Parameters
    ----------
    X_all : np.ndarray, shape=(N, C, L)

    Returns
    -------
    X : np.ndarray, shape=(batch_size, C, L)
    Y : np.ndarray, shape=(batch_size, C, L)
    """
    n = X_all.shape[0]
    replace = 2 * batch_size > n
    idx = rng.choice(n, size=2 * batch_size, replace=replace)
    X = X_all[idx[:batch_size]]
    Y = X_all[idx[batch_size:]]
    return X, Y


def generate_labels(
    measure_name: str,
    batch_size: int,
    y_all: np.ndarray,
    rng: np.random.Generator,
):
    if "tloss" in measure_name:
        n = y_all.shape[0]
        replace = batch_size > n
        idx = rng.choice(n, size=batch_size, replace=replace)
        return y_all[idx]
    else:
        return None


def benchmark_measure(
    measure_name: str,
    data_root="/data/datasets/Univariate_ts/",
    problem="ArrowHead",
    batch_size=32,
    num_runs=5,
    normalization="zscore",
    seed=42,
    out_dir="results/distance/",
    measure_config=None,
    save_csv=False,
):
    module = "DistanceBenchmark"

    if measure_name not in ALL_MEASURES:
        raise ValueError(f"[{module}] measure '{measure_name}' not found in ALL_MEASURES")

    create_directory(out_dir)
    csv_path = os.path.join(out_dir, f"{measure_name}", f"{problem}", "distance_results.csv")
    create_directory(os.path.dirname(csv_path))


    X_all, y_all, ds_info = load_dataset(
        data_root=data_root,
        problem=problem,
        normalization=normalization,
    )

    print("=======================================================================")
    print(f"[{module}] Starting Distance Measure Benchmark")
    print("=======================================================================")
    print(f"[{module}] Data path: {data_root}")
    print(f"[{module}] Problem: {problem}")
    print(f"[{module}] Measure: {measure_name}")
    print(f"[{module}] Batch size: {batch_size}")
    print(f"[{module}] Runs: {num_runs}")
    print(f"[{module}] Output Dir: {out_dir}")
    print(f"[{module}] Normalization: {normalization}")
    print("=======================================================================")

    np.random.seed(seed)
    random.seed(seed)
    rng = np.random.default_rng(seed)

    fn = ALL_MEASURES[measure_name]
    extra_kwargs = measure_config.get(measure_name, {}) if measure_config else {}

    all_results = []

    for run in range(num_runs):
        print(f"\n[{module}] Run {run + 1}/{num_runs}")

        X, Y = sample_batch(X_all, batch_size, rng)
        y_labels = generate_labels(measure_name, batch_size, y_all, rng)

        start = tm.time()
        try:
            if y_labels is not None:
                dist = fn(X, Y, y_labels=y_labels, **extra_kwargs)
            else:
                dist = fn(X, Y, **extra_kwargs)

            elapsed = tm.time() - start

            if isinstance(dist, np.ndarray):
                summary = f"shape={dist.shape}, mean={float(np.mean(dist)):.4f}"
            else:
                summary = str(dist)

            print(f"  [{module}] '{measure_name}' finished in {elapsed:.6f} s | result: {summary}")

            run_result = {
                "run": run + 1,
                "measure": measure_name,
                "time_sec": elapsed,
                "batch_size": batch_size,
                "n_channels": ds_info["n_channels"],
                "length": ds_info["length"],
                "problem": problem,
                "normalization": normalization,
                "data_root": data_root,
            }

        except Exception as e:
            traceback.print_exc()
            print(f"  [{module}] !! Error in measure '{measure_name}': {e}")

            run_result = {
                "run": run + 1,
                "measure": measure_name,
                "time_sec": np.nan,
                "batch_size": batch_size,
                "n_channels": ds_info.get("n_channels", np.nan),
                "length": ds_info.get("length", np.nan),
                "problem": problem,
                "normalization": normalization,
                "data_root": data_root,
                "error": repr(e),
            }

        all_results.append(run_result)

    results_df = pd.DataFrame(all_results)

    # ---- summary ----
    print("\n=======================================================================")
    print(f"[{module}] Results Summary")
    print("=======================================================================")

    summary = {
        "measure": measure_name,
        "average_time": float(results_df["time_sec"].mean(skipna=True))
    }
    summary_df = pd.DataFrame([summary])
    print(summary_df.to_string(index=False))

    summary_df.to_csv(csv_path, index=False)

    return results_df, summary_df


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Distance measure benchmark (single measure)")
    parser.add_argument("-d", "--data", default="/data/datasets/Univariate_ts/", help="dataset root")
    parser.add_argument("-p", "--problem", default="ArrowHead", help="dataset/problem name")
    parser.add_argument("-m", "--measure", required=True, help="single measure name (e.g., dtw-d)")
    parser.add_argument("-b", "--batch_size", type=int, default=64)
    parser.add_argument("-r", "--runs", type=int, default=2)
    parser.add_argument("-n", "--norm", default="zscore")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_dir", default="results/distance/")
    parser.add_argument("--config", default=None, help="json/yaml measure config path (optional)")

    args = parser.parse_args()

    measure_cfg = load_measure_config(args.config) if args.config else None

    benchmark_measure(
        measure_name=args.measure,
        data_root=args.data,
        problem=args.problem,
        batch_size=args.batch_size,
        num_runs=args.runs,
        normalization=args.norm,
        seed=args.seed,
        out_dir=args.out_dir,
        measure_config=measure_cfg,
    )
