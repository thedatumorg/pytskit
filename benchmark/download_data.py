"""Download example datasets for the forecasting benchmark.

pytskit does not ship datasets. This script downloads them from their original source and writes them in the
format of ``benchmark/fcst_bench.py``: one CSV per series with the columns ``date``, ``data`` and ``cols``.

    python benchmark/download_data.py              # all datasets
    python benchmark/download_data.py ETTH1        # one dataset

Then, for example:

    python benchmark/fcst_bench.py --dataset ETTH1 --model dlinear \\
        --dataset-path pytskit/forecasting/Datasets/TSB-Forecasting-M

Please check the licence of each dataset before you use it.
"""

import argparse
import io
import os
import urllib.request

import pandas as pd

ETT = "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/{}.csv"
ETT_INFO = "Electricity Transformer Temperature (Zhou et al., AAAI 2021), CC BY-ND 4.0, https://github.com/zhouhaoyi/ETDataset"

# name in dataset_config.json -> (folder, file, url, source)
DATASETS = {
    "ETTH1": ("TSB-Forecasting-M/ETTH1", "ETTh1.csv", ETT.format("ETTh1"), ETT_INFO),
    "ETTH2": ("TSB-Forecasting-M/ETTH2", "ETTh2.csv", ETT.format("ETTh2"), ETT_INFO),
}

DEFAULT_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pytskit", "forecasting", "Datasets")


def to_long(wide):
    """One row per date and column, sorted by date and column name."""
    long = wide.melt(id_vars="date", var_name="cols", value_name="data")
    return long.sort_values(["date", "cols"], kind="stable")[["date", "data", "cols"]]


def download(name, root):
    folder, file, url, source = DATASETS[name]
    path = os.path.join(root, folder, file)
    if os.path.exists(path):
        print(f"{name}: already at {path}")
        return path
    print(f"{name}: downloading {url}")
    print(f"  source: {source}")
    with urllib.request.urlopen(url, timeout=60) as response:
        wide = pd.read_csv(io.BytesIO(response.read()))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    to_long(wide).to_csv(path, index=False, lineterminator="\r\n")
    print(f"  saved to {path}")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*", choices=[[], *DATASETS], help="datasets to download (default: all)")
    parser.add_argument("--root", default=DEFAULT_ROOT, help="folder that contains TSB-Forecasting-M and -U")
    args = parser.parse_args()
    for name in args.names or DATASETS:
        download(name, args.root)


if __name__ == "__main__":
    main()
