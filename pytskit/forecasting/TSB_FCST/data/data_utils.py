import os
import glob
import json

import numpy as np
import pandas as pd

from pathlib import Path
from typing import Any, Dict, Iterable, List



def load_config(config_path: str | Path) -> Dict[str, Any]:
    """Load a JSON configuration file."""
    with open(config_path, "r") as f:
        return json.load(f)


def find_dataset_config(dataset_name: str, dataset_configs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Find the dataset configuration by name."""
    for cfg in dataset_configs:
        if str(cfg.get("dataset", "")).lower() == str(dataset_name).lower():
            return cfg
    raise ValueError(f"Dataset '{dataset_name}' not found in configuration")


# def find_model_config(model_name: str, model_configs: List[Dict[str, Any]]) -> Dict[str, Any]:
#     """Find the model configuration by name."""
#     for cfg in model_configs:
#         if str(cfg.get("model", "")).lower() == str(model_name).lower():
#             return cfg
#     raise ValueError(f"Model '{model_name}' not found in configuration")


def find_model_config(model_name: str, model_configs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Find the model configuration by name or alias."""
    key = str(model_name).lower()
    key = key.replace("-", "_")
    for cfg in model_configs:
        model_key = str(cfg.get("model", "")).lower()
        aliases = [a.lower() for a in cfg.get("aliases", [])]

        if key == model_key or key in aliases:
            return cfg
    raise ValueError(f"Model '{model_name}' not found in configuration")

def parse_key_value(param_str: str) -> tuple[str, Any]:
    """Parse a single 'key=value' string into (key, typed value)."""
    if "=" not in param_str:
        raise ValueError(f"Invalid parameter format: {param_str}. Expected key=value")
    key, value = param_str.split("=", 1)
    v = value.strip()
    # bool
    if v.lower() in ("true", "false"):
        return key, (v.lower() == "true")
    # int / float
    try:
        if "." in v:
            return key, float(v)
        return key, int(v)
    except ValueError:
        return key, value


def parse_params_to_dict(params_list: Iterable[str] | None) -> Dict[str, Any]:
    """Convert a list of 'key=value' strings to a dictionary with proper typing."""
    out: Dict[str, Any] = {}
    if not params_list:
        return out
    for p in params_list:
        k, v = parse_key_value(p)
        out[k] = v
    return out


def apply_overrides(config: Dict[str, Any], overrides: Dict[str, Any] | None) -> Dict[str, Any]:
    """Apply a dictionary of overrides on top of a base config."""
    if not overrides:
        return config
    updated = dict(config)
    for k, v in overrides.items():
        updated[k] = v
    return updated


def get_csv_files(data_path: str) -> List[str]:
    """Return all CSV files under a directory, sorted."""
    csv_files = glob.glob(os.path.join(data_path, "*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {data_path}")
    return sorted(csv_files)


def load_and_concat_csv(csv_files: List[str]) -> pd.DataFrame:
    """
    Load multiple CSV files and concatenate them into a single DataFrame.

    - Each file gets an `id` equal to its base file name (without extension).
    - Keeps the original 'date' and 'data' columns.
    - Preserves other columns if present (e.g., 'cols' for multivariate).
    - Sorts by ['id','date','cols'] if 'cols' exists, otherwise by ['id','date'].
    - Ensures 'id' is the left-most column.

    Args:
        csv_files (List[str]): list of CSV file paths.

    Returns:
        pd.DataFrame: concatenated DataFrame with ['id','date','data', ...].
    """
    if not csv_files:
        raise ValueError("No CSV files provided")

    dfs = []
    for path in csv_files:
        df = pd.read_csv(path)
        if "date" not in df.columns or "data" not in df.columns:
            raise ValueError(f"File {path} missing required columns ['date','data']")
        df = df.copy()
        df["id"] = os.path.splitext(os.path.basename(path))[0]  # use file name as id
        dfs.append(df)

    out_df = pd.concat(dfs, ignore_index=True)
    out_df["date"] = pd.to_datetime(out_df["date"])

    # sort by id, date, cols (if available)
    sort_cols = ["id", "date"] + (["cols"] if "cols" in out_df.columns else [])
    out_df = out_df.sort_values(sort_cols).reset_index(drop=True)

    # reorder columns: id always first
    cols = ["id"] + [c for c in out_df.columns if c != "id"]
    out_df = out_df[cols]

    return out_df


def split_time(data_df, ratio=0.2, seq_len=0):

    """Split data based on the ratio and sequence length."""

    # make sure it's ordered by the datetime
    # otherwise it could be all X rows from one variable/feature
    data_df['date'] = pd.to_datetime(data_df['date'])
    data_df = data_df.sort_values(by=['date', 'cols']).reset_index(drop=True)

    num_feature = len(data_df.cols.unique())
    num_timestep = len(data_df.date.unique())

    if ratio < 0 :
        raise ValueError(f"Invalid ratio < 0: ratio={ratio}")
    elif ratio < 1:
        index = int(num_timestep*ratio) * num_feature
        split_time_step = num_timestep - int(num_timestep*ratio)
    elif ratio > 1:
        ratio = int(ratio)
        index = ratio * num_feature
        split_time_step = num_timestep - ratio

    if seq_len is None:
        return data_df.iloc[:-index, :], data_df.iloc[:, :], split_time_step

    elif len(data_df) - index < seq_len * num_feature:
        raise ValueError(f"Not enough data for sequence length of {seq_len}.")

    return data_df.iloc[:-index, :], data_df.iloc[-index-seq_len*num_feature:, :]


def index_multivariate_data_by_date(data):
    """
    Processes a CSV file containing multivariate time series data in a specific format.

    Parameters:
    - data: pd.DataFrame for the data

    Returns:
    - pd.DataFrame: A DataFrame with dates as the index and measurements as columns.
    """
    
    data['date'] = pd.to_datetime(data['date'])
    data.set_index('date', inplace=True)

    pivoted_data = data.pivot(columns='cols', values='data')
    # convert non numeric values to Nan
    pivoted_data = pivoted_data.apply(pd.to_numeric, errors='coerce')
    # handle missing values
    pivoted_data.ffill(inplace=True)
    pivoted_data.bfill(inplace=True)
    # remove column if all values are Nan
    pivoted_data = pivoted_data.dropna(axis=1, how='all')            
    return pivoted_data


def calculate_sampling_rate(num_timesteps, dataset_name):

    if num_timesteps < 100:
        sampling_rate = 0.5

    elif num_timesteps > 100 and num_timesteps < 500:
        sampling_rate = 0.1

    elif num_timesteps > 500 and num_timesteps < 1000:
        sampling_rate = 0.05
    else:
        sampling_rate = 0.01

    if dataset_name in ['ETTH1', 'ETTH2', 'australian_tourism', 'gefcom2012_wind', 'ILY']: #['ETTH1', 'ETTH2', 'australian_tourism', 'gefcom2012_wind', 'ILY', 'NN5', 'Pedestrian Counts', 'Sunspot', 'UberTLC_daily', 'us_gasoline']:
        sampling_rate = 1.0

    return sampling_rate
