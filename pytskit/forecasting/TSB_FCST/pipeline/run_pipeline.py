import os
import json
import torch
import random
import traceback
import numpy as np
import pandas as pd

from datetime import datetime

from pathlib import Path
from typing import Any, Dict

from ..data.data_utils import (
    load_config,
    find_dataset_config,
    find_model_config,
    parse_params_to_dict,
    apply_overrides,
    get_csv_files,
    load_and_concat_csv
)

from .pipeline_strategy import make_pipeline_simple

from ..backends.sequential import SequentialBackend
from ..forecaster.factory import create_forecaster, get_model_family

def _set_seed(seed: int):
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def run_forecasting(
    dataset_name: str,
    model_name: str,
    dataset_path: str | None,
    output_dir: str,
    *,
    dataset_overrides: Dict[str, Any],
    model_overrides: Dict[str, Any],
    eval_overrides: Dict[str, Any],
    ERROR_PATH: str,
    EVAL_TYPE: str,
    SEED: int,
    CUDA_DEVICE: str,
    NUM_THREAD: int,
    CONFIG_DIR: str,     
    PIPELINE_STRATEGY: str      
):
    """
    Running evaluation for forecasting models.
    """

    _set_seed(SEED)
    #### load configs ####
    config_dir = Path(CONFIG_DIR)
    dataset_cfg_path = config_dir / "dataset_config.json"
    model_cfg_path   = config_dir / "model_config.json"
    eval_cfg_path    = config_dir / "eval_config.json"

    dataset_configs = load_config(dataset_cfg_path)
    model_configs   = load_config(model_cfg_path)
    eval_config     = load_config(eval_cfg_path)

    dataset_config = find_dataset_config(dataset_name, dataset_configs)
    model_config   = find_model_config(model_name, model_configs)

    dataset_config = apply_overrides(dataset_config, dataset_overrides)
    model_config   = apply_overrides(model_config,   model_overrides)
    eval_config    = apply_overrides(eval_config,    eval_overrides)

    print("\n=== RESOLVED DATASET CONFIG ===")
    print(json.dumps(dataset_config, indent=2))
    print("\n=== RESOLVED MODEL CONFIG ===")
    print(json.dumps(model_config, indent=2))
    print("\n=== RESOLVED EVAL CONFIG ===")
    print(json.dumps(eval_config, indent=2))

    try:

        #### load data ####
        data_path = dataset_config.get('path')
        if dataset_path:   # CLI override for base folder
            # keep original leaf (if any) but point to new base dir
            if data_path:
                base_name = os.path.basename(data_path.rstrip("/"))
                data_path = os.path.join(dataset_path, base_name)
            else:
                data_path = dataset_path
            dataset_config['path'] = data_path

        if not data_path:
            raise ValueError("Dataset path is empty after overrides.")
        
        if "test_ratio" in dataset_config.keys():
            val_ratio = test_ratio = dataset_config["test_ratio"]
            eval_config["val_ratio"] = val_ratio
            eval_config["test_ratio"] = test_ratio
        

        csv_files = get_csv_files(data_path)
        
        print(f"\nFound {len(csv_files)} CSV file(s) under: {data_path}")
        for i, p in enumerate(csv_files):  # preview up to 10
            print(pd.read_csv(p).shape)

        full_df = load_and_concat_csv(csv_files)
        n_ids, n_rows = full_df["id"].nunique(), len(full_df)
        num_features = full_df['cols'].nunique()

        # sequence/label/prediction length
        seq_len  = int(dataset_config.get("sequence_length", 96))
        pred_len = int(dataset_config.get("horizon", 24))
        label_len = model_config.get("label_len", 0.5)

        if label_len <= 1 and label_len > 0:
            label_len = int(seq_len * label_len)
        else:
            label_len = 0

        # 6) backend + forecaster
        backend = SequentialBackend()
        
        # count features per id (fix BUG: previously only count the unique value in 'cols', while series' features may differ)
        feat_counts = full_df.groupby("id")["cols"].nunique()

        # make sure all ids have the same number
        assert feat_counts.nunique() == 1, \
            f"Inconsistent number of features per id: {feat_counts.to_dict()}"

        # global number of features
        num_features = int(feat_counts.iloc[0])

        # set up evaluation type (rolling or non-rolling)
        if EVAL_TYPE.lower() in ["non-rolling", "non_rolling"]:
            eval_config["test_ratio"] = dataset_config.get("horizon", 6)
        
        model_kwargs = {
            "seq_len": seq_len,
            "label_len": label_len,
            "pred_len": pred_len,
            "num_features": num_features,
            "device": model_config.get("device", None),
            "inverse": bool(model_config.get("inverse", False)),
            "model_config": model_config,
            "dataset_config": dataset_config,
            "sampling": eval_config['rolling'].get("sampling", "none"),
            "sampling_rate": float(eval_config['rolling'].get("sampling_rate", 1.0)),
        }
        model_kwargs["model_config"].update({k: v for k, v in model_overrides.items()
                                            if k not in {"seq_len","pred_len","label_len"}})
        
        # create_forecaster
        forecaster = create_forecaster(model_config["model"], **model_kwargs)

        model_family = get_model_family(model_config["model"])

        pipe = make_pipeline_simple(
            pipeline_type=PIPELINE_STRATEGY,
            forecaster=forecaster,
            dataset_config=dataset_config,   # <-- dataset-only
            eval_config=eval_config,         # <-- eval-only
            model_family=model_family,
            metrics=None,              # or None to use defaults
        )

        results = pipe.run(
            full_df,
            dataset_name=dataset_name,
            model_name=model_name,
            output_dir=output_dir,
            seed=SEED
        )

    except Exception as e:
        print(f"Error processing dataset: {dataset_name}, model {model_name}")
        traceback.print_exc()

        if ERROR_PATH is None or not ERROR_PATH.endswith("csv"):

            ERROR_PATH = "./error_log/error_bug.csv"

        ERROR_dir = os.path.dirname(ERROR_PATH)
        os.makedirs(ERROR_dir, exist_ok=True)
        
        error_details = {
                "dataset": dataset_name,
                "model": model_name,
                "hyperparams": model_config,
                "exception": str(e) + "trace: " + str(traceback.extract_tb(e.__traceback__)),
                "timestamp": datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            }
        error_df = pd.DataFrame([error_details])
        # Check whether the file exists
        write_header = not os.path.exists(ERROR_PATH)
        error_df.to_csv(ERROR_PATH, mode='a', header=write_header, index=False)  
        print( traceback.extract_tb(e.__traceback__))



    

    