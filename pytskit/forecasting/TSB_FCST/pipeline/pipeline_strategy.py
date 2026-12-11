# pipeline/pipeline_strategy.py
from __future__ import annotations
import os
import json
from dataclasses import dataclass
from typing import Any, Dict, Optional, List, Callable, Tuple
import time
import copy
import numpy as np
import pandas as pd

from ..data.data_utils import split_time, calculate_sampling_rate  # your existing helpers

from ..evaluate.eval_function import evaluate_model

from .pipeline_utils import check_tsb_data
from .normalizer import MultiSeriesNormalizer
from .rolling_strategy import RollingSampler

Metric = Callable[[np.ndarray, np.ndarray], float]

def _mse(y_true, y_pred) -> float:
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    return float(np.mean((y_true - y_pred) ** 2))

def _mae(y_true, y_pred) -> float:
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    return float(np.mean(np.abs(y_true - y_pred)))


def calculate_average_metrics(results):
    """Calculate average metrics across all files"""
    avg_metrics = {}
    if results:
        metrics_keys = next((r["metrics"].keys() for r in results if r and "metrics" in r), [])
        for key in metrics_keys:
            values = [r["metrics"].get(key, 0) for r in results if r and "metrics" in r and key in r["metrics"]]
            if values:
                avg_metrics[key] = float(sum(values) / len(values))
    return avg_metrics

def save_results(results, output_dir, dataset_name, model_name):
    """Save forecasting results to a JSON file"""
    class NumpyEncoder(json.JSONEncoder):
        def default(self, obj):
            if isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            return super(NumpyEncoder, self).default(obj)
    
    result_file = os.path.join(output_dir, f"{dataset_name}--{model_name}.json")
    with open(result_file, 'w') as f:
        json.dump(results, f, indent=2, cls=NumpyEncoder)
    
    print(f"Results saved to {result_file}")
    print(f"Processed {len(results['files_processed'])} files")
    print(f"Average metrics: {results['average_metrics']}")


@dataclass
class SingleSeriesPipeline:
    """
    Train-once single-series pipeline that accepts a FULL dataframe (multiple ids)
    and iterates internally over each id (series). Aggregates per-series results.

    Family-specific split policy:
      - DL:    split_time(..., seq_len=sequence_length)   # preserve context
      - stats: split_time(..., seq_len=None) -> also returns split_time_index

    Expected columns in `full_df`: ['id', 'date', 'y', (optional) 'cols', ...]
    """
    forecaster: Any           # returns a fresh forecaster per series
    dataset_config: Dict[str, Any]
    eval_config: Dict[str, Any]
    model_family: str = "dl"                        # "dl" | "stats"
    metrics: Optional[List[Metric]] = None
    backend: Any = None                             # reserved for future parallelization
    id_col: str = "id"
    date_col: str = "date"
    keep_predictions: bool = False                  # set True to store per-series y_pred/y_true

    def _infer_num_features(self, df: pd.DataFrame) -> int:
        return int(df["cols"].nunique()) if "cols" in df.columns else 1

    def _time_split(
        self, df: pd.DataFrame, test_ratio: float, seq_len: int
    ) -> Tuple[pd.DataFrame, pd.DataFrame, Optional[int]]:
        if str(self.model_family).lower() == "stats":
            train_val_df, test_df, split_idx = split_time(df, 
                                                          ratio=test_ratio, 
                                                          seq_len=None)
            return train_val_df, test_df, int(split_idx)
        else:
            train_val_df, test_df = split_time(df, 
                                               ratio=test_ratio, 
                                               seq_len=seq_len)
            return train_val_df, test_df, None
        
    def _get_split_ratio(self) -> None:

        # initialize the train/val/test ratio
        self.train_ratio = float(self.eval_config.get("train_ratio", 0.6))
        self.val_ratio  = float(self.eval_config.get("val_ratio", 0.2))
        self.test_ratio = float(self.eval_config.get("test_ratio", 0.2))

        # update val ratio for train/val split
        if self.val_ratio < 1:
            self.val_ratio = self.val_ratio / (self.train_ratio + self.val_ratio)
    
        return
    
    def _get_seq_len(self, ts_len) -> None:

        # get sequence length
        if str(self.model_family).lower() == "stats":
            self.seq_len = None
        else:
            self.seq_len = int(self.dataset_config.get("sequence_length", 96))
            self.seq_len = min(self.seq_len, ts_len)

    
    def run(
        self,
        full_df: pd.DataFrame,
        *,
        dataset_name: str,
        model_name: str,
        output_dir: Optional[str] = None,
        seed: Optional[int] = None,
        return_results: bool = True
    ) -> Dict[str, Any]:
        
        # initialize config and result dict
        num_features = self._infer_num_features(full_df)

        # save the raw forecaster
        self.forecaster_unfitted = copy.deepcopy(self.forecaster)

        all_results: Dict[str, Any] = {
            "dataset": dataset_name,
            "model": model_name,
            "seed": seed,
            "files_processed": [],        # here: series ids
            "total_train_time": 0.0,
            "total_test_time": 0.0,
            "per_file_results": [],       # per-series dicts
            "num_features": int(num_features)
        }

        # iterate each id (single-series per loop)
        series_ids = full_df[self.id_col].drop_duplicates().tolist()
        for i, sid in enumerate(series_ids):
            
            # reinitialize the forecaster for each series
            self.forecaster = copy.deepcopy(self.forecaster_unfitted)
            
            # load series data
            series_df = full_df[full_df[self.id_col] == sid].copy()

            if "etth" in sid.lower():
                series_df = series_df.iloc[:100800,:]
                print("Truncate the ETT data to be consistent with literature.")

            # check data to match TSB-FCST format
            series_df, meta_info = check_tsb_data(series_df, id_col='id')
            print(f"--- Running on {i}-th series: id={sid}, shape {series_df.shape} ---")

            print(series_df.tail(5))
            
            # fetch train/val/test ratio and seq_len
            self._get_split_ratio()
            ts_len = series_df['date'].nunique()
            self._get_seq_len(ts_len)

            # normalize the data (fit on train and transform entire series)
            normalizer = MultiSeriesNormalizer(scaler_type="standard") # pre-normalize for all methods
            series_df = normalizer.fit_transform(series_df, train_ratio=self.train_ratio)

            # split into train_val/test df
            train_val_df, test_df, split_idx = self._time_split(series_df,
                                                                self.test_ratio, 
                                                                self.seq_len)

            print("Splitting trainval and test data: ", train_val_df.shape, test_df.shape)

            sampling_rate = calculate_sampling_rate(ts_len, 
                                                    self.dataset_config.get("dataset"))

            self.forecaster.sampling_rate = sampling_rate # overwrite

            print(f"Tune sampling rate to {sampling_rate}")

            # train
            t0 = time.time()
            self.forecaster.fit(train_val_df, 
                                val_ratio=self.val_ratio,
                                norm=False)
            train_time = time.time() - t0

            # predict

            sampler = RollingSampler(mode="even", sampling_rate=sampling_rate)

            t1 = time.time()
            y_pred, y_true = self.forecaster.rolling_predict(test_df,
                                                     rolling_strategy=sampler,
                                                     norm=False,
                                                     return_type="dataframe")  # array or dataframe
            
            test_time = time.time() - t1

            # # return_type is array
            # metrics = evaluate_model(y_true, y_pred)

            # return_type is dataframe
            # feature columns (exclude id and fct)
            feat_cols = [c for c in y_pred.columns if c not in ("id", "fct", "date")]
            preds_arr = np.stack([np.stack(y_pred[c].to_numpy()) for c in feat_cols], axis=-1).astype(np.float32)
            trues_arr = np.stack([np.stack(y_true[c].to_numpy()) for c in feat_cols], axis=-1).astype(np.float32)

            metrics = evaluate_model(trues_arr, preds_arr)

            print(f"Predictions shape: {preds_arr.shape}, True values shape: {trues_arr.shape}")

            print(y_pred.head())


            # # save dataloader input for debugging
            # np.save(f"debug_data/{dataset_name}-{sid}-{model_name}-X_train.npy", self.forecaster.X_train)
            # np.save(f"debug_data/{dataset_name}-{sid}-{model_name}-y_train.npy", self.forecaster.y_train)

            # np.save(f"debug_data/{dataset_name}-{sid}-{model_name}-X_val.npy", self.forecaster.X_val)
            # np.save(f"debug_data/{dataset_name}-{sid}-{model_name}-y_val.npy", self.forecaster.y_val)

            # np.save(f"debug_data/{dataset_name}-{sid}-{model_name}-X_test.npy", self.forecaster.X_test)
            # np.save(f"debug_data/{dataset_name}-{sid}-{model_name}-y_test.npy", self.forecaster.y_test)

            # Convert numpy values to Python native types for JSON serialization
            metrics_dict = {k: float(v) for k, v in metrics.items()}

            # get results
            file_result: Dict[str, Any] = {
                "file": str(sid),  # keep the same key name as your example loop
                "train_time": float(train_time),
                "test_time": float(test_time),
                "metrics": metrics_dict,
            }
            if split_idx is not None:
                file_result["split_time_index"] = int(split_idx)
            if self.keep_predictions:
                # convert (Series/arrays) to lists for JSON safety
                file_result["y_true"] = np.asarray(y_true).tolist()
                file_result["y_pred"] = np.asarray(y_pred).tolist()

            # aggregate
            all_results["files_processed"].append(file_result["file"])
            all_results["total_train_time"] += file_result["train_time"]
            all_results["total_test_time"] += file_result["test_time"]
            all_results["per_file_results"].append(file_result)

        # average metrics across series
        all_results["average_metrics"] = calculate_average_metrics(all_results["per_file_results"])

        output_dir = os.path.join(output_dir, model_name, str(seed))
        # Ensure output directory exists
        os.makedirs(output_dir, exist_ok=True)

        # Save results
        save_results(all_results, output_dir, dataset_name, model_name)

        return all_results if return_results else {}



@dataclass
class MultiSeriesPipeline:
    """
    Train-once single-series pipeline that accepts a FULL dataframe (multiple ids)
    and iterates internally over each id (series). Aggregates per-series results.

    Family-specific split policy:
      - DL:    split_time(..., seq_len=sequence_length)   # preserve context
      - stats: split_time(..., seq_len=None) -> also returns split_time_index

    Expected columns in `full_df`: ['id', 'date', 'y', (optional) 'cols', ...]
    """
    forecaster: Any           # returns a fresh forecaster per series
    dataset_config: Dict[str, Any]
    eval_config: Dict[str, Any]
    model_family: str = "dl"                        # "dl" | "stats"
    metrics: Optional[List[Metric]] = None
    backend: Any = None                             # reserved for future parallelization
    id_col: str = "id"
    date_col: str = "date"
    keep_predictions: bool = False                  # set True to store per-series y_pred/y_true

    def _infer_num_features(self, df: pd.DataFrame) -> int:
        return int(df["cols"].nunique()) if "cols" in df.columns else 1

    def _time_split_multi(
        self, df: pd.DataFrame, test_ratio: float, seq_len: int
    ) -> Tuple[pd.DataFrame, pd.DataFrame, Optional[Dict[str, int]]]:
        
        id_col = getattr(self, "id_col", "id")
        is_stats = str(self.model_family).lower() == "stats"

        trains, tests = [], []
        split_idx_by_id: Dict[str, int] = {}

        for sid, g in df.groupby(id_col, sort=False):
            if is_stats:
                train_i, test_i, split_i = split_time(g, ratio=test_ratio, seq_len=None)
                split_idx_by_id[str(sid)] = int(split_i)
            else:
                train_i, test_i = split_time(g, ratio=test_ratio, seq_len=seq_len)
            trains.append(train_i)
            tests.append(test_i)

        train_val_df = pd.concat(trains, ignore_index=True) if trains else df.iloc[0:0]
        test_df      = pd.concat(tests,  ignore_index=True) if tests  else df.iloc[0:0]
        return train_val_df, test_df, (split_idx_by_id if is_stats else None)
        
    def _get_split_ratio(self) -> None:

        # initialize the train/val/test ratio
        self.train_ratio = float(self.eval_config.get("train_ratio", 0.6))
        self.val_ratio  = float(self.eval_config.get("val_ratio", 0.2))
        self.test_ratio = float(self.eval_config.get("test_ratio", 0.2))

        # update val ratio for train/val split
        if self.val_ratio < 1:
            self.val_ratio = self.val_ratio / (self.train_ratio + self.val_ratio)
    
        return
    
    def _get_seq_len(self) -> None:

        # get sequence length
        if str(self.model_family).lower() == "stats":
            self.seq_len = None
        else:
            self.seq_len = int(self.dataset_config.get("sequence_length", 96))

    
    def run(
        self,
        full_df: pd.DataFrame,
        *,
        dataset_name: str,
        model_name: str,
        output_dir: Optional[str] = None,
        seed: Optional[int] = None,
        return_results: bool = True
    ) -> Dict[str, Any]:
        
        # initialize config and result dict
        num_features = self._infer_num_features(full_df)

        # save the raw forecaster
        self.forecaster_unfitted = copy.deepcopy(self.forecaster)

        # create result dict
        all_results: Dict[str, Any] = {
            "dataset": dataset_name,
            "model": model_name,
            "seed": seed,
            "files_processed": [],        # here: series ids
            "total_train_time": 0.0,
            "total_test_time": 0.0,
            "per_file_results": [],       # per-series dicts
            "num_features": int(num_features)
        }

        
        # reinitialize the forecaster 
        self.forecaster = copy.deepcopy(self.forecaster_unfitted)
        
        # load series data
        series_df = full_df.copy()

        # truncate ett to be consistent with literature
        if any("etth" in str(i).lower() for i in series_df["id"].unique()):
            series_df = series_df.sort_values(["date"]).groupby("id").head(100800)
            print("Truncate the ETT data to be consistent with literature.")

        # check data to match TSB-FCST format
        series_df, meta_info = check_tsb_data(series_df, id_col='id')

        
        # fetch train/val/test ratio and seq_len
        self._get_split_ratio()
        ts_len_list = meta_info['timesteps_per_id'].values()
        self._get_seq_len()

        # normalize the data (fit on train and transform entire series per id)
        normalizer = MultiSeriesNormalizer(scaler_type="standard") # pre-normalize for all methods
        series_df = normalizer.fit_transform(series_df, train_ratio=self.train_ratio)

        # split into train_val/test df across all ids
        train_val_df, test_df, split_idx = self._time_split_multi(series_df,
                                                                  self.test_ratio, 
                                                                  self.seq_len)

        print("Splitting trainval and test data: ", train_val_df.shape, test_df.shape)

        # prepare sampling evaluation strategy (#BUG need to change later for sampling rate calculation)
        sampling_rate = calculate_sampling_rate(max(ts_len_list), 
                                                self.dataset_config.get("dataset"))

        self.forecaster.sampling_rate = sampling_rate # overwrite

        print(f"Tune sampling rate to {sampling_rate}")

        sampler = RollingSampler(mode="even", 
                                 sampling_rate=sampling_rate)

        # train
        t0 = time.time()
        self.forecaster.fit(train_val_df, 
                            val_ratio=self.val_ratio,
                            norm=False)
        train_time = time.time() - t0

        print(f"Finish training on all series.")

        # predict

        t1 = time.time()
        y_pred, y_true = self.forecaster.rolling_predict(test_df,
                                                    rolling_strategy=sampler,
                                                    norm=False,
                                                    return_type="dataframe")  # array or dataframe
        
        test_time = time.time() - t1
        
        print(f"Finish inferece on all series: y_pred: {y_pred.shape} | y_true: {y_true.shape}")

        # calculate metrics from dataframe result
        # feature columns (exclude id and fct) and reconstruct arrays: (N, H, C)

        series_ids = y_pred[self.id_col].drop_duplicates().tolist()
        assert sorted(series_ids) == sorted(test_df[self.id_col].drop_duplicates().tolist())

        preds_arr_list = []
        trues_arr_list = []

        # evaluate per series
        for i, sid in enumerate(series_ids):
            
            print(f"---- Evaluate {sid} series ----")
            y_pred_i, y_true_i = y_pred[y_pred['id'] == sid], y_true[y_true['id'] == sid]

            feat_cols = [c for c in y_pred_i.columns if c not in ("id", "fct", "date")]
            preds_arr = np.stack([np.stack(y_pred_i[c].to_numpy()) for c in feat_cols], axis=-1).astype(np.float32)
            trues_arr = np.stack([np.stack(y_true_i[c].to_numpy()) for c in feat_cols], axis=-1).astype(np.float32)

            preds_arr_list.append(preds_arr)
            trues_arr_list.append(trues_arr)

            metrics = evaluate_model(trues_arr, preds_arr)

            # Convert numpy values to Python native types for JSON serialization
            metrics_dict = {k: float(v) for k, v in metrics.items()}

            # get results
            file_result: Dict[str, Any] = {
                "file": str(sid),  # keep the same key name as your example loop
                "train_time": float(train_time),
                "test_time": float(test_time),
                "metrics": metrics_dict,
            }
            
            if split_idx is not None:
                file_result["split_time_index"] = int(split_idx)
            if self.keep_predictions:
                # convert (Series/arrays) to lists for JSON safety
                file_result["y_true"] = np.asarray(y_true).tolist()
                file_result["y_pred"] = np.asarray(y_pred).tolist()

            # append and aggregate
            all_results["files_processed"].append(file_result["file"])
            all_results["total_train_time"] += file_result["train_time"]
            all_results["total_test_time"] += file_result["test_time"]
            all_results["per_file_results"].append(file_result)

        # average metrics across series
        all_results["average_metrics"] = calculate_average_metrics(all_results["per_file_results"])

        output_dir = os.path.join(output_dir, model_name, str(seed))

        # Ensure output directory exists
        os.makedirs(output_dir, exist_ok=True)

        # Save results
        save_results(all_results, output_dir, dataset_name, model_name)

        return all_results if return_results else {}



def make_pipeline_simple(
    *,
    pipeline_type: Optional[str],
    forecaster: Any,
    dataset_config: Dict[str, Any],
    eval_config: Dict[str, Any],
    model_family: str = "dl",
    metrics: Optional[List[Metric]] = None,
) -> MultiSeriesPipeline:
    """Factory returning the multi-series pipeline; passes model_family through."""
    _ = pipeline_type
    
    if pipeline_type.lower() == 'single':

        return SingleSeriesPipeline(
            forecaster=forecaster,
            dataset_config=dataset_config,
            eval_config=eval_config,
            model_family=model_family,
            metrics=metrics,
        )
    
    elif pipeline_type.lower() == 'multi':

        return MultiSeriesPipeline(
            forecaster=forecaster,
            dataset_config=dataset_config,
            eval_config=eval_config,
            model_family=model_family,
            metrics=metrics,
        )

