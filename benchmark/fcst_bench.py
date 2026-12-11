import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import pandas as pd
import argparse

from pytskit.forecasting.TSB_FCST.pipeline.run_pipeline import run_forecasting, parse_params_to_dict

def arg_parse():
    parser = argparse.ArgumentParser(description='Run forecasting pipeline with configurable overrides')
    parser.add_argument('--dataset', required=True, help='Name of the dataset')
    parser.add_argument('--model', required=True, help='Name of the model')
    parser.add_argument('--dataset-path', required=False, help='Path of the dataset folder (or CSV)')
    parser.add_argument('--output', default='./Experiments', help='Output directory for results')
    parser.add_argument('--config-dir', default='benchmark/model_configs/forecasting', help='Directory containing dataset_config.json, model_config.json, eval_config.json')
    parser.add_argument('--error-path', default='./Experiments/error_log/error_bug.csv', help='Error output log')
    parser.add_argument('--eval-type', default="rolling", choices=["rolling", "non_rolling"],
                        help="Evaluation type. 'rolling' or 'non_rolling'")
    parser.add_argument('--dataset-param', nargs='+', help='Override dataset params: key=value')
    parser.add_argument('--model-param',   nargs='+', help='Override model params:   key=value')
    parser.add_argument('--eval-param',    nargs='+', help='Override eval params:    key=value')
    parser.add_argument('--cuda-device', type=str, default='0', help='Cuda device ID. Default: 0.')
    parser.add_argument('--num-thread', type=int, default=10, help='Number of threads. Default: 10.')
    parser.add_argument('--pipeline-strategy', type=str, default='single', choices=['single', 'multi'],
                        help='Pipeline strategy. Default: single.')
    parser.add_argument('--seed', type=int, default=2025, help='Random seed.')
    return parser.parse_args()

def _set_resources(cuda_device: str, num_thread: int):
    os.environ["CUDA_VISIBLE_DEVICES"]   = str(cuda_device)
    os.environ["OMP_NUM_THREADS"]        = str(num_thread)
    os.environ["OPENBLAS_NUM_THREADS"]   = str(num_thread)
    os.environ["MKL_NUM_THREADS"]        = str(num_thread)
    os.environ["VECLIB_MAXIMUM_THREADS"] = str(num_thread)
    os.environ["NUMEXPR_NUM_THREADS"]    = str(num_thread)
    os.environ["THREADPOOL_CTRL"]        = str(num_thread)

args = arg_parse()

_set_resources(args.cuda_device, args.num_thread)


if __name__ == "__main__":
    

    dataset_overrides = parse_params_to_dict(args.dataset_param)
    model_overrides   = parse_params_to_dict(args.model_param)
    eval_overrides    = parse_params_to_dict(args.eval_param)

    run_forecasting(
        dataset_name=args.dataset,
        model_name=args.model,
        dataset_path=args.dataset_path,
        output_dir=args.output,
        dataset_overrides=dataset_overrides,
        model_overrides=model_overrides,
        eval_overrides=eval_overrides,
        ERROR_PATH=args.error_path,
        EVAL_TYPE=args.eval_type,
        SEED=int(args.seed),
        CUDA_DEVICE=args.cuda_device,
        NUM_THREAD=int(args.num_thread),
        CONFIG_DIR=args.config_dir, 
        PIPELINE_STRATEGY=args.pipeline_strategy
    )
