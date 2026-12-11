import sys
import os
import numpy as np
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import pandas as pd
import torch
import random, argparse
from pytskit.anomaly_detection.evaluation.metrics import get_metrics
from pytskit.utils.slidingWindows import find_length_rank
from pytskit.anomaly_detection.model_wrapper import run_Semisupervise_AD, run_Unsupervise_AD, Unsupervise_AD_Pool, Semisupervise_AD_Pool
from benchmark.model_configs.anomaly_detection.the_HP_list import Optimal_Uni_algo_HP_dict, Optimal_Multi_algo_HP_dict

# seeding
seed = 2024
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
np.random.seed(seed)
random.seed(seed)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

print("CUDA Available: ", torch.cuda.is_available())
print("cuDNN Version: ", torch.backends.cudnn.version())

def create_directory(path: str):
    os.makedirs(path, exist_ok=True)

def flatten_dict(d, parent_key="", sep="."):
    items = []
    for k, v in (d or {}).items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else str(k)
        if isinstance(v, dict):
            items.extend(flatten_dict(v, new_key, sep=sep).items())
        else:
            items.append((new_key, v))
    return dict(items)

def dump_ad_metrics_only(
    eval_result: dict,
    *,
    model_name: str,
    dataset_name: str,
    output_mode: str = "a",
):
    out_dir = f"results/anomaly_detection/{model_name}/{dataset_name}/"
    create_directory(out_dir)

    # ONLY metrics
    metrics_row = flatten_dict(eval_result)
    df = pd.DataFrame([metrics_row])

    csv_path = os.path.join(out_dir, "ad_results.csv")
    with open(csv_path, "a") as f:
        df.to_csv(f, mode=output_mode, header=f.tell() == 0, index=False)

    return csv_path

if __name__ == '__main__':

    ## ArgumentParser
    parser = argparse.ArgumentParser(description='Running TSB-AD')
    parser.add_argument('--filename', type=str, default='001_NAB_id_1_Facility_tr_1007_1st_2014.csv')
    parser.add_argument('--data_direc', type=str, default='/data/datasets/')
    parser.add_argument('--save', type=bool, default=False)
    parser.add_argument('--MTS', action='store_true', help='whether the data is multivariate time series')
    parser.add_argument('--AD_Name', type=str, default='IForest')
    args = parser.parse_args()

    df = pd.read_csv(args.data_direc + args.filename).dropna()
    data = df.iloc[:, 0:-1].values.astype(float)
    label = df['Label'].astype(int).to_numpy()

    slidingWindow = find_length_rank(data, rank=1)
    train_index = args.filename.split('.')[0].split('_')[-3]
    data_train = data[:int(train_index), :]
    if args.MTS:
        print('This is a multivariate time series dataset.')
        Optimal_Det_HP = Optimal_Multi_algo_HP_dict[args.AD_Name]
    else:
        Optimal_Det_HP = Optimal_Uni_algo_HP_dict[args.AD_Name]

    if args.AD_Name in Semisupervise_AD_Pool:
        output = run_Semisupervise_AD(args.AD_Name, data_train, data, **Optimal_Det_HP)
    elif args.AD_Name in Unsupervise_AD_Pool:        
        output = run_Unsupervise_AD(args.AD_Name, data, **Optimal_Det_HP)
    else:
        raise Exception(f"{args.AD_Name} is incorrect!")

    evaluation_result = get_metrics(output, label, slidingWindow=slidingWindow, pred=output > (np.mean(output)+3*np.std(output)))
    print('Evaluation Result: ', evaluation_result)

    dataset_name = os.path.splitext(os.path.basename(args.filename))[0]

    csv_path = dump_ad_metrics_only(
        evaluation_result,
        model_name=args.AD_Name,
        dataset_name=dataset_name,
        output_mode="a",
    )

    print("Saved:", csv_path)
