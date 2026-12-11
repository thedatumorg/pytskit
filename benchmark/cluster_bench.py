import argparse
import json
import time
import sys
import os
import traceback
import random
# Add the project root directory to Python path
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.insert(0, project_root)

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
import torch

from pytskit.utils.cluster_metrics import ClusterMetrics
from pytskit.clustering.model_factory import build_model
from pytskit.transform.normalization import *
from pytskit.utils.helpers.tools import create_directory
from pytskit.utils.data.dataset_factory import create_numpy_dataset

parser = argparse.ArgumentParser()
parser.add_argument("-d", "--data", required=False, default="/data/datasets/Univariate_ts/")
parser.add_argument("-p", "--problem", required=False, default="Adiac")
parser.add_argument("-c", "--clustering", required=False, default="kmeans")
parser.add_argument("-i", "--itr", required=False, default=1, type=int)
parser.add_argument("-n", "--norm", required=False, default="zscore")
parser.add_argument('-k', '--config', required=False, default='benchmark/model_configs/clustering/kmeans.json')
parser.add_argument('-s', '--save_model', required=False, default=None)
parser.add_argument("-e", "--epochs", required=False, default=100, type=int)
parser.add_argument("--dl", action='store_true', help="Use deep learning mode with epochs")
parser.add_argument("-r", "--runs", required=False, default=1, type=int, help="Number of runs to average results")

def normalize_to_0_1(tensor):
    min_val = tensor.min()
    max_val = tensor.max()
    return (tensor - min_val) / (max_val - min_val)

def benchmark_cluster(
        data_root='./data/Multivariate_ts/',
        problem='BasicMotions',
        cluster_name='kmeans',
        itr=1,
        epochs=100,
        use_dl=False,
        normalization='zscore',
        model_config=None,
        output_mode='a',
        save_model='./saved_models/',
        num_runs=1
    ):
    try:
        module = "ClusteringExperiment"
        data_path = data_root
        output_directory = f"results/clustering/{cluster_name}/{problem}/itr_{itr}/"
        create_directory(output_directory)

        print("=======================================================================")
        print(f"[{module}] Starting Clustering Experiment")
        print("=======================================================================")
        print(f"[{module}] Data path: {data_path}")
        print(f"[{module}] Output Dir: {output_directory}")
        print(f"[{module}] Problem: {problem}")
        print(f"[{module}] Cluster: {cluster_name}")
        print(f"[{module}] Normalization: {normalization}")
        print(f"[{module}] Number of runs: {num_runs}")

        X_train, y_train, X_test, y_test = create_numpy_dataset(name=problem, path=data_path)
        print(f"[{module}] X_train: {X_train.shape}")
        print(f"[{module}] X_test: {X_test.shape}")
        
        normalizer, X_train_transform = create_normalizer(normalization, X_train)
        X_test_transform = normalizer.transform(X_test)

        label_encode = LabelEncoder()
        y_train_transformed = label_encode.fit_transform(y_train)
        y_test_transformed = label_encode.transform(y_test)

        X_train_transform = torch.tensor(X_train_transform, dtype=torch.float32)
        X_test_transform = torch.tensor(X_test_transform, dtype=torch.float32)

        X_train_transform = X_train_transform.squeeze(1)
        X_test_transform = X_test_transform.squeeze(1)

        X_train_transform = normalize_to_0_1(X_train_transform)
        X_test_transform = normalize_to_0_1(X_test_transform)

        print("X_train_transform shape:", X_train_transform.shape)

        if model_config is not None:
            model_kwargs = json.load(open(model_config))
        else:
            model_kwargs = {}

        all_results = []
        for run in range(num_runs):
            print(f"\nRun {run + 1}/{num_runs}")
            
            try:
                # Automatically set the number of clusters based on the unique classes in the dataset
                n_clusters = len(np.unique(y_train_transformed))
                print(f"[{module}] Automatically setting n_clusters to {n_clusters} based on dataset classes")
                model_kwargs['n_clusters'] = n_clusters
                
                model = build_model(name=cluster_name, model_kwargs=model_kwargs)

                fit_start = time.time()
                #model.fit(X_train_transform, y=y_train_transformed)
                model.fit(X_train_transform)
                fit_end = time.time()

                pred_start = time.time()
                model_pred = model.predict(X_test_transform)
                pred_end = time.time()

                fit_time = fit_end - fit_start
                pred_time = pred_end - pred_start

                metrics_calculator = ClusterMetrics(y_test_transformed, model_pred)
                rand_score = metrics_calculator.rand_score()
                adjusted_rand_score = metrics_calculator.adjusted_rand_score()
                nmi_score = metrics_calculator.normalized_mutual_information()

                run_results = {
                    'run': run + 1,
                    'rand_score': rand_score,
                    'adjusted_rand_score': adjusted_rand_score,
                    'normalized_mutual_information': nmi_score,
                    'fit_time': fit_time,
                    'pred_time': pred_time
                }
                all_results.append(run_results)
                print(f"Run {run + 1} completed successfully")
            
            except Exception as e:
                raise RuntimeError(f"Error during run {run + 1}: {str(e)}")

        results_df = pd.DataFrame(all_results)
        
        print("\n=======================================================================")
        print("Results Summary")
        print("=======================================================================")
        
        if num_runs == 1:
            print("\nRun Results:")
            print(results_df.to_string(index=False))
        else:

            print("\nIndividual Run Results:")
            print(results_df.to_string())
            
            mean_results = results_df.drop(columns=['run']).mean()
            std_results = results_df.drop(columns=['run']).std()
            
            print("\nMean Results:")
            print(mean_results.to_string())
            print("\nStandard Deviation:")
            print(std_results.to_string())
            
        print("=======================================================================")

        if save_model is not None:
            save_name = problem + '/' + normalization
            model.save(path=save_model, name=save_name, X=X_test_transform)
        
        results_csv = os.path.join(output_directory, "clustering_results.csv")
        results_df.to_csv(results_csv, index=False)
        print(f"[{module}] Results saved to {results_csv}")


    except Exception as e:
        print(f"Error in benchmark_cluster: {str(e)}")
        raise

if __name__ == '__main__':
    arguments = parser.parse_args()

    data_path = arguments.data
    problem = arguments.problem
    cluster_name = arguments.clustering
    itr = arguments.itr
    epochs = arguments.epochs
    norm = arguments.norm
    config = arguments.config
    save_model = arguments.save_model
    use_dl = arguments.dl
    num_runs = arguments.runs

    benchmark_cluster(data_path, problem, cluster_name, itr, epochs, use_dl, norm, config, save_model=save_model, num_runs=num_runs)