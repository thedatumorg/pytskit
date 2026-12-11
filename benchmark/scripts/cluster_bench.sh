#!/usr/bin/env bash
set -euo pipefail

DATA_ROOT="${DATA_ROOT:-/data/datasets/Univariate_ts/}"
CPUSET="10-20"
GPU="0"

DATASETS=(
  # Coffee
  ArrowHead
  # Beef
  # ECG200
  # GunPoint
)

run_all_clusterers_for_dataset () {
  local ds="$1"

  CUDA_VISIBLE_DEVICES=${GPU} taskset -c ${CPUSET} python3 benchmark/cluster_bench.py --clustering dec      --data "${DATA_ROOT}" --problem "${ds}" --config benchmark/model_configs/clustering/dec.json
  CUDA_VISIBLE_DEVICES=${GPU} taskset -c ${CPUSET} python3 benchmark/cluster_bench.py --clustering idec     --data "${DATA_ROOT}" --problem "${ds}" --config benchmark/model_configs/clustering/idec.json
  CUDA_VISIBLE_DEVICES=${GPU} taskset -c ${CPUSET} python3 benchmark/cluster_bench.py --clustering dtc      --data "${DATA_ROOT}" --problem "${ds}" --config benchmark/model_configs/clustering/dtc.json
  CUDA_VISIBLE_DEVICES=${GPU} taskset -c ${CPUSET} python3 benchmark/cluster_bench.py --clustering sdcn     --data "${DATA_ROOT}" --problem "${ds}" --config benchmark/model_configs/clustering/sdcn.json

  CUDA_VISIBLE_DEVICES=${GPU} taskset -c ${CPUSET} python3 benchmark/cluster_bench.py --clustering chronos  --data "${DATA_ROOT}" --problem "${ds}" --config benchmark/model_configs/clustering/chronos.json
  CUDA_VISIBLE_DEVICES=${GPU} taskset -c ${CPUSET} python3 benchmark/cluster_bench.py --clustering moment   --data "${DATA_ROOT}" --problem "${ds}" --config benchmark/model_configs/clustering/moment.json


  CUDA_VISIBLE_DEVICES=${GPU} taskset -c ${CPUSET} python3 benchmark/cluster_bench.py --clustering kmeans         --data "${DATA_ROOT}" --problem "${ds}" --config benchmark/model_configs/clustering/kmeans.json
  CUDA_VISIBLE_DEVICES=${GPU} taskset -c ${CPUSET} python3 benchmark/cluster_bench.py --clustering kernalkmeans   --data "${DATA_ROOT}" --problem "${ds}" --config benchmark/model_configs/clustering/kernalkmeans.json
  CUDA_VISIBLE_DEVICES=${GPU} taskset -c ${CPUSET} python3 benchmark/cluster_bench.py --clustering kmedoids       --data "${DATA_ROOT}" --problem "${ds}" --config benchmark/model_configs/clustering/kmedoids.json
  CUDA_VISIBLE_DEVICES=${GPU} taskset -c ${CPUSET} python3 benchmark/cluster_bench.py --clustering pam            --data "${DATA_ROOT}" --problem "${ds}" --config benchmark/model_configs/clustering/pam.json
  CUDA_VISIBLE_DEVICES=${GPU} taskset -c ${CPUSET} python3 benchmark/cluster_bench.py --clustering kdba           --data "${DATA_ROOT}" --problem "${ds}" --config benchmark/model_configs/clustering/kdba.json
  CUDA_VISIBLE_DEVICES=${GPU} taskset -c ${CPUSET} python3 benchmark/cluster_bench.py --clustering kshape         --data "${DATA_ROOT}" --problem "${ds}" --config benchmark/model_configs/clustering/kshape.json
  CUDA_VISIBLE_DEVICES=${GPU} taskset -c ${CPUSET} python3 benchmark/cluster_bench.py --clustering ksc            --data "${DATA_ROOT}" --problem "${ds}" --config benchmark/model_configs/clustering/ksc.json

  CUDA_VISIBLE_DEVICES=${GPU} taskset -c ${CPUSET} python3 benchmark/cluster_bench.py --clustering optics                --data "${DATA_ROOT}" --problem "${ds}" --config benchmark/model_configs/clustering/optics.json
  CUDA_VISIBLE_DEVICES=${GPU} taskset -c ${CPUSET} python3 benchmark/cluster_bench.py --clustering dbscan                --data "${DATA_ROOT}" --problem "${ds}" --config benchmark/model_configs/clustering/dbscan.json
  CUDA_VISIBLE_DEVICES=${GPU} taskset -c ${CPUSET} python3 benchmark/cluster_bench.py --clustering gmm                   --data "${DATA_ROOT}" --problem "${ds}" --config benchmark/model_configs/clustering/gmm.json
  CUDA_VISIBLE_DEVICES=${GPU} taskset -c ${CPUSET} python3 benchmark/cluster_bench.py --clustering agglomerative         --data "${DATA_ROOT}" --problem "${ds}" --config benchmark/model_configs/clustering/agglomerative.json
  CUDA_VISIBLE_DEVICES=${GPU} taskset -c ${CPUSET} python3 benchmark/cluster_bench.py --clustering birch                 --data "${DATA_ROOT}" --problem "${ds}" --config benchmark/model_configs/clustering/birch.json
  CUDA_VISIBLE_DEVICES=${GPU} taskset -c ${CPUSET} python3 benchmark/cluster_bench.py --clustering affinity_propagation  --data "${DATA_ROOT}" --problem "${ds}" --config benchmark/model_configs/clustering/affinity_propagation.json
  CUDA_VISIBLE_DEVICES=${GPU} taskset -c ${CPUSET} python3 benchmark/cluster_bench.py --clustering spectral              --data "${DATA_ROOT}" --problem "${ds}" --config benchmark/model_configs/clustering/spectral.json

  CUDA_VISIBLE_DEVICES=${GPU} taskset -c ${CPUSET} python3 benchmark/cluster_bench.py --clustering exponential_smoothing  --data "${DATA_ROOT}" --problem "${ds}" --config benchmark/model_configs/clustering/exponential_smoothing.json
  CUDA_VISIBLE_DEVICES=${GPU} taskset -c ${CPUSET} python3 benchmark/cluster_bench.py --clustering ar_coefficient         --data "${DATA_ROOT}" --problem "${ds}" --config benchmark/model_configs/clustering/ar_coefficient.json
  CUDA_VISIBLE_DEVICES=${GPU} taskset -c ${CPUSET} python3 benchmark/cluster_bench.py --clustering ar_pvalue              --data "${DATA_ROOT}" --problem "${ds}" --config benchmark/model_configs/clustering/ar_pvalue.json
  CUDA_VISIBLE_DEVICES=${GPU} taskset -c ${CPUSET} python3 benchmark/cluster_bench.py --clustering ar_lpcc                --data "${DATA_ROOT}" --problem "${ds}" --config benchmark/model_configs/clustering/ar_lpcc.json
}

for ds in "${DATASETS[@]}"; do
  echo "==================== DATASET: ${ds} ===================="
  run_all_clusterers_for_dataset "${ds}"
done