#!/usr/bin/env bash
set -euo pipefail

DATA_ROOT="${DATA_ROOT:-/data/datasets/Univariate_ts/}"
CPUSET="10-20"
GPU="0"

DATASETS=(
  ArrowHead
  # Beef
  # Coffee
  # ECG200
  # GunPoint
)

run_all_models_for_dataset () {
  local ds="$1"

  CUDA_VISIBLE_DEVICES=${GPU} taskset -c ${CPUSET} python3 benchmark/cls_bench.py --classifier bossvs      --data "${DATA_ROOT}" --problem "${ds}" --config benchmark/model_configs/classification/dictionary/bossvs.json
  CUDA_VISIBLE_DEVICES=${GPU} taskset -c ${CPUSET} python3 benchmark/cls_bench.py --classifier weasel      --data "${DATA_ROOT}" --problem "${ds}" --config benchmark/model_configs/classification/dictionary/weasel.json
  CUDA_VISIBLE_DEVICES=${GPU} taskset -c ${CPUSET} python3 benchmark/cls_bench.py --classifier tde         --data "${DATA_ROOT}" --problem "${ds}" --config benchmark/model_configs/classification/dictionary/tde.json
  CUDA_VISIBLE_DEVICES=${GPU} taskset -c ${CPUSET} python3 benchmark/cls_bench.py --classifier boss        --data "${DATA_ROOT}" --problem "${ds}" --config benchmark/model_configs/classification/dictionary/boss.json
  CUDA_VISIBLE_DEVICES=${GPU} taskset -c ${CPUSET} python3 benchmark/cls_bench.py --classifier cBoss       --data "${DATA_ROOT}" --problem "${ds}" --config benchmark/model_configs/classification/dictionary/cBoss.json
  CUDA_VISIBLE_DEVICES=${GPU} taskset -c ${CPUSET} python3 benchmark/cls_bench.py --classifier bosssp      --data "${DATA_ROOT}" --problem "${ds}" --config benchmark/model_configs/classification/dictionary/bossSP.json
  CUDA_VISIBLE_DEVICES=${GPU} taskset -c ${CPUSET} python3 benchmark/cls_bench.py --classifier saxvsm      --data "${DATA_ROOT}" --problem "${ds}" --config benchmark/model_configs/classification/dictionary/saxvsm.json
  CUDA_VISIBLE_DEVICES=${GPU} taskset -c ${CPUSET} python3 benchmark/cls_bench.py --classifier weaselmuse  --data "${DATA_ROOT}" --problem "${ds}" --config benchmark/model_configs/classification/dictionary/weasel_muse.json
  CUDA_VISIBLE_DEVICES=${GPU} taskset -c ${CPUSET} python3 benchmark/cls_bench.py --classifier cif    --data "${DATA_ROOT}" --problem "${ds}" --config benchmark/model_configs/classification/intervals/cif.json
  CUDA_VISIBLE_DEVICES=${GPU} taskset -c ${CPUSET} python3 benchmark/cls_bench.py --classifier cit    --data "${DATA_ROOT}" --problem "${ds}" --config benchmark/model_configs/classification/intervals/cit.json
  CUDA_VISIBLE_DEVICES=${GPU} taskset -c ${CPUSET} python3 benchmark/cls_bench.py --classifier drcif  --data "${DATA_ROOT}" --problem "${ds}" --config benchmark/model_configs/classification/intervals/drcif.json
  CUDA_VISIBLE_DEVICES=${GPU} taskset -c ${CPUSET} python3 benchmark/cls_bench.py --classifier rise   --data "${DATA_ROOT}" --problem "${ds}" --config benchmark/model_configs/classification/intervals/rise.json
  CUDA_VISIBLE_DEVICES=${GPU} taskset -c ${CPUSET} python3 benchmark/cls_bench.py --classifier linear           --data "${DATA_ROOT}" --problem "${ds}" --config benchmark/model_configs/classification/linear/ridge.json
  CUDA_VISIBLE_DEVICES=${GPU} taskset -c ${CPUSET} python3 benchmark/cls_bench.py --classifier proximity_forest --data "${DATA_ROOT}" --problem "${ds}" --config benchmark/model_configs/classification/distance/pf.json
  CUDA_VISIBLE_DEVICES=${GPU} taskset -c ${CPUSET} python3 benchmark/cls_bench.py --classifier 1nn              --data "${DATA_ROOT}" --problem "${ds}" --config benchmark/model_configs/classification/distance/dtw/dtw_1NN.json
  CUDA_VISIBLE_DEVICES=${GPU} taskset -c ${CPUSET} python3 benchmark/cls_bench.py --classifier 1nn              --data "${DATA_ROOT}" --problem "${ds}" --config benchmark/model_configs/classification/distance/shape_dtw/raw.json
  CUDA_VISIBLE_DEVICES=${GPU} taskset -c ${CPUSET} python3 benchmark/cls_bench.py --classifier knn              --data "${DATA_ROOT}" --problem "${ds}" --config benchmark/model_configs/classification/distance/KNN_5.json
  CUDA_VISIBLE_DEVICES=${GPU} taskset -c ${CPUSET} python3 benchmark/cls_bench.py --classifier svc              --data "${DATA_ROOT}" --problem "${ds}" --config benchmark/model_configs/classification/kernel/svc.json
  CUDA_VISIBLE_DEVICES=${GPU} taskset -c ${CPUSET} python3 benchmark/cls_bench.py --classifier rocket      --data "${DATA_ROOT}" --problem "${ds}" --config benchmark/model_configs/classification/randomized_kernels/rocket/rocket_10000.json
  CUDA_VISIBLE_DEVICES=${GPU} taskset -c ${CPUSET} python3 benchmark/cls_bench.py --classifier tsforest --data "${DATA_ROOT}" --problem "${ds}" --config benchmark/model_configs/classification/tree/tsf.json
  CUDA_VISIBLE_DEVICES=${GPU} taskset -c ${CPUSET} python3 benchmark/cls_bench.py --classifier tsbf    --data "${DATA_ROOT}" --problem "${ds}" --config benchmark/model_configs/classification/tree/tbsf.json
  CUDA_VISIBLE_DEVICES=${GPU} taskset -c ${CPUSET} python3 benchmark/cls_bench.py --classifier stc                --data "${DATA_ROOT}" --problem "${ds}" --config benchmark/model_configs/classification/shapelet/shapelet_transform.json
  CUDA_VISIBLE_DEVICES=${GPU} taskset -c ${CPUSET} python3 benchmark/cls_bench.py --classifier learningshapelets    --data "${DATA_ROOT}" --problem "${ds}" --config benchmark/model_configs/classification/shapelet/learning_shapelets.json
  CUDA_VISIBLE_DEVICES=${GPU} taskset -c ${CPUSET} python3 benchmark/cls_bench.py --classifier learningshapelets_CE --data "${DATA_ROOT}" --problem "${ds}" --config benchmark/model_configs/classification/shapelet/learning_shapelets_CE.json
  CUDA_VISIBLE_DEVICES=${GPU} taskset -c ${CPUSET} python3 benchmark/cls_bench.py --classifier rdst               --data "${DATA_ROOT}" --problem "${ds}" --config benchmark/model_configs/classification/shapelet/RDST.json
  CUDA_VISIBLE_DEVICES=${GPU} taskset -c ${CPUSET} python3 benchmark/cls_bench.py --classifier matrixprofile --data "${DATA_ROOT}" --problem "${ds}" --config benchmark/model_configs/classification/feature_extraction/matrixprofile.json
  CUDA_VISIBLE_DEVICES=${GPU} taskset -c ${CPUSET} python3 benchmark/cls_bench.py --classifier catch22      --data "${DATA_ROOT}" --problem "${ds}" --config benchmark/model_configs/classification/feature_extraction/catch22.json
  CUDA_VISIBLE_DEVICES=${GPU} taskset -c ${CPUSET} python3 benchmark/cls_bench.py --classifier freshprince  --data "${DATA_ROOT}" --problem "${ds}" --config benchmark/model_configs/classification/feature_extraction/freshPRINCE.json
  CUDA_VISIBLE_DEVICES=${GPU} taskset -c ${CPUSET} python3 benchmark/cls_bench.py --classifier mlp              --data "${DATA_ROOT}" --problem "${ds}" --config benchmark/model_configs/classification/deep_learning/mlp.json --deep_learning
  CUDA_VISIBLE_DEVICES=${GPU} taskset -c ${CPUSET} python3 benchmark/cls_bench.py --classifier gmlp             --data "${DATA_ROOT}" --problem "${ds}" --config benchmark/model_configs/classification/deep_learning/gmlp.json --deep_learning
  CUDA_VISIBLE_DEVICES=${GPU} taskset -c ${CPUSET} python3 benchmark/cls_bench.py --classifier cnn              --data "${DATA_ROOT}" --problem "${ds}" --config benchmark/model_configs/classification/deep_learning/cnn.json --deep_learning
  CUDA_VISIBLE_DEVICES=${GPU} taskset -c ${CPUSET} python3 benchmark/cls_bench.py --classifier tcn              --data "${DATA_ROOT}" --problem "${ds}" --config benchmark/model_configs/classification/deep_learning/tcn.json --deep_learning
  CUDA_VISIBLE_DEVICES=${GPU} taskset -c ${CPUSET} python3 benchmark/cls_bench.py --classifier xcm              --data "${DATA_ROOT}" --problem "${ds}" --config benchmark/model_configs/classification/deep_learning/xcm.json --deep_learning
  CUDA_VISIBLE_DEVICES=${GPU} taskset -c ${CPUSET} python3 benchmark/cls_bench.py --classifier grufcn           --data "${DATA_ROOT}" --problem "${ds}" --config benchmark/model_configs/classification/deep_learning/gru_fcn.json --deep_learning
  CUDA_VISIBLE_DEVICES=${GPU} taskset -c ${CPUSET} python3 benchmark/cls_bench.py --classifier lstm_fcn         --data "${DATA_ROOT}" --problem "${ds}" --config benchmark/model_configs/classification/deep_learning/lstm_fcn.json --deep_learning
  CUDA_VISIBLE_DEVICES=${GPU} taskset -c ${CPUSET} python3 benchmark/cls_bench.py --classifier flowformer       --data "${DATA_ROOT}" --problem "${ds}" --config benchmark/model_configs/classification/deep_learning/flowformer.json --deep_learning


}

for ds in "${DATASETS[@]}"; do
  echo "==================== DATASET: ${ds} ===================="
  run_all_models_for_dataset "${ds}"
done