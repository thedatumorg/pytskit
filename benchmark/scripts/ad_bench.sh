#!/usr/bin/env bash
set -euo pipefail

DATA_ROOT="${DATA_ROOT:-/data/datasets/}"
CPUSET="11-20"
GPU="0"
SCRIPT="benchmark/ad_bench.py"

DATASETS=(
  TSB-AD-U/001_NAB_id_1_Facility_tr_1007_1st_2014.csv
  # TSB-AD-U/016_NAB_id_16_Environment_tr_1816_1st_3540.csv
  # TSB-AD-U/002_NAB_id_2_WebService_tr_1500_1st_4106.csv
  TSB-AD-M/057_SMD_id_1_Facility_tr_4529_1st_4629.csv
  # TSB-AD-M/058_SMD_id_2_Facility_tr_1087_1st_1187.csv
)

run_cmd () {
  CUDA_VISIBLE_DEVICES=${GPU} taskset -c ${CPUSET} python ${SCRIPT} "$@"
}

run_all_models_for_file () {
  local file="$1"
  local is_mts="$2" # 1 is multivariate, 0 is univariate

  echo "==================== FILE: ${file} (MTS=${is_mts}) ===================="

  if [[ "${is_mts}" == "0" ]]; then
    # 3 foundation models (Moment, Chronos, TimesFM)
    echo "######running Moment..."
    run_cmd --AD_Name MOMENT_ZS --filename "${file}"
    echo "######running Chronos..."
    run_cmd --AD_Name Chronos   --filename "${file}"
    echo "######running TimesFM..."
    run_cmd --AD_Name TimesFM   --filename "${file}"

    # 15 statistical models
    echo "######running KShapeAD..."
    run_cmd --AD_Name KShapeAD      --filename "${file}"
    echo "######running SAND..."
    run_cmd --AD_Name SAND          --filename "${file}"
    echo "######running IForest..."
    run_cmd --AD_Name IForest       --filename "${file}"
    echo "######running Sub_IForest..."
    run_cmd --AD_Name Sub_IForest   --filename "${file}"
    echo "######running LOF..."
    run_cmd --AD_Name LOF           --filename "${file}"
    echo "######running Sub_LOF..."
    run_cmd --AD_Name Sub_LOF       --filename "${file}"
    echo "######running MatrixProfile..."
    run_cmd --AD_Name MatrixProfile --filename "${file}"
    echo "######running STUMPY..."
    run_cmd --AD_Name SR            --filename "${file}"
    echo "######running POLY..."
    run_cmd --AD_Name POLY          --filename "${file}"
    echo "######running Sub_PCA..."
    run_cmd --AD_Name Sub_PCA       --filename "${file}"
    echo "######running Sub_HBOS..."
    run_cmd --AD_Name Sub_HBOS      --filename "${file}"
    echo "######running Sub_OCSVM..."
    run_cmd --AD_Name Sub_OCSVM     --filename "${file}"
    echo "######running Sub_MCD..."
    run_cmd --AD_Name Sub_MCD       --filename "${file}"
    echo "######running Sub_KNN..."
    run_cmd --AD_Name Sub_KNN       --filename "${file}"
    echo "######running KMeansAD_U..."
    run_cmd --AD_Name KMeansAD_U    --filename "${file}"

    # 11 deep learning models
    echo "######running AutoEncoder..."
    run_cmd --AD_Name AutoEncoder         --filename "${file}"
    echo "######running CNN..."
    run_cmd --AD_Name CNN                --filename "${file}"
    echo "######running LSTM..."
    run_cmd --AD_Name LSTMAD             --filename "${file}"
    echo "######running TranAD..."
    run_cmd --AD_Name TranAD             --filename "${file}"
    echo "######running AnomalyTransformer..."
    run_cmd --AD_Name AnomalyTransformer --filename "${file}"
    echo "######running OmniAnomaly..."
    run_cmd --AD_Name OmniAnomaly        --filename "${file}"
    echo "######running USAD..."
    run_cmd --AD_Name USAD               --filename "${file}"
    echo "######running Donut..."
    run_cmd --AD_Name Donut              --filename "${file}"
    echo "######running TimesNet..."
    run_cmd --AD_Name TimesNet           --filename "${file}"
    echo "######running FITS..."
    run_cmd --AD_Name FITS               --filename "${file}"

  fi

  # MTS-only methods run ONLY on MULTIVARIATE datasets
  if [[ "${is_mts}" == "1" ]]; then
    echo "######running MCD..."
    run_cmd --AD_Name MCD       --filename "${file}" --MTS # NOTE: this algorithm is REALLY slow
    echo "######running PCA..."
    run_cmd --AD_Name PCA       --filename "${file}" --MTS
    echo "######running HBOS..."
    run_cmd --AD_Name HBOS      --filename "${file}" --MTS
    echo "######running OCSVM..."
    run_cmd --AD_Name OCSVM     --filename "${file}" --MTS
    echo "######running KNN..."
    run_cmd --AD_Name KNN       --filename "${file}" --MTS
    echo "######running CBLOF..."
    run_cmd --AD_Name CBLOF     --filename "${file}" --MTS
    echo "######running COF..."
    run_cmd --AD_Name COF       --filename "${file}" --MTS
    echo "######running COPOD..."
    run_cmd --AD_Name COPOD     --filename "${file}" --MTS
    echo "######running EIF..."
    run_cmd --AD_Name EIF       --filename "${file}" --MTS
    echo "######running RobustPCA..."
    run_cmd --AD_Name RobustPCA --filename "${file}" --MTS
  fi
}

for file in "${DATASETS[@]}"; do
  if [[ "$file" == TSB-AD-M/* ]]; then
    is_mts=1
  else
    is_mts=0
  fi

  run_all_models_for_file "${file}" "${is_mts}"
done
