#!/usr/bin/env bash
set -euo pipefail

# Download the example datasets first: python benchmark/download_data.py
# Statistical and machine learning models need univariate data (TSB-Forecasting-U).
DATA_ROOT="${DATA_ROOT:-pytskit/forecasting/Datasets/TSB-Forecasting-M}"


models=(

    # 41 deep learning models
    autoformer
    bilstm
    cnn
    crossformer
    cycleitransformer
    cyclenet
    dlinear
    duet
    etsformer 
    fedformer # first 10
    film
    frets
    gru
    informer
    itransformer 
    ldlinear
    light_ts
    lstm
    mamba 
    micn # second 10

    nbeats
    nlinear
    non_stationary_transformer
    patch_tst
    pyraformer
    reformer
    rmlp 
    rnn # third 10
    sci_net
    segrnn
    seq2seq
    sparse_tsf
    tcn
    tft
    tide
    timemixer 
    timesnet # fourth 10
    timexer
    transformer
    fits
    tsmixer # total 41

    # 8 foundation models
    chronos
    moment
    sundial
    timellm
    timesfm
    toto
    unitime
    units
    
    
    # 37 statistical + machine learning models
    adaboost
    decisiontree
    elasticnet
    extratrees
    gradientboosting
    huber
    kneighbors
    lasso
    lightgbm
    linearregression
    randomforest
    ridge
    svr
    xgboost # 14 machine learning models

    adida
    arch
    arima
    autoarima
    auto-ces
    auto-ets
    autoregressive
    bats
    croston
    ets # first 10
    exponentialsmoothing
    garch
    holtwinters
    imapa
    kalmanfilter
    naivedrift
    naivemean
    naivemovingaverage
    naiveseasonal
    sarima # second 10
    simpleexpsmoothing
    tbats
    theta # total 23 statistical models
)



# dataset list
datasets=(
    'ETTH1'
    # 'ETTH2'
    # 'NN5' 
    # 'Pedestrian Counts' 
    # 'Sunspot' 
    # 'UberTLC_daily'
    # 'us_gasoline'
)

# Create log directory if not exists
running_log_dir="results/forecasting/running_logs/testbed_uts"
error_log_dir="results/forecasting/error_log/testbed_uts"
out_dir="results/forecasting/experiments_testbed/testbed_uts"
mkdir -p "$running_log_dir"
mkdir -p "$error_log_dir"
mkdir -p "$out_dir"

# Loop with index
for model_idx in "${!models[@]}"; do
    model=${models[$model_idx]}

    for dataset_idx in "${!datasets[@]}"; do
        dataset=${datasets[$dataset_idx]}
        
        model_num=$((model_idx + 1))
        dataset_num=$((dataset_idx + 1))

        echo "Running fcst_bench.py with model #$model_num ($model) and dataset #$dataset_num ($dataset)"
        
        log_file="${running_log_dir}/${model}_${dataset}.log"
        
        # constrain cpu core usage
        CUDA_VISIBLE_DEVICES=1 taskset -c 21-29 python benchmark/fcst_bench.py \
            --model $model \
            --dataset "$dataset" \
            --dataset-path "$DATA_ROOT" \
            --error-path "$error_log_dir/Model_checking_logging_testbed-uts.csv" \
            --output "$out_dir" \
            > "$log_file" 2>&1
    done
done
