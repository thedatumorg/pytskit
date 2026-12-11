#!/usr/bin/env bash
set -euo pipefail

CPUSET="${CPUSET:-10-20}"
GPU="${GPU:-0}"

DATA_ROOT="${DATA_ROOT:-/data/datasets/Univariate_ts/}"
OUT_DIR="${OUT_DIR:-results/distance/}"
NORM="${NORM:-zscore}"
BATCH="${BATCH:-64}"
RUNS="${RUNS:-1}"
SEED="${SEED:-42}"

PROBLEMS=(
  ArrowHead
  # Beef
  # Coffee
  # ECG200
  # GunPoint
)

MEASURES=(
  dtw-d
  dtw-i
  erp-d
  erp-i
  lcss-d
  lcss-i
  twe-d
  twe-i
  rbf
  sink-d
  sink-d-denom
  sink-i
  sink-i-denom
  grail-d
  grail-d-denom
  grail-i
  grail-i-denom
  pca
  tloss-d
  tloss-i
  ts2vec-d
  ts2vec-i
  eros
  catch22-i
  hmm-rescale-d
  hmm-rescale-i
  kl-d
  kl-i
  sbd-d
  sbd-i
  l2
  l1
  lorentzian
  avg_l1_inf
  jaccard
  emanon4
  soergel
  topsoe
  clark
  chord
  canberra
  lb_keogh
  glb_dtw
  lb_kim
  lb_new
  lb_improved
  lb_keogh_lcss
  glb_lcss
  lb_kim_erp
  lb_keogh_erp
  glb_erp
  lb_erp
  lb_msm
  glb_msm
  glb_swale
  glb_edr
  lb_twed
  glb_twed
  breakdown_querydata
  breakdown_queryonly
  breakdown_queryboundary
  cas_keogh_new
  cas_keogh_improved
  cas_keogh_glb
)


for problem in "${PROBLEMS[@]}"; do
  for measure in "${MEASURES[@]}"; do
    echo "============================================================"
    echo "Problem=${problem} | Measure=${measure}"
    echo "============================================================"

    CUDA_VISIBLE_DEVICES="${GPU}" taskset -c "${CPUSET}" \
      python benchmark/dist_bench.py \
        --data "${DATA_ROOT}" \
        --problem "${problem}" \
        --measure "${measure}" \
        --batch_size "${BATCH}" \
        --runs "${RUNS}" \
        --norm "${NORM}" \
        --seed "${SEED}" \
        --out_dir "${OUT_DIR}"   
  done
done
