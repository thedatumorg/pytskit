#!/usr/bin/env bash
set -e  # die immediately if any script fails

SCRIPTS=(
  "ad_bench.sh"
  "cls_bench.sh"
  "cluster_bench.sh"
  "dist_bench.sh"
  "fcst_bench.sh"
)

echo "🚀 Running all benchmark scripts..."

for script in "${SCRIPTS[@]}"; do
  echo "=============================="
  echo "▶ Running $script"
  echo "=============================="
  bash "$(dirname "$0")/$script"
done

echo "✅ All benchmarks finished."