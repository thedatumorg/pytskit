# pytskit-Distance

## Introduction

A distance measure quantifies the dissimilarity between two time series, an operation essential for downstream tasks such as classification, anomaly detection, and clustering. pytskit's distance module provides a comprehensive library of **29** standalone measures. To address the high computational complexity of elastic measures, the module integrates GLB framework, which provides **23** efficient lower bounds for the 7 elastic measures. This feature enables substantial computational speed-ups, making these measures practical for large-scale datasets.

## Distance API usage

```py
import numpy as np
from pytskit.distance import l2_measure, dtw_d_measure, lb_keogh_measure

# data shape: (batch size, number of channels, time series length)
X = np.random.randn(10, 3, 100) 
Y = np.random.randn(5, 3, 100)

D_l2 = l2_measure(X, Y) # L2 distance
D_dtw = dtw_d_measure(X, Y) # DTW distance
D_lb_keogh = lb_keogh_measure(X, Y) # Keogh lower bound

print(D_l2.shape, D_dtw.shape, D_lb_keogh.shape) # should all be (10, 5)
```

## Benchmarking

Benchmark over a specified method:

```bash
taskset -c 11-20 python benchmark/dist_bench.py --data /data/datasets/Univariate_ts/ --problem ArrowHead --measure dtw-i --batch_size 32 --runs 2
```
