# pytskit-Clustering

## Introduction

Time series clustering is an unsupervised learning task that partitions time series samples into groups based on similarity. This task is challenging due to high dimensionality, complex temporal dependencies and noise. To address these challenges, pytskit's clustering module provides a comprehensive collection of **33** distinct clustering algorithms: 21 statistical, 9 deep learning, and 3 foundation. To ensure robust performance assessment in this unsupervised setting, pytskit incorporates a standardized evaluation pipeline. This facilitates the calculation of critical internal and external validity indices, enabling reproducible comparisons of cluster quality across diverse datasets.


## Clustering API usage

```py
import numpy as np
from pytskit.clustering import KmeansCluster

# data shape: (number of series, number of channels, time series length)
X = np.random.randn(64, 3, 100)

# create and train the clustering model
model = KmeansCluster(n_clusters=4, max_iter=50)
model.fit(X)

X_test = np.random.randn(4, 3, 100)
y_pred = model.predict(X_test)
print(y_pred)  # (4, ) predicted cluster labels
```

## Benchmarking

### Clustering

Statistical methods:

```bash
CUDA_VISIBLE_DEVICES=0 python3 benchmark/cluster_bench.py --clustering kshape --data /data/datasets/Univariate_ts/ --problem ArrowHead --config benchmark/model_configs/clustering/kshape.json
```

Deep learning/foundation models:

```bash
CUDA_VISIBLE_DEVICES=0 python3 benchmark/cluster_bench.py --clustering chronos --data /data/datasets/Univariate_ts/ --problem ArrowHead --config benchmark/model_configs/clustering/chronos.json
```
