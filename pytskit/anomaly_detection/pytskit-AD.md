# pytskit-Anomaly-Detection

## Introduction

Time series anomaly detection identifies data points or subsequences that deviate significantly from normal behavior. The pytskit anomaly detection module builds upon recent works and has been expanded to a comprehensive collection of **39** statistical and deep learning methods. Notably, the 14 deep learning models provide a state-of-the-art toolkit that includes 10 specialized neural network architectures and 4 large foundation models. To ensure the reliability of these methods, pytskit incorporates a robust evaluation pipeline to handle the complexities of range-based anomalies. This pipeline supports a suite of advanced metrics including Point-Adjusted F1, VUS, and Affiliation Score. This enables researchers to conduct fair, standardized benchmarking against state-of-the-art baselines.

## Anomaly Detection API usage

```py
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from pytskit.anomaly_detection import IForest
from pytskit.utils import find_length_rank

# data shape: (time series length, number of channels)
X = np.random.randn(500, 3)
clf = IForest(slidingWindow=find_length_rank(X, rank=1), sub=False)
clf.fit(X)
score = clf.decision_function(X)
score = MinMaxScaler(feature_range=(0,1)).fit_transform(score.reshape(-1,1)).ravel()
print("Scores shape:", score.shape)   # (500,)
print("average score:", np.mean(score))
```

## Benchmarking

Statistical methods:

```bash
CUDA_VISIBLE_DEVICES=0 taskset -c 11-20 python benchmark/ad_bench.py --AD_Name KShapeAD --data_direc /data/datasets/
```

Deep learning/foundation models:

```bash
CUDA_VISIBLE_DEVICES=0 taskset -c 11-20 python benchmark/ad_bench.py --AD_Name Chronos --data_direc /data/datasets/
```
