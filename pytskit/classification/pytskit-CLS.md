# pytskit-Classification

## Introduction

Time series classification involves training a model to map an input time series to a discrete class label. Any classification problem with a notion of ordering can be reformulated as a time series classification problem. pytskit's classification module represents a highly comprehensive toolkit, integrating an expansive selection of **55** distinct methods, spanning established statistical approaches, advanced deep learning architectures, and modern foundation models. However, the module extends beyond a simple repository of algorithms by providing a robust, end-to-end pipeline for model execution and validation. This unified framework enables users to seamlessly train and test various methods on custom datasets and widely recognized benchmarks, such as the UCR Time Series Archive. To support rigorous comparative analysis, the pipeline automatically computes a suite of essential evaluation metrics, including accuracy, F1-score, precision, and recall.

## Classification API usage

```py
import numpy as np
from pytskit.classification import SupportVectorClassifier

# data shape: (number of series, number of channels, time series length)
X = np.random.randn(4, 3, 10)
y = np.array(['low', 'low', 'high', 'high'])

# Create and train classifier
clf = SupportVectorClassifier(C=1, class_weight="balanced")
clf.fit(X, y)  # fit the classifier

X_test = np.random.randn(3, 3, 10)
y_pred = clf.predict(X_test)
print(y_pred)  # (3, ) predicted labels
```

## Benchmarking

```bash
CUDA_VISIBLE_DEVICES=0 python3 benchmark/cls_bench.py --classifier drcif --data /data/datasets/Univariate_ts/ --problem ArrowHead --config benchmark/model_configs/classification/intervals/drcif.json
```

Deep learning/foundation models:

```bash
CUDA_VISIBLE_DEVICES=0 python3 benchmark/cls_bench.py --classifier flowformer --data /data/datasets/Univariate_ts/ --problem ArrowHead --config benchmark/model_configs/classification/deep_learning/flowformer.json --deep_learning
```
