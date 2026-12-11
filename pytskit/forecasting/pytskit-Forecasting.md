# **pytskit-forecasting**
This library offers Python implementations of diverse time-series forecasting models, spanning statistical techniques, classical machine learning, deep neural networks, and recently emerging foundation models. Support for univariate and multivariate series is provided, depending on the capabilities of each model.

## 🧑‍💻 A Closer Look at pytskit-forecasting Python Library

We provide sklearn-like API for importing and executing `forecaster` class. A naive example Usage:
```py

import os
import numpy as np
import pandas as pd

from pytskit.forecasting import ArimaForecaster
from pytskit.forecasting.utils import long_to_wide

# initialize
model_config = {
    "model": "ARIMA",
    "order": [1, 1, 1]
}

dataset_config = {

    "dataset": "Custom",
    "frequency": "Y",
}

model = ArimaForecaster(seq_len=5,
                        pred_len=2,
                        model_config=model_config,
                        dataset_config=dataset_config
                        )
# prepare dummy data (both long format or wide format works)
dates = pd.date_range("2000", periods=10, freq="Y")
data_df = pd.DataFrame({
    "id": "A",
    "date": dates,
    "cols": ["y"] * 10,
    "data": np.arange(10),
})

data_df = long_to_wide(data_df)

# model training
model.fit(data_df=data_df)

# model predicting
output = model.predict(context_df=data_df, 
                       return_type="dataframe")

print("Input: \n ", data_df.reset_index(drop=True))

"""
Input: 
   id       date    y
0  A 2000-12-31  0.0
1  A 2001-12-31  1.0
2  A 2002-12-31  2.0
3  A 2003-12-31  3.0
4  A 2004-12-31  4.0
5  A 2005-12-31  5.0
6  A 2006-12-31  6.0
7  A 2007-12-31  7.0
8  A 2008-12-31  8.0
9  A 2009-12-31  9.0
"""
print("output: \n", output.reset_index(drop=True))

"""
output:
   id       date          y
0  A 2010-12-31   9.999890
1  A 2011-12-31  10.999561
"""

```

## Benchmarking

pytskit does not ship datasets. Download the example datasets (ETTh1 and ETTh2) from their original source first:

```bash
python benchmark/download_data.py
```

Then run a model on one of them:

```bash
CUDA_VISIBLE_DEVICES=0 python benchmark/fcst_bench.py --dataset ETTH1 --model dlinear --dataset-path pytskit/forecasting/Datasets/TSB-Forecasting-M
```

For other datasets, put them in `pytskit/forecasting/Datasets/` as described in its README.
