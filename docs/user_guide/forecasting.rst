Forecasting
===========

Time series forecasting involves modeling historical, time-ordered data to predict future values. The forecasting module currently supports **93** methods, including 23 statistical methods, 14 machine learning methods, 44 deep learning architectures, and 12 emerging foundation models. Consistent with the other modules, the forecasting module provides both end-to-end pipelines and a suite of widely-adopted evaluation metrics to facilitate user-friendly application and support rigorous comparative studies.


Example Usage
-------------

Forecasters take a table with the columns ``id`` and ``date`` and one column per variable. We create
ten years of monthly data with a trend and a yearly pattern, and keep the last year for testing:

.. code-block:: python

   import numpy as np
   import pandas as pd

   rng = np.random.default_rng(0)
   n = np.arange(120)
   df = pd.DataFrame({
       "id": "A",
       "date": pd.date_range("2015-01-01", periods=120, freq="MS"),
       "y": 100 + 0.5 * n + 10 * np.sin(2 * np.pi * n / 12) + rng.standard_normal(120),
   })
   horizon = 12
   train_df, test_df = df.iloc[:-horizon], df.iloc[-horizon:]

Create a forecaster and predict the next 12 months. Here we use ``SArimaForecaster``:

.. code-block:: python

   from pytskit.forecasting import SArimaForecaster

   model = SArimaForecaster(
       pred_len=horizon,
       model_config={"model": "SARIMA", "order": [1, 1, 1], "seasonal_order": [1, 1, 1, 12]},
       dataset_config={"frequency": "MS"},
   )
   model.fit(data_df=train_df)
   pred_df = model.predict(context_df=train_df, return_type="dataframe")

Compare the forecast with the last year:

.. code-block:: python

   from pytskit.forecasting import evaluate_model

   metrics = evaluate_model(
       true_val=test_df[["y"]].to_numpy(),
       prediction=pred_df[["y"]].to_numpy(),
       selected_metrics=["mse", "mae"],
   )
   print({name: round(float(value), 4) for name, value in metrics.items()})

.. code-block:: console

   MSE: 1.5172
   MAE: 1.1020
   {'mse': 1.5172, 'mae': 1.102}

``predict`` returns values in the original scale of the data for every forecaster. For evaluation over
many windows, ``rolling_predict`` returns the predictions together with the true values. If the model
normalizes the data in ``fit``, as deep learning forecasters do, both stay normalized; create the model
with ``inverse=True`` to get them in the original scale.

All forecasters are listed in the :doc:`API reference </api/forecasting>`.
