User Guide
==========

Short tutorials with code that you can copy and run. pytskit covers six core tasks:

1. **Classification** - Predict class labels for time series data
2. **Clustering** - Group similar time series together
3. **Anomaly Detection** - Identify unusual patterns in time series
4. **Forecasting** - Predict future values of time series
5. **Transformation** - Normalize series or turn them into features, see :doc:`/api/transforms`
6. **Distance Measure** - Compute distances between time series

Models follow the scikit-learn style, with ``fit()`` and ``predict()``, ``decision_function()`` or
``transform()`` as appropriate.

Guide Contents
--------------

.. toctree::
   :maxdepth: 2

   classification
   clustering
   anomaly_detection
   forecasting
   distance

Data Format
-----------

Time series data for classification, clustering and distance measures follows one format:

**Shape**: ``(N_samples, N_channels, N_timepoints)``

* **N_samples**: Number of time series samples within a batch
* **N_channels**: Number of dimensions (1 for univariate, >1 for multivariate)
* **N_timepoints**: Length of each time series

Example:

.. code-block:: python

   import numpy as np
   
   # Univariate: 100 samples, 1 channel, 200 timepoints
   X_univariate = np.random.randn(100, 1, 200)
   
   # Multivariate: 100 samples, 3 channels, 200 timepoints
   X_multivariate = np.random.randn(100, 3, 200)

**Anomaly detection** methods take a single series, without the sample dimension:

**Shape**: ``(N_timepoints, N_channels)``

* **N_timepoints**: Length of the time series
* **N_channels**: Number of dimensions (1 for univariate, >1 for multivariate)

**Forecasting** methods take a ``pandas.DataFrame`` with the columns ``id`` and ``date`` and one column
per variable, see :doc:`forecasting`.
