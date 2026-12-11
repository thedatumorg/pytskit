Distance Measure
================

A distance measure quantifies the dissimilarity between two time series, an operation essential for downstream tasks such as classification, anomaly detection, and clustering. pytskit's distance module provides a comprehensive library of **29** standalone measures. To address the high computational complexity of elastic measures, the module integrates GLB framework, which provides **23** efficient lower bounds for the 7 elastic measures. This feature enables substantial computational speed-ups, making these measures practical for large-scale datasets.


Example Usage
-------------

Distance functions compare two sets of series of shape ``(n_samples, n_channels, n_timepoints)`` and
return the matrix of all pairwise distances:

.. code-block:: python

   import numpy as np

   rng = np.random.default_rng(0)
   X = rng.standard_normal((3, 2, 100)).cumsum(axis=2)  # 3 series, 2 channels, 100 time points
   Y = rng.standard_normal((4, 2, 100)).cumsum(axis=2)

Many distances, elastic ones such as DTW in particular, are sensitive to the scale and offset of the
data. Normalize first to compare shapes instead of magnitudes:

.. code-block:: python

   from pytskit.transform import create_normalizer

   normalizer, X = create_normalizer("zscore", X)
   Y = normalizer.transform(Y)

Now compute the distances. ``dtw_d_measure`` is the dependent version of DTW, which aligns all
channels together; ``dtw_i_measure`` aligns each channel on its own:

.. code-block:: python

   from pytskit.distance import dtw_d_measure

   D = dtw_d_measure(X, Y)
   print(D.round(2))

.. code-block:: console

   [[115.17 265.92 265.28 259.18]
    [100.44 265.05 272.77 192.6 ]
    [213.1  418.62 155.44 222.98]]

All distances are listed in the :doc:`API reference </api/distance>`.
