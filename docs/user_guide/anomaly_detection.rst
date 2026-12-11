Anomaly Detection
=================

Time series anomaly detection identifies data points or subsequences that deviate significantly from normal behavior. The pytskit anomaly detection module builds upon recent works and has been expanded to a comprehensive collection of **39** statistical and deep learning methods. Besides 25 statistical methods, it includes 10 specialized neural network architectures and 4 large foundation models. To ensure the reliability of these methods, pytskit incorporates a robust evaluation pipeline to handle the complexities of range-based anomalies. This pipeline supports a suite of advanced metrics including Point-Adjusted F1, VUS, and Affiliation Score. This enables researchers to conduct fair, standardized benchmarking against state-of-the-art baselines.


Example Usage
-------------

Anomaly detectors take one series of shape ``(n_timepoints, n_channels)``. We create a noisy sine wave
with an unusual segment, and labels that are 1 inside that segment:

.. code-block:: python

   import numpy as np

   rng = np.random.default_rng(0)
   t = np.arange(2000)
   data = np.sin(2 * np.pi * t / 50) + 0.1 * rng.standard_normal(2000)
   data[1200:1250] = 0.1 * rng.standard_normal(50)
   data = data.reshape(-1, 1)
   label = np.zeros(2000, dtype=int)
   label[1200:1250] = 1

To use your own data, load it into the same two arrays, for example with ``pandas.read_csv``.

Many detectors compare windows of the series. ``find_length_rank`` estimates a good window length
from the autocorrelation:

.. code-block:: python

   from pytskit.utils import find_length_rank

   window = find_length_rank(data, rank=1)

Now fit a detector and compute one score per time point; higher means more unusual. Here we use
``IForest``:

.. code-block:: python

   from pytskit.anomaly_detection import IForest

   model = IForest(slidingWindow=window, random_state=0)
   model.fit(data)
   score = model.decision_function(data)

With labels, ``get_metrics`` computes AUC-ROC, AUC-PR, VUS-ROC, VUS-PR and other metrics:

.. code-block:: python

   from pytskit.anomaly_detection import get_metrics

   results = get_metrics(score, label, slidingWindow=window)
   print({name: round(float(results[name]), 4) for name in ["AUC-ROC", "AUC-PR", "VUS-ROC", "VUS-PR"]})

.. code-block:: console

   {'AUC-ROC': 0.9898, 'AUC-PR': 0.5476, 'VUS-ROC': 0.9974, 'VUS-PR': 0.8717}

All detectors are listed in the :doc:`API reference </api/anomaly_detection>`.
