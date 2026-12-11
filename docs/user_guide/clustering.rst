Clustering
====================================

Time series clustering is an unsupervised learning task that partitions time series samples into groups based on similarity. This task is challenging due to high dimensionality, complex temporal dependencies and noise. To address these challenges, pytskit's clustering module provides a comprehensive collection of **33** distinct clustering algorithms: 21 statistical, 9 deep learning, and 3 foundation. To ensure robust performance assessment in this unsupervised setting, pytskit incorporates a standardized evaluation pipeline. This facilitates the calculation of critical internal and external validity indices, enabling reproducible comparisons of cluster quality across diverse datasets.

Example Usage
-------------

We use the ArrowHead dataset of the UCR archive. Download it in ``.ts`` format from
`timeseriesclassification.com <https://www.timeseriesclassification.com/description.php?Dataset=ArrowHead>`__
and unpack it so that ``data/Univariate_ts/ArrowHead/ArrowHead_TRAIN.ts`` exists:

.. code-block:: python

   from pytskit.utils import create_numpy_dataset

   data_path = "data/Univariate_ts/"
   X_train, y_train, X_test, y_test = create_numpy_dataset(name="ArrowHead", path=data_path)
   print(X_train.shape)  # (36, 1, 251): samples, channels, time points

Fit a normalizer on the training set and apply it to both sets:

.. code-block:: python

   from pytskit.transform import create_normalizer

   normalizer, X_train = create_normalizer("minmax", X_train)
   X_test = normalizer.transform(X_test)

Now train a model. Here we use ``KMedoidsCluster``. It starts from random medoids, so we set the
NumPy seed to get the same result every time:

.. code-block:: python

   import numpy as np
   from pytskit.clustering import KMedoidsCluster

   np.random.seed(0)
   model = KMedoidsCluster(n_clusters=len(np.unique(y_train)))
   model.fit(X_train)
   clusters = model.predict(X_test)

When the true labels are known, ``ClusterMetrics`` compares them with the clusters:

.. code-block:: python

   from pytskit.utils import ClusterMetrics

   metrics = ClusterMetrics(y_test, clusters)
   print(f"Rand index: {metrics.rand_score():.4f}, "
         f"Adjusted Rand index: {metrics.adjusted_rand_score():.4f}, "
         f"Normalized mutual information: {metrics.normalized_mutual_information():.4f}")

.. code-block:: console

   Rand index: 0.6152, Adjusted Rand index: 0.1822, Normalized mutual information: 0.2761

All clustering methods are listed in the :doc:`API reference </api/clustering>`.
