Clustering
==========

Time series clustering is an unsupervised learning task that partitions time series samples into groups based on similarity. This task is challenging due to high dimensionality, complex temporal dependencies and noise. To address these challenges, pytskit's clustering module provides a comprehensive collection of **33** distinct clustering algorithms: 21 statistical, 9 deep learning, and 3 foundation. To ensure robust performance assessment in this unsupervised setting, pytskit incorporates a standardized evaluation pipeline. This facilitates the calculation of critical internal and external validity indices, enabling reproducible comparisons of cluster quality across diverse datasets.

.. contents::
   :local:
   :depth: 1
   :backlinks: none
   :class: tk-jump



Base Cluster Model
------------------


All statistical clustering methods inherit from the base ``Cluster`` class:

.. autosummary::
   :toctree: generated/
   :nosignatures:

   ~pytskit.clustering.Cluster


Deep learning clustering methods inherit from the base ``DeepLearningCluster`` class:

.. autosummary::
   :toctree: generated/
   :nosignatures:

   ~pytskit.clustering.DeepLearningCluster


Distance-Based Clustering
-------------------------

**13** Standard algorithms adapting distance measures (Euclidean, DTW, etc.) for time series.

.. autosummary::
   :toctree: generated/
   :nosignatures:

   ~pytskit.clustering.KmeansCluster
   ~pytskit.clustering.KShapeCluster
   ~pytskit.clustering.DBSCANCluster
   ~pytskit.clustering.KMedoidsCluster
   ~pytskit.clustering.PartitioningAroundMedoidsCluster
   ~pytskit.clustering.KDBACluster
   ~pytskit.clustering.KSCCluster
   ~pytskit.clustering.KernalKMeansCluster
   ~pytskit.clustering.UShapeletCluster


**Autoregressive Variants:**

.. autosummary::
   :toctree: generated/
   :nosignatures:

   ~pytskit.clustering.ARCoefficientCluster
   ~pytskit.clustering.ARLPCCCluster
   ~pytskit.clustering.ARPValueCluster
   ~pytskit.clustering.ExponentialSmoothingCluster


Deep Learning Clustering
------------------------

**9** neural network-based clustering methods for high-dimensional temporal data.

.. autosummary::
   :toctree: generated/
   :nosignatures:

   ~pytskit.clustering.DTCCluster
   ~pytskit.clustering.DTSCNRVCluster
   ~pytskit.clustering.IDECCluster
   ~pytskit.clustering.DECCluster
   ~pytskit.clustering.DCNCluster
   ~pytskit.clustering.SDCNCluster
   ~pytskit.clustering.VADECluster
   ~pytskit.clustering.SOMVAECluster
   ~pytskit.clustering.DEPICTCluster


Foundation Model Clustering
---------------------------

**3** clustering methods use embeddings from large pre-trained time series models.

.. autosummary::
   :toctree: generated/
   :nosignatures:

   ~pytskit.clustering.MomentCluster
   ~pytskit.clustering.OFACluster
   ~pytskit.clustering.ChronosCluster


Other Methods
-----------------------

**8** wrappers for standard sklearn algorithms and density-based methods.

.. autosummary::
   :toctree: generated/
   :nosignatures:

   ~pytskit.clustering.AgglomerativeCluster
   ~pytskit.clustering.AffinityPropagationCluster
   ~pytskit.clustering.BirchCluster
   ~pytskit.clustering.GMMCluster
   ~pytskit.clustering.LDPSCluster
   ~pytskit.clustering.OPTICSCluster
   ~pytskit.clustering.DensitypeakCluster
   ~pytskit.clustering.SpectralCluster
