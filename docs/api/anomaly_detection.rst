Anomaly Detection
=================

Time series anomaly detection identifies data points or subsequences that deviate significantly from normal behavior. The pytskit anomaly detection module builds upon recent works and has been expanded to a comprehensive collection of **39** statistical and deep learning methods. Besides 25 statistical methods, it includes 10 specialized neural network architectures and 4 large foundation models. To ensure the reliability of these methods, pytskit incorporates a robust evaluation pipeline to handle the complexities of range-based anomalies. This pipeline supports a suite of advanced metrics including Point-Adjusted F1, VUS, and Affiliation Score. This enables researchers to conduct fair, standardized benchmarking against state-of-the-art baselines.

.. contents::
   :local:
   :depth: 1
   :backlinks: none
   :class: tk-jump



Base Detector
-------------

All detectors inherit from the base ``BaseDetector`` class:

.. autosummary::
   :toctree: generated/
   :nosignatures:

   ~pytskit.anomaly_detection.BaseDetector


Statistical Methods
-------------------

**17** statistical anomaly detection methods for time series data (``Sub_IForest``, ``Sub_PCA``, ``Sub_HBOS``, ``Sub_OCSVM``, ``Sub_MCD`` and ``KShapeAD`` are counted as separate methods):

.. autosummary::
   :toctree: generated/
   :nosignatures:

   ~pytskit.anomaly_detection.POLY
   ~pytskit.anomaly_detection.HBOS
   ~pytskit.anomaly_detection.IForest
   ~pytskit.anomaly_detection.PCA
   ~pytskit.anomaly_detection.RobustPCA
   ~pytskit.anomaly_detection.MCD
   ~pytskit.anomaly_detection.OCSVM
   ~pytskit.anomaly_detection.EIF
   ~pytskit.anomaly_detection.MatrixProfile
   ~pytskit.anomaly_detection.SAND
   ~pytskit.anomaly_detection.SpectralResidual


Distance and Density-Based Methods
----------------------------------

**8** distance and density-based anomaly detection methods (``Sub_LOF`` and ``Sub_KNN`` are counted separately):

.. autosummary::
   :toctree: generated/
   :nosignatures:

   ~pytskit.anomaly_detection.KNN
   ~pytskit.anomaly_detection.LOF
   ~pytskit.anomaly_detection.COF
   ~pytskit.anomaly_detection.CBLOF
   ~pytskit.anomaly_detection.COPOD
   ~pytskit.anomaly_detection.KMeansAD


Deep Learning Methods
---------------------

**10** neural network-based anomaly detection methods for time series data.

**Autoencoder-Based:**

.. autosummary::
   :toctree: generated/
   :nosignatures:

   ~pytskit.anomaly_detection.AutoEncoder
   ~pytskit.anomaly_detection.LSTMAD
   ~pytskit.anomaly_detection.USAD
   ~pytskit.anomaly_detection.OmniAnomaly
   ~pytskit.anomaly_detection.Donut


**Transformer-Based:**

.. autosummary::
   :toctree: generated/
   :nosignatures:

   ~pytskit.anomaly_detection.AnomalyTransformer
   ~pytskit.anomaly_detection.TranAD


**CNN-Based and Linear:**

.. autosummary::
   :toctree: generated/
   :nosignatures:

   ~pytskit.anomaly_detection.CNN
   ~pytskit.anomaly_detection.TimesNet
   ~pytskit.anomaly_detection.FITS


Foundation Models
-----------------

**4** Pre-trained models for zero/few-shot anomaly detection:

.. autosummary::
   :toctree: generated/
   :nosignatures:

   ~pytskit.anomaly_detection.ChronosAD
   ~pytskit.anomaly_detection.MOMENTAD
   ~pytskit.anomaly_detection.OFA
   ~pytskit.anomaly_detection.TimesFM
