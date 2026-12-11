Transformations
===============

pytskit offers a broad suite of utility modules that facilitate real-world deployments and rigorous evaluation studies. These modules handle operations that are prerequisites for many algorithms, such as pre-processing, feature engineering, and similarity assessment. Specifically, we provide transformation models, which are estimators that map time series data to a different representation, often for pre-processing or feature engineering. The pytskit transformation module provides a comprehensive suite of these tools. The module is organized into two categories: **7** essential normalization and scaling methods (Z-normalization, Min-Max, mean, median, uniform, sigmoid and tanh) and **17** transformation models designed for feature extraction.

.. contents::
   :local:
   :depth: 1
   :backlinks: none
   :class: tk-jump



Normalization Methods
---------------------

**7** normalization and scaling methods:


.. autosummary::
   :toctree: generated/
   :nosignatures:

   ~pytskit.transform.ZNormalizer
   ~pytskit.transform.MinMaxNormalizer
   ~pytskit.transform.MeanNormalizer
   ~pytskit.transform.MedianNormalizer
   ~pytskit.transform.UnitNormalizer
   ~pytskit.transform.SigmoidNormalizer
   ~pytskit.transform.TanhNormalizer


Base Transform
--------------

All transformation models inherit from the base ``BaseTransform`` class:


.. autosummary::
   :toctree: generated/
   :nosignatures:

   ~pytskit.transform.BaseTransform


Transformation Models
---------------------

**17** transformation models for time series transformation:

.. autosummary::
   :toctree: generated/
   :nosignatures:

   ~pytskit.transform.BagOfWords
   ~pytskit.transform.Catch22
   ~pytskit.transform.MatrixProfile
   ~pytskit.transform.TSCRTF
   ~pytskit.transform.GramianAngularField
   ~pytskit.transform.MarkovTransitionField
   ~pytskit.transform.RecurrencePlot
   ~pytskit.transform.JointRecurrencePlot
   ~pytskit.transform.ShapeletTransform
   ~pytskit.transform.ACF
   ~pytskit.transform.PowerSpectrum
   ~pytskit.transform.PAA
   ~pytskit.transform.DWT
   ~pytskit.transform.Slope
   ~pytskit.transform.Derivative
   ~pytskit.transform.HOG1D
   ~pytskit.transform.SlidingWindowSegmenter
