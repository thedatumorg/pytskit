Forecasting
===========

Time series forecasting involves modeling historical, time-ordered data to predict future values. The forecasting module currently supports **93** methods, including 23 statistical methods, 14 machine learning methods, 44 deep learning architectures, and 12 emerging foundation models. Consistent with the other modules, the forecasting module provides both end-to-end pipelines and a suite of widely-adopted evaluation metrics to facilitate user-friendly application and support rigorous comparative studies.

.. contents::
   :local:
   :depth: 1
   :backlinks: none
   :class: tk-jump



Base Forecaster
---------------

All forecasters inherit from the base ``BaseForecaster`` class. Statistical methods further inherit ``StatisticalForecaster`` class; machine learning models inherit ``SklearnForecaster`` class; deep learning and foundation models inherit ``DeepLearningForecaster`` class.

.. autosummary::
   :toctree: generated/
   :nosignatures:

   ~pytskit.forecasting.BaseForecaster
   ~pytskit.forecasting.StatisticalForecaster
   ~pytskit.forecasting.SklearnForecaster
   ~pytskit.forecasting.DeepLearningForecaster


Statistical Models
------------------

**23** classical statistical methods and ARIMA variants:

.. autosummary::
   :toctree: generated/
   :nosignatures:

   ~pytskit.forecasting.ADIDAForecaster
   ~pytskit.forecasting.ArchForecaster
   ~pytskit.forecasting.ArimaForecaster
   ~pytskit.forecasting.AutoArimaForecaster
   ~pytskit.forecasting.AutoCESForecaster
   ~pytskit.forecasting.AutoETSForecaster
   ~pytskit.forecasting.AutoRegressiveForecaster
   ~pytskit.forecasting.BATSForecaster
   ~pytskit.forecasting.CrostonForecaster
   ~pytskit.forecasting.ETSForecaster
   ~pytskit.forecasting.ExponentialSmoothingForecaster
   ~pytskit.forecasting.GArchForecaster
   ~pytskit.forecasting.HoltwintersForecaster
   ~pytskit.forecasting.IMAPAForecaster
   ~pytskit.forecasting.KalmanFilterForecaster
   ~pytskit.forecasting.NaiveDriftForecaster
   ~pytskit.forecasting.NaiveMeanForecaster
   ~pytskit.forecasting.NaiveMovingAverageForecaster
   ~pytskit.forecasting.NaiveSeasonalForecaster
   ~pytskit.forecasting.SArimaForecaster
   ~pytskit.forecasting.SimpleExpSmoothingForecaster
   ~pytskit.forecasting.TBATSForecaster
   ~pytskit.forecasting.ThetaForecaster


Machine Learning Models
-----------------------

**14** machine learning models:

.. autosummary::
   :toctree: generated/
   :nosignatures:

   ~pytskit.forecasting.AdaBoostForecaster
   ~pytskit.forecasting.DecisionTreeForecaster
   ~pytskit.forecasting.ElasticNetForecaster
   ~pytskit.forecasting.ExterTreesForecaster
   ~pytskit.forecasting.GradientBoostingForecaster
   ~pytskit.forecasting.HuberForecaster
   ~pytskit.forecasting.KNeighborsForecaster
   ~pytskit.forecasting.LassoForecaster
   ~pytskit.forecasting.LightGBMRegressionTreeForecaster
   ~pytskit.forecasting.LinearRegressionForecaster
   ~pytskit.forecasting.RandomForestForecaster
   ~pytskit.forecasting.RidgeForecaster
   ~pytskit.forecasting.SVRForecaster
   ~pytskit.forecasting.XGBoostForecaster


Deep Learning Models
--------------------

**44** transformer-based, CNN, RNN, and MLP-based forecasters:

.. autosummary::
   :toctree: generated/
   :nosignatures:

   ~pytskit.forecasting.AutoFormerForecaster
   ~pytskit.forecasting.BiLSTMForecaster
   ~pytskit.forecasting.CNNForecaster
   ~pytskit.forecasting.CrossFormerForecaster
   ~pytskit.forecasting.CycleiTransformerForecaster
   ~pytskit.forecasting.CycleNetForecaster
   ~pytskit.forecasting.DLinearForecaster
   ~pytskit.forecasting.DuetForecaster
   ~pytskit.forecasting.ETSFormerForecaster
   ~pytskit.forecasting.FedFormerForecaster
   ~pytskit.forecasting.FiLMForecaster
   ~pytskit.forecasting.FITSForecaster
   ~pytskit.forecasting.FreTSForecaster
   ~pytskit.forecasting.GRUForecaster
   ~pytskit.forecasting.InFormerForecaster
   ~pytskit.forecasting.ITransformerForecaster
   ~pytskit.forecasting.LDlinearForecaster
   ~pytskit.forecasting.LightTS_forecaster
   ~pytskit.forecasting.LSTMForecaster
   ~pytskit.forecasting.MambaForecaster
   ~pytskit.forecasting.MICNForecaster
   ~pytskit.forecasting.NBeatsForecaster
   ~pytskit.forecasting.NLinearForecaster
   ~pytskit.forecasting.Nonstationary_Transformer_forecaster
   ~pytskit.forecasting.PatchMLPForecaster
   ~pytskit.forecasting.PatchTSTForecaster
   ~pytskit.forecasting.Pyraformer_forecaster
   ~pytskit.forecasting.ReformerForecaster
   ~pytskit.forecasting.ResNetForecaster
   ~pytskit.forecasting.RMLPForecaster
   ~pytskit.forecasting.RNNForecaster
   ~pytskit.forecasting.SCINetForecaster
   ~pytskit.forecasting.SegRNNForecaster
   ~pytskit.forecasting.Seq2seqForecaster
   ~pytskit.forecasting.SimMTMForecaster
   ~pytskit.forecasting.SparseTSFForecaster
   ~pytskit.forecasting.TCNForecaster
   ~pytskit.forecasting.TFTForecaster
   ~pytskit.forecasting.TiDEForecaster
   ~pytskit.forecasting.TimeMixerForecaster
   ~pytskit.forecasting.TimesNetForecaster
   ~pytskit.forecasting.TimeXerForecaster
   ~pytskit.forecasting.Transformer_forecaster
   ~pytskit.forecasting.TSMixerForecaster


Foundation Models
-----------------

**12** Pre-trained Large Time Series Models and Foundation Models:

.. autosummary::
   :toctree: generated/
   :nosignatures:

   ~pytskit.forecasting.ChronosForecaster
   ~pytskit.forecasting.GPT4TSForecaster
   ~pytskit.forecasting.MOMENTForecaster
   ~pytskit.forecasting.SundialForecaster
   ~pytskit.forecasting.TabPFNForecaster
   ~pytskit.forecasting.TESTForecaster
   ~pytskit.forecasting.TimeLLMForecaster
   ~pytskit.forecasting.TimesFMForecaster
   ~pytskit.forecasting.TiRexForecaster
   ~pytskit.forecasting.TotoFMForecaster
   ~pytskit.forecasting.UniTimeForecaster
   ~pytskit.forecasting.UniTSForecaster
