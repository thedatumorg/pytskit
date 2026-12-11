Classification
==============

Time series classification involves training a model to map an input time series to a discrete class label. Any classification problem with a notion of ordering can be reformulated as a time series classification problem. pytskit's classification module represents a highly comprehensive toolkit, integrating an expansive selection of **55** distinct methods, spanning established statistical approaches, advanced deep learning architectures, and modern foundation models. However, the module extends beyond a simple repository of algorithms by providing a robust, end-to-end pipeline for model execution and validation. This unified framework enables users to seamlessly train and test various methods on custom datasets and widely recognized benchmarks, such as the UCR Time Series Archive. To support rigorous comparative analysis, the pipeline automatically computes a suite of essential evaluation metrics, including accuracy, F1-score, precision, and recall.

.. contents::
   :local:
   :depth: 1
   :backlinks: none
   :class: tk-jump



Base Classifiers
----------------

All statistical classifiers inherit from the base ``TimeSeriesClassifier`` class:

.. autosummary::
   :toctree: generated/
   :nosignatures:

   ~pytskit.classification.TimeSeriesClassifier


On the other hand, all deep learning classifiers inherit from the base ``DeepLearningClassifier`` class:

.. autosummary::
   :toctree: generated/
   :nosignatures:

   ~pytskit.classification.DeepLearningClassifier


Simple Methods
--------------

**2** simple classification methods:

.. autosummary::
   :toctree: generated/
   :nosignatures:

   ~pytskit.classification.Ridge
   ~pytskit.classification.SupportVectorClassifier


Feature Extraction Methods
---------------------------

**3** Feature-based classification approaches:

.. autosummary::
   :toctree: generated/
   :nosignatures:

   ~pytskit.classification.MatrixProfileClassifier
   ~pytskit.classification.Catch22Classifier
   ~pytskit.classification.FreshPRINCE


Distance-Based Methods
----------------------

**4** Classifiers using distance measures (``1NN+DTW`` and ``1NN+ShapeDTW`` are counted separately):

.. autosummary::
   :toctree: generated/
   :nosignatures:

   ~pytskit.classification.OneNNTSClassifier
   ~pytskit.classification.KNeighborsTSClassifier
   ~pytskit.classification.ProximityForest


Shapelet-Based Methods
-----------------------

**4** Discriminative subsequence-based approaches:


.. autosummary::
   :toctree: generated/
   :nosignatures:

   ~pytskit.classification.RandomDilatedShapeletClassifier
   ~pytskit.classification.ShapeletTransformClassifier
   ~pytskit.classification.LearningShapelets
   ~pytskit.classification.CrossEntropyLearningShapelets


Randomized Kernel Methods
--------------------------

**5** Methods using randomized convolutional kernels:


.. autosummary::
   :toctree: generated/
   :nosignatures:

   ~pytskit.classification.RocketClassifier
   ~pytskit.classification.MinirocketClassifier
   ~pytskit.classification.MultiRocketClassifier
   ~pytskit.classification.HydraClassifier
   ~pytskit.classification.ArsenalClassifier


Interval-Based Methods
-----------------------

**7** Methods using time series intervals:


.. autosummary::
   :toctree: generated/
   :nosignatures:

   ~pytskit.classification.Quant
   ~pytskit.classification.CanonicalIntervalForest
   ~pytskit.classification.ContinuousIntervalTree
   ~pytskit.classification.DrCIFClassifier
   ~pytskit.classification.TSForestClassifier
   ~pytskit.classification.RandomIntervalSpectralEnsemble
   ~pytskit.classification.R_STSFClassifier


Dictionary-Based Methods
------------------------

**10** Methods using symbolic representations and bag-of-words approaches:


.. autosummary::
   :toctree: generated/
   :nosignatures:

   ~pytskit.classification.WEASEL
   ~pytskit.classification.BOSSEnsemble
   ~pytskit.classification.BOSSVS
   ~pytskit.classification.ContractableBOSSClassifier
   ~pytskit.classification.BossSPClassifier
   ~pytskit.classification.SAXVSM
   ~pytskit.classification.WEASEL_V2
   ~pytskit.classification.MUSE
   ~pytskit.classification.TSBFClassifier
   ~pytskit.classification.TemporalDictionaryEnsemble


Deep Learning Methods
--------------------------

**18** Neural network-based classifiers:

.. autosummary::
   :toctree: generated/
   :nosignatures:

   ~pytskit.classification.CNNClassifier
   ~pytskit.classification.ResNetClassifier
   ~pytskit.classification.GRUFCNClassifier
   ~pytskit.classification.OmniScaleCNNClassifier
   ~pytskit.classification.gMLPClassifier
   ~pytskit.classification.TWIESNClassifier
   ~pytskit.classification.LITEClassifier
   ~pytskit.classification.LSTM_FCNClassifier
   ~pytskit.classification.DKNClassifier
   ~pytskit.classification.InceptionTimeClassifier
   ~pytskit.classification.HInceptionTimeClassifier
   ~pytskit.classification.InceptionTimeEnsembleClassifier
   ~pytskit.classification.MACNNClassifier
   ~pytskit.classification.MLPClassifier
   ~pytskit.classification.TapNetClassifier
   ~pytskit.classification.TCNClassifier
   ~pytskit.classification.tlenetClassifier
   ~pytskit.classification.XCMClassifier


Foundation Models
-----------------

**2** foundation models:

.. autosummary::
   :toctree: generated/
   :nosignatures:

   ~pytskit.classification.FPTClassifier
   ~pytskit.classification.FlowFormerClassifier
