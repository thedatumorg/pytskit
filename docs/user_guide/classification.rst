Classification
==========================

Time series classification involves training a model to map an input time series to a discrete class label. Any classification problem with a notion of ordering can be reformulated as a time series classification problem. pytskit's classification module represents a highly comprehensive toolkit, integrating an expansive selection of **55** distinct methods, spanning established statistical approaches, advanced deep learning architectures, and modern foundation models. However, the module extends beyond a simple repository of algorithms by providing a robust, end-to-end pipeline for model execution and validation. This unified framework enables users to seamlessly train and test various methods on custom datasets and widely recognized benchmarks, such as the UCR Time Series Archive. To support rigorous comparative analysis, the pipeline automatically computes a suite of essential evaluation metrics, including accuracy, F1-score, precision, and recall.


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

Optionally, normalize the data. The normalizer is fitted on the training set:

.. code-block:: python

   from pytskit.transform import create_normalizer

   normalizer, X_train = create_normalizer("minmax", X_train)
   X_test = normalizer.transform(X_test)

Deep learning classifiers need integer labels, so we encode them before training:

.. code-block:: python

   from sklearn.preprocessing import LabelEncoder

   encoder = LabelEncoder()
   y_train = encoder.fit_transform(y_train)
   y_test = encoder.transform(y_test)

Now train a classifier and predict. Here we use ``RocketClassifier``:

.. code-block:: python

   from pytskit.classification import RocketClassifier

   model = RocketClassifier(random_state=0)
   model.fit(X_train, y_train)
   y_pred = model.predict(X_test)

Finally, compute the metrics:

.. code-block:: python

   from pytskit.utils import compute_classification_metrics

   results = compute_classification_metrics(y_test, y_pred).iloc[0]
   print(f"Accuracy: {results['acc']:.4f}, Precision: {results['precision']:.4f}, "
         f"Recall: {results['recall']:.4f}, F1: {results['f1']:.4f}")

.. code-block:: console

   Accuracy: 0.8743, Precision: 0.8822, Recall: 0.8908, F1: 0.8751

All classifiers are listed in the :doc:`API reference </api/classification>`.
