"""BossSP classifiers.

This Classifier based on Dictionary based BOSS classifiers with SFA transform. It also uses ensemble and Spatial Pyramid
"""

__author__ = ["wocqcm2"]
__all__ = ["BossSPClassifier"]

import math

import numpy as np
from sklearn.model_selection import cross_val_score
from pytskit.classification.classifier import TimeSeriesClassifier
from sklearn.utils import check_random_state

from .boss import IndividualBOSS


class BossSPClassifier(TimeSeriesClassifier):
    """Ensemble of Bag of Symbolic Fourier Approximation Symbols (BOSS) with Spatial Pyramid (SP) pooling.

    Implementation of BOSS Ensemble from Large (2019). [1]_

    This class implements an enhanced BOSS model by integrating Spatial Pyramid (SP) pooling,
    which provides a multi-resolution approach to time series classification. The SP pooling
    allows the BOSS model to capture both local and global patterns within time series data,
    enhancing classification performance, especially in tasks where capturing information
    at multiple scales is beneficial.

    The BOSS model is a dictionary-based classifier that utilizes the Symbolic Fourier
    Approximation (SFA) transform to convert time series into a symbolic representation,
    enabling efficient similarity measurement and classification. This implementation supports
    both single BOSS models and an ensemble of BOSS classifiers, where the ensemble is formed
    by selecting classifiers within a specified accuracy threshold of the best classifier.

    Parameters
    ----------
    threshold : float, default=0.92
        Threshold for selecting classifiers into the ensemble based on their accuracy.
    max_ensemble_size : int, default=500
        Maximum number of classifiers to retain in the ensemble.
    max_win_len_prop : float, default=1
        Maximum window length proportion relative to the series length.
    min_window : int, default=10
        Minimum window size for the SFA transform.
    feature_selection : str, default="none"
        This parameter is required by IndividualBOSS classifier. Method used for feature selection. Options include "none", "chi2", and "random".
    use_boss_distance : bool, default=True
        This parameter is required by IndividualBOSS classifier. Flag to use the BOSS-specific distance measure for classification.
    alphabet_size : default = 2
        This parameter is required by IndividualBOSS classifier. Number of possible letters (values) for each word.
    n_jobs : int, default=1
        This parameter is required by IndividualBOSS classifier. Number of parallel jobs to run for fitting and predicting.
    random_state : int or None, default=47
        Seed for random, integer.
    sp_levels : int, default=3
        Number of levels for the Spatial Pyramid pooling.
    save_words : bool, default = True
        This parameter is required by IndividualBOSS classifier.
        Whether to keep NumPy array of words in SFA transformation even after
        the dictionary of words is returned. If True, the array is saved, which
        can shorten the time to calculate dictionaries using a shorter
        `word_length` (since the last "n" letters can be removed).
    norm : bool, default = False
        Whether to normalize words by dropping the first Fourier coefficient.

    Attributes
    ----------
    n_classes_ : int
        The number of unique classes or labels in the training data.
    classes_ : list
        The classes labels.
    n_instances_ : int
        Number of instances. Extracted from the data.
    n_estimators_ : int
        The final number of classifiers used.
    series_length_ : int
        Length of all series (assumed equal).
    estimators_ : list of IndividualBOSS objects
        The list of IndividualBOSS classifiers that were selected to form the ensemble. Each object in this list is an
        instance of the IndividualBOSS class and has been fitted to the training data.
    weights_ : array-like, shape = [n_estimators]
        The weights assigned to each classifier in the ensemble, based on their respective accuracies.
    max_window : int or None
        The actual maximum window size used for the BOSS transformation. This value is derived from the
        `max_win_len_prop` parameter and the length of the time series.


    References
    ----------
    .. [1] James Large, Anthony Bagnall, Simon Malinowski, Romain Tavenard, "On Time Series
        Classification with Dictionary-Based Classifiers",
        Available at: https://core.ac.uk/reader/196593730
    """

    _tags = {
        "capability:train_estimate": True,
        "capability:multithreading": True,
        "classifier_type": "dictionary",
        "capability:predict_proba": True,
        "python_dependencies": "numba",
    }

    def __init__(
        self,
        threshold=0.92,
        max_ensemble_size=500,
        max_win_len_prop=1,
        min_window=10,
        feature_selection="none",
        use_boss_distance=True,
        alphabet_size=2,
        n_jobs=1,
        random_state=None,
        sp_levels=3,
        save_words=False,
        norm=False,
        max_window=None,
        win_inc=1
    ):
        self.threshold = threshold
        self.max_ensemble_size = max_ensemble_size
        self.max_win_len_prop = max_win_len_prop
        self.min_window = min_window

        self.n_jobs = n_jobs
        self.random_state = random_state
        self.use_boss_distance = use_boss_distance

        self.estimators_ = []
        self.n_estimators_ = 0
        self.series_length_ = 0
        self.n_instances_ = 0
        self.feature_selection = feature_selection

        # Just an example list; you can adjust as desired
        self._word_lengths = [16, 14, 12, 10, 8]
        self._norm_options = [True, False]
        self.alphabet_size = alphabet_size

        self.sp_levels = sp_levels
        self.save_words = save_words
        self.norm = norm
        self.win_inc = win_inc
        self._weight_sum = 0
        self.weights_ = None
        self.max_window = max_window

    def fit(self, X, y):
        """Fits a BOSS ensemble with Spatial Pyramid pooling to the training data."""
        # Expect X.shape = (n_instances, n_dimensions, series_length)
        self.n_instances_, _, self.series_length_ = X.shape

        # Compute the real max_window from proportion if not provided
        if self.max_window is None:
            self.max_window = int(self.series_length_ * self.max_win_len_prop)

        # Just in case, ensure increments make sense
        max_window_searches = max(1, self.series_length_ // 4)
        self.win_inc = max(
            1, int((self.max_window - self.min_window) / max_window_searches)
        )

        # Prepare to store cross-val results
        param_results = []  # will hold tuples of (boss_params, accuracy)

        # For each "level" in the Spatial Pyramid
        for level in range(self.sp_levels):
            reduced_length = self.series_length_ // (2 ** level)
            if reduced_length < self.min_window:
                # If the reduced length is below min_window, skip further levels
                break

            # For each combination of (win_size, word_len, norm) ...
            for (win_size, word_len, norm) in self._generate_param_combinations():
                if win_size > reduced_length:
                    continue

                boss = IndividualBOSS(
                    window_size=win_size,
                    word_length=word_len,
                    norm=norm,
                    alphabet_size=self.alphabet_size,
                    save_words=self.save_words,
                    use_boss_distance=self.use_boss_distance,
                    feature_selection=self.feature_selection,
                    n_jobs=self.n_jobs,
                    random_state=self.random_state,
                )

                # Cross-validate once for this parameter combo
                acc = cross_val_score(boss, X, y, cv=5, n_jobs=self.n_jobs).mean()
                param_results.append((level, win_size, word_len, norm, acc))

        # Now find the best accuracy among all combos
        if not param_results:
            # In case no valid combos were found (very small series?)
            self.n_estimators_ = 0
            self.weights_ = []
            return self

        best_accuracy = max(r[4] for r in param_results)
        threshold_acc = best_accuracy * self.threshold

        # Select combos that meet the threshold
        chosen = [(l, w, wl, nm, a) for (l, w, wl, nm, a) in param_results
                  if a >= threshold_acc]

        # Sort them descending by accuracy
        chosen.sort(key=lambda x: x[4], reverse=True)

        # If we want to enforce a max_ensemble_size, limit the chosen set
        if len(chosen) > self.max_ensemble_size:
            chosen = chosen[: self.max_ensemble_size]

        # Fit each chosen combo once, store the final classifiers
        self.estimators_ = []
        self.weights_ = []
        for (level, win_size, word_len, norm, acc) in chosen:
            boss = IndividualBOSS(
                window_size=win_size,
                word_length=word_len,
                norm=norm,
                alphabet_size=self.alphabet_size,
                save_words=self.save_words,
                use_boss_distance=self.use_boss_distance,
                feature_selection=self.feature_selection,
                n_jobs=self.n_jobs,
                random_state=self.random_state,
            )
            boss.fit(X, y)
            
            self.estimators_.append(boss)

            # Example weighting by accuracy^4
            weight = math.pow(acc, 4) if acc > 0 else 1e-9
            self.weights_.append(weight)

        self.n_estimators_ = len(self.estimators_)
        self.classes_ = np.unique(y)
        self.n_classes_ = len(self.classes_)
        self._class_dictionary = {
            class_val: index for index, class_val in enumerate(self.classes_)
        }
        self._weight_sum = np.sum(self.weights_)

        return self

    def predict(self, X) -> np.ndarray:
        """Predict class values of n instances in X."""
        rng = check_random_state(self.random_state)
        proba = self.predict_proba(X)
        return np.array(
            [
                self.classes_[int(rng.choice(np.flatnonzero(row == row.max())))]
                for row in proba
            ]
        )

    def predict_proba(self, X) -> np.ndarray:
        """Predict class probabilities for n instances in X."""
        sums = np.zeros((X.shape[0], self.n_classes_))
        for n, clf in enumerate(self.estimators_):
            preds = clf.predict(X)
            for i, label in enumerate(preds):
                sums[i, self._class_dictionary[label]] += self.weights_[n]

        return sums / (self._weight_sum if self._weight_sum != 0 else 1)

    def _generate_param_combinations(self):
        """Helper method to generate combinations of parameters."""
        # Walk through the range of window sizes with increment self.win_inc
        for win_size in range(self.min_window, self.max_window + 1, self.win_inc):
            for word_len in self._word_lengths:
                for norm in self._norm_options:
                    yield (win_size, word_len, norm)