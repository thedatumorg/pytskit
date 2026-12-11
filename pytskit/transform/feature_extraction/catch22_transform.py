# Adapted from sktime catch22 panel transform implementation
# https://github.com/sktime/sktime/blob/main/sktime/transformations/panel/

"""Catch22 features.

A transformer for the Catch22 features. The features themselves are computed by the
optional package ``pycatch22`` from the catch22 authors, which is not part of pytskit.
"""

# __author__ = ["MatthewMiddlehurst"]
__author__ = ["NikhilKumar"]
__all__ = ["Catch22"]

import os
import warnings
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted
from sklearn.utils import check_array

feature_names = [
    "DN_HistogramMode_5",
    "DN_HistogramMode_10",
    "SB_BinaryStats_diff_longstretch0",
    "DN_OutlierInclude_p_001_mdrmd",
    "DN_OutlierInclude_n_001_mdrmd",
    "CO_f1ecac",
    "CO_FirstMin_ac",
    "SP_Summaries_welch_rect_area_5_1",
    "SP_Summaries_welch_rect_centroid",
    "FC_LocalSimple_mean3_stderr",
    "CO_trev_1_num",
    "CO_HistogramAMI_even_2_5",
    "IN_AutoMutualInfoStats_40_gaussian_fmmi",
    "MD_hrv_classic_pnn40",
    "SB_BinaryStats_mean_longstretch1",
    "SB_MotifThree_quantile_hh",
    "FC_LocalSimple_mean1_tauresrat",
    "CO_Embed2_Dist_tau_d_expfit_meandiff",
    "SC_FluctAnal_2_dfa_50_1_2_logi_prop_r1",
    "SC_FluctAnal_2_rsrangefit_50_1_logi_prop_r1",
    "SB_TransitionMatrix_3ac_sumdiagcov",
    "PD_PeriodicityWang_th0_01",
]


PYCATCH22_HINT = (
    "Install it with: pip install \"pycatch22>=0.4.5,<0.6\" "
    "(note: pycatch22 is GPL-3.0 licensed, and pip may need a C compiler to build it)"
)


@lru_cache(maxsize=None)
def load_pycatch22():
    """Return the module with the catch22 feature functions, or explain how to install it."""
    try:
        import catch22_C

        installed = version("pycatch22")
    except (ImportError, PackageNotFoundError) as e:
        raise ImportError(
            "The catch22 features need the optional package 'pycatch22', which pytskit does "
            "not install. " + PYCATCH22_HINT
        ) from e
    if tuple(int(v) for v in installed.split(".")[:2]) >= (0, 6):
        raise ImportError(
            f"pycatch22 {installed} is installed, but versions from 0.6 on define some "
            "features differently. " + PYCATCH22_HINT
        )
    return catch22_C


def _verify_features(features, catch24):
    if isinstance(features, str):
        if features == "all":
            f_idx = [i for i in range(22)]
            if catch24:
                f_idx += [22, 23]
        elif features in feature_names:
            f_idx = [feature_names.index(features)]
        elif catch24 and features == "Mean":
            f_idx = [22]
        elif catch24 and features == "StandardDeviation":
            f_idx = [23]
        else:
            raise ValueError("Invalid feature selection.")
    elif isinstance(features, int):
        if features >= 0 and features < 22:
            f_idx = [features]
        elif catch24 and features == 22:
            f_idx = [22]
        elif catch24 and features == 23:
            f_idx = [23]
        else:
            raise ValueError("Invalid feature selection.")
    elif isinstance(features, (list, tuple)):
        if len(features) > 0:
            f_idx = []
            for f in features:
                if isinstance(f, str):
                    if f in feature_names:
                        f_idx.append(feature_names.index(f))
                    elif catch24 and f == "Mean":
                        f_idx.append(22)
                    elif catch24 and f == "StandardDeviation":
                        f_idx.append(23)
                    else:
                        raise ValueError("Invalid feature selection.")
                elif isinstance(f, int):
                    if f >= 0 and f < 22:
                        f_idx.append(f)
                    elif catch24 and f == 22:
                        f_idx.append(22)
                    elif catch24 and f == 23:
                        f_idx.append(23)
                    else:
                        raise ValueError("Invalid feature selection.")
                else:
                    raise ValueError("Invalid feature selection.")
        else:
            raise ValueError("Invalid feature selection.")
    else:
        raise ValueError("Invalid feature selection.")

    return f_idx

def is_int(x) -> bool:
    """Check if x is of integer type, but not boolean."""
    # boolean are subclasses of integers in Python, so explicitly exclude them
    return (
        isinstance(x, (int, np.integer))
        and not isinstance(x, bool)
        and not isinstance(x, np.timedelta64)
    )

def check_n_jobs(n_jobs: int) -> int:
    """Check `n_jobs` parameter according to the scikit-learn convention.

    Parameters
    ----------
    n_jobs : int, positive or -1
        The number of jobs for parallelization.

    Returns
    -------
    n_jobs : int
        Checked number of jobs.
    """
    # scikit-learn convention
    # https://scikit-learn.org/stable/glossary.html#term-n-jobs
    if n_jobs is None:
        return 1
    elif not is_int(n_jobs):
        raise ValueError(f"`n_jobs` must be None or an integer, but found: {n_jobs}")
    elif n_jobs < 0:
        return os.cpu_count() - n_jobs + 1
    else:
        return n_jobs


class Catch22(BaseEstimator, TransformerMixin):
    """Canonical Time-series Characteristics (Catch22).

    Overview: Input n series with d dimensions of length m
    Transforms series into the 22 Catch22 [1]_ features extracted from the hctsa [2]_
    toolbox.

    The features are computed by ``pycatch22``, which z-normalizes each series first, so
    they do not depend on the level or scale of the series. ``outlier_norm`` is kept for
    compatibility and has practically no effect.

    Parameters
    ----------
    features : int/str or List of int/str, optional, default="all"
        The Catch22 features to extract by feature index, feature name as a str or as a
        list of names or indices for multiple features. If "all", all features are
        extracted.

        Valid features are:
        ``DN_HistogramMode_5``, ``DN_HistogramMode_10``,
        ``SB_BinaryStats_diff_longstretch0``, ``DN_OutlierInclude_p_001_mdrmd``,
        ``DN_OutlierInclude_n_001_mdrmd``, ``CO_f1ecac``, ``CO_FirstMin_ac``,
        ``SP_Summaries_welch_rect_area_5_1``, ``SP_Summaries_welch_rect_centroid``,
        ``FC_LocalSimple_mean3_stderr``, ``CO_trev_1_num``,
        ``CO_HistogramAMI_even_2_5``, ``IN_AutoMutualInfoStats_40_gaussian_fmmi``,
        ``MD_hrv_classic_pnn40``, ``SB_BinaryStats_mean_longstretch1``,
        ``SB_MotifThree_quantile_hh``, ``FC_LocalSimple_mean1_tauresrat``,
        ``CO_Embed2_Dist_tau_d_expfit_meandiff``,
        ``SC_FluctAnal_2_dfa_50_1_2_logi_prop_r1``,
        ``SC_FluctAnal_2_rsrangefit_50_1_logi_prop_r1``,
        ``SB_TransitionMatrix_3ac_sumdiagcov``, ``PD_PeriodicityWang_th0_01``.
    catch24 : bool, optional, default=False
        Extract the mean and standard deviation as well as the 22 Catch22 features if
        true. If a List of specific features to extract is provided, "Mean" and/or
        "StandardDeviation" must be added to the List to extract these features.
    outlier_norm : bool, optional, default=False
        Normalise each series during the two outlier Catch22 features, which can take a
        while to process for large values.
    replace_nans : bool, optional, default=True
        Replace NaN or inf values from the Catch22 transform with 0.
    n_jobs : int, optional, default=1
        The number of jobs to run in parallel for transform. Requires multiple input
        cases. A value of -1 uses all CPU cores.

    See Also
    --------
    Catch22Classifier

    Notes
    -----
    Original Catch22 package implementations:
    https://github.com/DynamicsAndNeuralSystems/Catch22

    For the Java version, see
    https://github.com/uea-machine-learning/tsml/blob/master/src/main/java/tsml/transformers/Catch22.java

    References
    ----------
    .. [1] Lubba, C. H., Sethi, S. S., Knaute, P., Schultz, S. R., Fulcher, B. D., &
       Jones, N. S. (2019). catch22: Canonical time-series characteristics. Data Mining
       and Knowledge Discovery, 33(6), 1821-1852.

    .. [2] Fulcher, B. D., Little, M. A., & Jones, N. S. (2013). Highly comparative
       time-series analysis: the empirical structure of time series and their methods.
       Journal of the Royal Society Interface, 10(83), 20130048.
    """

    _tags = {
        # packaging info
        # --------------
        "authors": ["MatthewMiddlehurst"],
        "python_dependencies": "pycatch22",
        # estimator type
        # --------------
        "scitype:transform-input": "Series",
        "scitype:transform-output": "Primitives",
        "scitype:instancewise": True,
        "X_inner_mtype": "nested_univ",
        "y_inner_mtype": "None",
        "fit_is_empty": True,
    }

    def __init__(
        self,
        features="all",
        catch24=False,
        outlier_norm=False,
        replace_nans=False,
        n_jobs=1,
    ):
        self.features = features
        self.catch24 = catch24
        self.outlier_norm = outlier_norm
        self.replace_nans = replace_nans
        self.n_jobs = n_jobs

        self.features_arguments = (
            features
            if features != "all"
            else (
                feature_names + ["Mean", "StandardDeviation"]
                if catch24
                else feature_names
            )
        )

        if isinstance(features, str):
            if features == "all":
                self.n_transformed_features = 24 if catch24 else 22
            else:
                self.n_transformed_features = 1
        elif isinstance(features, (list, tuple)):
            self.n_transformed_features = len(features)
        else:
            raise ValueError("features must be a str, list or tuple")

        self._transform_features = None

        # fail early if the optional package is missing
        load_pycatch22()

        super().__init__()

    def fit(self, X, y=None):
        """Check the input and mark the transformer as fitted.

        Parameters
        ----------
        X : array-like of shape (n_instances, n_dimensions, series_length)
            The input time series.
        y : ignored

        Returns
        -------
        self : Catch22
            The fitted transformer.
        """
        # if fit is called, estimator is reset, including fitted state
        # self.reset()

        # # skip everything if fit_is_empty is True and we do not need to remember data
        # if self.get_tag("fit_is_empty") and not self.get_tag("remember_data", False):
        #     self._is_fitted = True
        #     return self

        # # if requires_y is set, y is required in fit and update
        # if self.get_tag("requires_y") and y is None:
        #     raise ValueError(f"{self.__class__.__name__} requires `y` in `fit`.")

        # # check and convert X/y
        # X_inner, y_inner = self._check_X_y(X=X, y=y)

        # # memorize X as self._X, if remember_data tag is set to True
        # if self.get_tag("remember_data", False):
        #     self._X = update_data(None, X_new=X_inner)

        # # skip the rest if fit_is_empty is True
        # if self.get_tag("fit_is_empty"):
        #     self._is_fitted = True
        #     return self

        # # checks and conversions complete, pass to inner fit
        # #####################################################
        # vectorization_needed = isinstance(X_inner, VectorizedDF)
        # self._is_vectorized = vectorization_needed
        # # we call the ordinary _fit if no looping/vectorization needed
        # if not vectorization_needed:
        #     self._fit(X=X_inner, y=y_inner)
        # else:
        #     # otherwise we call the vectorized version of fit
        #     self._vectorize("fit", X=X_inner, y=y_inner)

        # # this should happen last: fitted state is set to True
        # self._is_fitted = True

        self.is_fitted_ = True
        return self

    def transform(self, X, y=None):
        """Compute the Catch22 features.

        Parameters
        ----------
        X : array-like of shape (n_instances, n_dimensions, series_length)
            The input time series.
        y : ignored

        Returns
        -------
        features : pandas.DataFrame
            One row per instance and one column per feature and dimension.
        """
        # check whether is fitted
        check_is_fitted(self, 'is_fitted_')

        # input check and conversion for X/y
        X_inner = check_array(X, allow_nd=True, accept_sparse=False, dtype=None)
        y_inner = None

        metadata = {
            'n_samples': X_inner.shape[0],
            'n_features': X_inner.shape[1],
        }

        if X_inner.ndim == 3:
            metadata['n_series'] = X_inner.shape[1]
            metadata['n_timepoints'] = X_inner.shape[2]

        Xt = self._transform(X=X_inner, y=y_inner)
            
        X_out = Xt

        return X_out

    def fit_transform(self, X, y=None):
        """Fit the transformer and compute the Catch22 features of ``X``.

        Parameters
        ----------
        X : array-like of shape (n_instances, n_dimensions, series_length)
            The input time series.
        y : ignored

        Returns
        -------
        features : pandas.DataFrame
            One row per instance and one column per feature and dimension.
        """
        # Non-optimized default implementation; override when a better
        # method is possible for a given algorithm.
        return self.fit(X, y).transform(X, y)

    def _transform(self, X, y=None):
        """Transform data into the Catch22 features.

        Parameters
        ----------
        X : 3D numpy array of shape [n_instances, n_dimensions, n_features],
            input time series panel.
        y : ignored.

        Returns
        -------
        c22 : Pandas DataFrame of shape [n_instances, c*n_dimensions] where c is the
             number of features requested, containing Catch22 features for X.
        """
        n_instances = X.shape[0]

        f_idx = _verify_features(self.features, self.catch24)

        threads_to_use = check_n_jobs(self.n_jobs)

        c22_list = Parallel(n_jobs=threads_to_use)(
            delayed(self._transform_case)(
                X[i] if isinstance(X, np.ndarray) else X.iloc[i],
                f_idx,
            )
            for i in range(n_instances)
        )


        if self.replace_nans:
            c22_list = np.nan_to_num(c22_list, False, 0, 0, 0)

        return pd.DataFrame(c22_list)

    def _compute_feature(self, series, feature):
        """Compute one feature, given by its index, of a 1D series."""
        series = np.asarray(series, dtype=np.float64)
        if feature == 22:
            return np.mean(series)
        if feature == 23:
            return np.std(series)

        name = feature_names[int(feature)]
        if self.outlier_norm and name.startswith("DN_OutlierInclude"):
            std = np.std(series)
            if std > 0:
                series = (series - np.mean(series)) / std
        return getattr(load_pycatch22(), name)(series.tolist())

    def _transform_case(self, X, f_idx):
        c22 = np.zeros(len(f_idx) * len(X))

        if self._transform_features is not None and len(
            self._transform_features
        ) == len(c22):
            transform_feature = self._transform_features
        else:
            transform_feature = [True] * len(c22)

        for i in range(len(X)):
            series = X[i] if isinstance(X, np.ndarray) else X.iloc[i]
            for n, feature in enumerate(f_idx):
                pos = i * len(f_idx) + n
                if transform_feature[pos]:
                    c22[pos] = self._compute_feature(series, feature)

        return c22

    def _transform_single_feature(self, X, feature, case_id=None):
        if isinstance(feature, (int, np.integer)) or isinstance(feature, float):
            if feature > 21 or feature < 0:
                raise ValueError("Invalid catch22 feature ID")
        elif isinstance(feature, str):
            if feature in feature_names:
                feature = feature_names.index(feature)
            else:
                raise ValueError("Invalid catch22 feature name")
        else:
            raise ValueError("catch22 feature name or ID required")

        if len(X.shape) > 2:
            n_instances, n_dims, series_length = X.shape

            if n_dims > 1:
                raise ValueError(
                    "transform_single_feature can only handle univariate series "
                    "currently."
                )

            X = np.reshape(X, (n_instances, -1))
        else:
            n_instances, series_length = X.shape

        threads_to_use = check_n_jobs(self.n_jobs)

        if self.n_jobs == -1:
            threads_to_use = 1
            warnings.warn(
                "``n_jobs`` default was changed to 1 from -1 in version 0.13.4. "
                "In version 0.15 a value of -1 will use all CPU cores instead of the "
                "current 1 CPU core.",
                stacklevel=2,
            )

        c22_list = Parallel(n_jobs=threads_to_use)(
            delayed(self._compute_feature)(X[i], feature)
            for i in range(n_instances)
        )

        if self.replace_nans:
            c22_list = np.nan_to_num(c22_list, False, 0, 0, 0)

        return np.asarray(c22_list)

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator.

        Parameters
        ----------
        parameter_set : str, default="default"
            Name of the set of test parameters to return, for use in tests. If no
            special parameters are defined for a value, will return `"default"` set.

        Returns
        -------
        params : dict or list of dict, default = {}
            Parameters to create testing instances of the class
            Each dict are parameters to construct an "interesting" test instance, i.e.,
            `MyClass(**params)` or `MyClass(**params[i])` creates a valid test instance.
            `create_test_instance` uses the first (or only) dictionary in `params`
        """
        param1 = {}
        param2 = {"features": "DN_HistogramMode_5"}
        return [param1, param2]
