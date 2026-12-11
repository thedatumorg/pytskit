import numpy as np
import pandas as pd
from sklearn.utils.validation import check_consistent_length

# Define valid input types for X and y
VALID_X_TYPES = (pd.DataFrame, np.ndarray)  # valid types: nested pd.DataFrame or 2d/3d np.array
VALID_Y_TYPES = (pd.Series, np.ndarray)  # valid types: 1d pd.Series or np.array

def check_X(
    X,
    enforce_univariate=False,
    enforce_min_instances=1,
    enforce_min_columns=1,
    coerce_to_numpy=False,
    coerce_to_pandas=False,
):
    """
    Validate input X.

    Parameters
    ----------
    X : pd.DataFrame or np.ndarray
        Input data
    enforce_univariate : bool, optional (default=False)
        Enforce that X is univariate.
    enforce_min_instances : int, optional (default=1)
        Enforce minimum number of instances.
    enforce_min_columns : int, optional (default=1)
        Enforce minimum number of columns (or time-series variables).
    coerce_to_numpy : bool, optional (default=False)
        If True, X will be coerced to a 3-dimensional numpy array.
    coerce_to_pandas : bool, optional (default=False)
        If True, X will be coerced to a nested pandas DataFrame.

    Returns
    -------
    X : pd.DataFrame or np.ndarray
        Validated and possibly transformed input data.

    Raises
    ------
    ValueError
        If X is not valid.
    """
    if coerce_to_pandas and coerce_to_numpy:
        raise ValueError("Cannot set both `coerce_to_pandas` and `coerce_to_numpy` to True")

    if not isinstance(X, VALID_X_TYPES):
        raise ValueError(f"X must be a pd.DataFrame or np.ndarray, but found: {type(X)}")

    if isinstance(X, np.ndarray):
        # Check if the numpy array has valid dimensions
        if X.ndim == 2:
            X = X.reshape(X.shape[0], 1, X.shape[1])
        elif X.ndim == 1 or X.ndim > 3:
            raise ValueError(f"X must be a 2 or 3-dimensional array, but found shape: {X.shape}")

    # Enforce minimum number of columns
    n_columns = X.shape[1]
    if n_columns < enforce_min_columns:
        raise ValueError(f"X must have at least {enforce_min_columns} columns, but found {n_columns}.")

    # Enforce univariate data
    if enforce_univariate and n_columns > 1:
        raise ValueError(f"X must be univariate with shape[1] == 1, but found shape[1] == {n_columns}.")

    # Enforce minimum number of instances
    if enforce_min_instances > 0:
        _enforce_min_instances(X, min_instances=enforce_min_instances)

    if coerce_to_numpy and isinstance(X, pd.DataFrame):
        X = _from_nested_to_3d_numpy(X)
    elif coerce_to_pandas and isinstance(X, np.ndarray):
        X = _from_3d_numpy_to_nested(X)

    return X

def check_y(y, enforce_min_instances=1, coerce_to_numpy=False):
    """
    Validate input y.

    Parameters
    ----------
    y : pd.Series or np.ndarray
        Target data.
    enforce_min_instances : int, optional (default=1)
        Enforce minimum number of instances.
    coerce_to_numpy : bool, optional (default=False)
        If True, y will be coerced to a numpy array.

    Returns
    -------
    y : pd.Series or np.ndarray
        Validated target data.

    Raises
    ------
    ValueError
        If y is not valid.
    """
    if not isinstance(y, VALID_Y_TYPES):
        raise ValueError(f"y must be a pd.Series or np.ndarray, but found: {type(y)}")

    if enforce_min_instances > 0:
        _enforce_min_instances(y, min_instances=enforce_min_instances)

    if coerce_to_numpy and isinstance(y, pd.Series):
        y = y.to_numpy()

    return y

def check_X_y(
    X,
    y,
    enforce_univariate=False,
    enforce_min_instances=1,
    enforce_min_columns=1,
    coerce_to_numpy=False,
    coerce_to_pandas=False,
):
    """
    Validate input X and y.

    Parameters
    ----------
    X : pd.DataFrame or np.ndarray
        Input data.
    y : pd.Series or np.ndarray
        Target data.
    enforce_univariate : bool, optional (default=False)
        Enforce that X is univariate.
    enforce_min_instances : int, optional (default=1)
        Enforce minimum number of instances.
    enforce_min_columns : int, optional (default=1)
        Enforce minimum number of columns.
    coerce_to_numpy : bool, optional (default=False)
        If True, X will be coerced to a numpy array.
    coerce_to_pandas : bool, optional (default=False)
        If True, X will be coerced to a pandas DataFrame.

    Returns
    -------
    X : pd.DataFrame or np.ndarray
        Validated input data.
    y : pd.Series or np.ndarray
        Validated target data.
    """
    y = check_y(y, coerce_to_numpy=coerce_to_numpy)
    check_consistent_length(X, y)
    X = check_X(
        X,
        enforce_univariate=enforce_univariate,
        enforce_min_columns=enforce_min_columns,
        enforce_min_instances=enforce_min_instances,
        coerce_to_numpy=coerce_to_numpy,
        coerce_to_pandas=coerce_to_pandas,
    )
    return X, y

def _enforce_min_instances(x, min_instances=1):
    """Ensure that the input has at least the required minimum number of instances."""
    n_instances = x.shape[0]
    if n_instances < min_instances:
        raise ValueError(f"Found array with {n_instances} instance(s), but a minimum of {min_instances} is required.")

def _from_nested_to_3d_numpy(X):
    """Convert a nested pandas DataFrame to a 3-dimensional numpy array."""
    return np.stack(X.applymap(lambda cell: np.asarray(cell)).values)

def _from_3d_numpy_to_nested(X):
    """Convert a 3-dimensional numpy array to a nested pandas DataFrame."""
    return pd.DataFrame({i: [X[:, i, :]] for i in range(X.shape[1])})
