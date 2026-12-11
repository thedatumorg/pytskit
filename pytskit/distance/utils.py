import numpy as np

def unify_shape(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X)

    if X.ndim == 1:
        # for single univariate time series: (1, 1, L)
        return X[None, None, :]
    elif X.ndim == 2:
        # for a batch of univariate time series: (B, 1, L)
        return X[:, None, :]
    elif X.ndim == 3:
        # for a batch of multivariate time series: (B, C, L)
        return X
    else:
        raise ValueError(
            f"Expected X with ndim in {{1, 2, 3}}, got {X.ndim} and shape {X.shape}"
        )
