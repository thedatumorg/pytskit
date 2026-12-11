"""
This function is adapted from [TimeEval-algorithms] by [CodeLionX&wenig]
Original source: [https://github.com/TimeEval/TimeEval-algorithms]
"""

from __future__ import division
from __future__ import print_function

import numpy as np
from sklearn.decomposition import PCA
from typing import Optional

from .base import BaseDetector
from sklearn.utils.validation import check_is_fitted
from sklearn.utils.validation import check_array
from scipy.spatial.distance import cdist

class Robust_PCA:
    def __init__(self, D, mu=None, lmbda=None):
        self.D = D
        self.S = np.zeros(self.D.shape)
        self.Y = np.zeros(self.D.shape)

        if mu:
            self.mu = mu
        else:
            self.mu = np.prod(self.D.shape) / (4 * np.linalg.norm(self.D, ord=1))

        self.mu_inv = 1 / self.mu

        if lmbda:
            self.lmbda = lmbda
        else:
            self.lmbda = 1 / np.sqrt(np.max(self.D.shape))

    @staticmethod
    def frobenius_norm(M):
        return np.linalg.norm(M, ord='fro')

    @staticmethod
    def shrink(M, tau):
        return np.sign(M) * np.maximum((np.abs(M) - tau), np.zeros(M.shape))

    def svd_threshold(self, M, tau):
        U, S, V = np.linalg.svd(M, full_matrices=False)
        return np.dot(U, np.dot(np.diag(self.shrink(S, tau)), V))

    def fit(self, tol=None, max_iter=1000, iter_print=100):
        iter = 0
        err = np.Inf
        Sk = self.S
        Yk = self.Y
        Lk = np.zeros(self.D.shape)

        if tol:
            _tol = tol
        else:
            _tol = 1E-7 * self.frobenius_norm(self.D)

        #this loop implements the principal component pursuit (PCP) algorithm
        #located in the table on page 29 of https://arxiv.org/pdf/0912.3599.pdf
        while (err > _tol) and iter < max_iter:
            Lk = self.svd_threshold(
                self.D - Sk + self.mu_inv * Yk, self.mu_inv)                            #this line implements step 3
            Sk = self.shrink(
                self.D - Lk + (self.mu_inv * Yk), self.mu_inv * self.lmbda)             #this line implements step 4
            Yk = Yk + self.mu * (self.D - Lk - Sk)                                      #this line implements step 5
            err = self.frobenius_norm(self.D - Lk - Sk)
            iter += 1
            if (iter % iter_print) == 0 or iter == 1 or iter > max_iter or err <= _tol:
                print('iteration: {0}, error: {1}'.format(iter, err))

        self.L = Lk
        self.S = Sk
        return Lk, Sk
    
class RobustPCA(BaseDetector):
    """
    Robust PCA-based anomaly detector using low-rank + sparse decomposition.

    This detector applies Robust PCA (RPCA) to decompose the input matrix `X`
    into:

        ``X = L + S``

    where  
      L is a low-rank component capturing the normal structure, and  
      S is a sparse component capturing anomalies or outlying entries.

    After decomposition, a standard PCA model is fitted on the low-rank
    component `L`. Anomaly scores are computed as the ℓ₁ reconstruction
    error between the input and its projection into the learned PCA space:

        ``score(x) = sum(|x - PCA(x)|)``

    Optionally, columns that are entirely zero can be removed before RPCA,
    which prevents degenerate directions from interfering with the
    low-rank decomposition.

    Parameters
    ----------
    max_iter : int, optional (default=1000)
        Maximum number of iterations used by the Robust PCA solver.

    n_components : int or None, optional (default=None)
        Number of principal components to retain.  
        If None, uses the dimensionality of the low-rank component `L`.

    zero_pruning : bool, optional (default=True)
        If True, removes all-zero columns before fitting. This can improve
        RPCA stability on datasets with padding or missing-feature columns.

    Attributes
    ----------
    pca : sklearn.decomposition.PCA or None
        PCA model fitted on the low-rank reconstruction.

    detector_ : sklearn.decomposition.PCA
        Alias for the trained PCA model used for scoring.

    decision_scores_ : numpy.ndarray of shape (n_samples,)
        Anomaly scores for the training data, computed after fitting.

    """

    def __init__(self, max_iter: int = 1000, n_components = None, zero_pruning = True):
        self.pca: Optional[PCA] = None
        self.max_iter = max_iter
        self.n_components = n_components
        self.zero_pruning = zero_pruning

    def fit(self, X, y=None):
        """Fit the Robust PCA detector via low-rank + sparse decomposition.

        Parameters
        ----------
        X : numpy.ndarray, shape (n_samples, n_features)
            Training data matrix. Robust PCA assumes samples are rows.

        y : Ignored
            Present only for compatibility with scikit-learn APIs.

        Returns
        -------
        self : RobustPCA
            Fitted anomaly detector.
        """

        if self.zero_pruning:
            non_zero_columns = np.any(X != 0, axis=0)
            X = X[:, non_zero_columns]
        
        rpca = Robust_PCA(X)
        L, S = rpca.fit(max_iter=self.max_iter)
        self.detector_ = PCA(n_components=L.shape[1])
        self.detector_.fit(L)
        self.decision_scores_ = self.decision_function(L)
        return self

    def decision_function(self, X):
        """Compute anomaly scores based on PCA reconstruction error.

        Parameters
        ----------
        X : numpy.ndarray, shape (n_samples, n_features)
            Input samples to score (low-rank component L).

        Returns
        -------
        scores : numpy.ndarray of shape (n_samples,)
            Anomaly scores, where larger values indicate stronger deviation
            from the PCA-reconstructed structure.
        """
        assert self.detector_, "Please train PCA before running the detection!"

        L = self.detector_.transform(X)
        S = np.absolute(X - L)
        return S.sum(axis=1)
