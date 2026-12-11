import numpy as np
from sklearn.svm import SVC

#adapted from: BaseTSF SVC

from pytskit.classification.classifier import TimeSeriesClassifier
from pytskit.transform.kernels import gak_dist

class SupportVectorClassifier(TimeSeriesClassifier):
    """
    Support Vector Classifier for Time Series Data.

    This classifier utilizes Support Vector Machine (SVM) with a precomputed kernel matrix
    for classifying time series data. The kernel can be specified to handle time series data
    appropriately.

    Parameters
    ----------
    kernel : callable, default=None
        The kernel function to be used. If None, the Global Alignment Kernel (GAK) is used.
    kernel_params : dict, default=None
        Additional parameters for the kernel function.
    kernel_mtype : str, default=None
        The type of kernel measure to be used.
    C : float, default=1
        Regularization parameter. The strength of the regularization is inversely proportional to C.
    shrinking : bool, default=True
        Whether to use the shrinking heuristic.
    probability : bool, default=False
        Whether to enable probability estimates.
    tol : float, default=1e-3
        Tolerance for stopping criterion.
    cache_size : float, default=200
        Size of the kernel cache (in MB).
    class_weight : dict or 'balanced', default=None
        Set the parameter C of class i to class_weight[i]*C for SVC.
    verbose : bool, default=False
        Enable verbose output.
    max_iter : int, default=-1
        Hard limit on iterations within solver, or -1 for no limit.
    decision_function_shape : {'ovo', 'ovr'}, default='ovr'
        Whether to return a one-vs-rest ('ovr') decision function of shape (n_samples, n_classes) as all other classifiers, or the original one-vs-one ('ovo') decision function of shape (n_samples, n_classes * (n_classes - 1) / 2).
    break_ties : bool, default=False
        If true, decision_function_shape='ovr', and number of classes > 2, predict will break ties according to the confidence values of decision_function; otherwise the first class among the tied classes is returned.
    random_state : int or RandomState instance, default=None
        Controls the pseudo random number generation for shuffling the data for probability estimates. Ignored when probability=False.

    Attributes
    ----------
    svc_estimator_ : sklearn.svm.SVC
        The underlying scikit-learn SVC estimator with precomputed kernel.
    """

    def __init__(
        self,
        kernel=None,
        kernel_params=None,
        kernel_mtype=None,
        C=1,
        shrinking=True,
        probability=False,
        tol=1e-3,
        cache_size=200,
        class_weight="balanced",
        verbose=False,
        max_iter=-1,
        decision_function_shape="ovr",
        break_ties=False,
        random_state=None,
    ):
        self.kernel = kernel
        self.kernel_params = kernel_params
        self.kernel_mtype = kernel_mtype
        self.C = C
        self.max_iter=max_iter
        self.break_ties = break_ties
        self.cache_size = cache_size
        self.tol = tol
        self.class_weight = class_weight

        self.svc_estimator_ = SVC(
            kernel="precomputed", 
            max_iter=self.max_iter,
            C=self.C,
            break_ties=self.break_ties,
            tol=self.tol,
            cache_size=self.cache_size,
            class_weight=self.class_weight
        )

    def apply_kernel(self,X,X1=None):
        """
        Apply the specified kernel function to compute the kernel matrix.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The input samples.
        X1 : array-like of shape (n_samples, n_features), default=None
            The second set of samples. If not provided, distances will be computed within X.

        Returns
        -------
        kernel : array-like of shape (n_samples, n_samples)
            The computed kernel matrix.
        """
        kernel_func = self.kernel

        if self.kernel is None:
            kernel_func = gak_dist
        
        if X1 is None:
            X1 = X

        n_samples_1 = X.shape[0]
        n_samples_2 = X1.shape[0]
        kernel_mat = np.zeros((n_samples_1, n_samples_2))

        for i in range(n_samples_1):
            for j in range(n_samples_2):
                kernel_mat[i, j] = kernel_func(X[i], X1[j])
    
        return kernel_mat
        
            
    def fit(self,X,y):
        """
        Train the Support Vector Classifier using the provided training data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The training input samples.
        y : array-like of shape (n_samples,)
            The target values (class labels).

        Returns
        -------
        self : object
            Fitted estimator.
        """
        #save training data first
        self._X = X

        kernel_mat_train = self.apply_kernel(X, X)

        self.svc_estimator_.fit(kernel_mat_train,y)

        return self
    
    def predict(self, X):
        """
        Predict class labels for samples in X.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The input samples.

        Returns
        -------
        array-like of shape (n_samples,)
            The predicted class labels.
        """
        kernel_mat_test = self.apply_kernel(X, self._X)

        pred = self.svc_estimator_.predict(kernel_mat_test)

        return pred


