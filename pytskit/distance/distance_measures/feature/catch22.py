import numpy as np
from pytskit.transform.feature_extraction.catch22_transform import Catch22

from pytskit.distance.distance_measures.lock_step.lp import euclidean_all

def catch22_all(X,Y, adaptive_scaling=False,n_jobs=1):
    c22 = Catch22()

    X_transform = np.nan_to_num(c22.fit_transform(X).to_numpy())[:, np.newaxis, :]
    Y_transform = np.nan_to_num(c22.fit_transform(Y).to_numpy())[:, np.newaxis, :]

    return euclidean_all(X_transform, Y_transform, adaptive_scaling=adaptive_scaling)

    
    