import numpy as np
from pytskit._not_included import placeholder

def rbf(x, y, gamma):
    K = np.linalg.norm(x, y) ** 2
    K *= -gamma
    np.exp(K, K)  # exponentiate K in-place
    return K

gak = placeholder("GAK")
kdtw = placeholder("KDTW")
