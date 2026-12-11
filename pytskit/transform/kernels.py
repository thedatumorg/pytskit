import numpy as np
from scipy.spatial.distance import cdist


def gak_dist(x, y, gamma=1.0): 
    # Flatten x and y if they are 3D arrays
    if x.ndim == 3:
        x = x.reshape(x.shape[0], -1)  # Flatten each 2D array to 1D
    if y.ndim == 3:
        y = y.reshape(y.shape[0], -1)  # Flatten each 2D array to 1D
    
    # Compute squared Euclidean distance
    sq_dist = cdist(x, y, metric='sqeuclidean')
    
    # Compute Gaussian kernel matrix
#    K = np.exp(-sq_dist / (2 * gamma ** 2))
    
#    return K[0, 0]  # Return scalar value for pair of samples

    # Compute the kernel matrix
    exp_term = np.exp(-sq_dist / (2 * gamma ** 2))
    
    # Ensure the argument to log is strictly positive
    log_term = np.log(np.clip(2 - exp_term, a_min=1e-10, a_max=None))
    
    K = np.exp(-(sq_dist / (2 * gamma ** 2) + log_term))
    
    # Compute cumulative sum matrix
    csum = np.zeros((len(x)+1, len(y)+1))
    csum[0][0] = 1
    for i in range(len(x)):
        for j in range(len(y)):
            csum[i+1][j+1] = (csum[i, j + 1] + csum[i + 1, j] + csum[i, j]) * K[i][j]

    return csum[len(x)][len(y)]




def _next_pow_2(self, x):
    return 1<<(x-1).bit_length()
def NCCc_pairwise(self, x, y):
    l = self._next_pow_2(2 * len(x) - 1)
    cc = np.fft.ifft(np.fft.fft(x, n=l) * np.conjugate(np.fft.fft(y, n=l)))
    return cc / (np.linalg.norm(x) * np.linalg.norm(y))
def sum_exp_NCCc(self, x, y, gamma):
    sim = sum(np.exp(gamma*self.NCCc_pairwise(x,y)))
    return sim

def calculate_sink_distance(self, x, y, sum_exp_NCCc_xx, sum_exp_NCCc_yy, gamma):
    sim = self.sum_exp_NCCc(x, y, gamma) / (np.sqrt(sum_exp_NCCc_xx * sum_exp_NCCc_yy))
    return sim
