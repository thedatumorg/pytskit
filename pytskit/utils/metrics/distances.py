import numpy as np

from pytskit.utils.metrics.elastic_distances import *
from pytskit.utils.metrics.sliding_distances import *
'''
Assume data in the form

Dataset:
(N,C,T)
N: number of examples
C: number of channels
T: number of timepoints
'''

def safe_log(X):
    l = np.log(X)
    X_complex = X + 0j
    l_complex = np.absolute(np.log(X_complex))

    out = np.where(X > 0, l,l_complex)

    return out
def safe_sqrt(X):
    s = np.sqrt(X)
    X_complex = X + 0j
    s_complex = np.absolute(np.sqrt(X_complex))

    out = np.where(X > 0, s,s_complex)

    return out


def euclidean(x,y):
    dist = np.linalg.norm(x-y)
    return dist
def pairwise_scaling(x,y):
    dist = np.linalg.norm(x-y) / np.linalg.norm(x)
    return dist
def absolute_euclidean(x,y):
    dist = np.linalg.norm(np.abs(x-y))
    return dist
def additive_symm_chi(x,y):
    dist = np.sum(((x-y)**2 * (x+y) / (x * y)))
    return dist
def avg_l1_linf(x,y):
    dist = np.sum(np.abs(x-y) + np.max(np.abs(x-y)) / 2)
    return dist
def bhattycharyya(x,y):
    dist = - safe_log(np.sum(safe_sqrt(x*y)))
    return dist
def canberra(x,y):
    dist = np.sum(np.abs(x-y) / (x+y))
    return dist
def chebyshev(x,y):
    dist = np.max(np.abs(x-y))
    return dist
def clark(x,y):
    dist = safe_sqrt(np.sum(np.abs(x-y)**2 / (x+y)))
    return dist
def cosine(x,y):
    dist = 1 - np.sum(x*y) / (np.sqrt(np.sum(x**2))*np.sqrt(np.sum(y**2)))
    return dist
def czekanowski(x,y):
    dist = np.sum(np.abs(x-y)) / np.sum(x+y)
    return dist
def dice(x,y):
    dist = np.sum((x-y)**2) / np.sum(x**2 + y**2)
    return dist
def divergence(x,y):
    dist = 2 * np.sum(((x-y)**2 / (x+y)**2))
    return dist
def eamon2(x,y):
    dist = np.sum(((x-y)**2 / np.minimum(x,y)**2))
    return dist
def eamon3(x,y):
    dist = np.sum(((x-y)**2 / np.minimum(x,y)))
    return dist
def eamon4(x,y):
    dist = np.sum(((x-y)**2 / np.maximum(x,y)))
    return dist
def fidelity(x,y):
    dist = np.sum(x*y)
    return dist
def gower(x,y):
    dist = 1 / len(x) * np.sum(np.abs(x-y))
    return dist
def harmonicmean(x,y):
    dist = 2*np.sum((x*y) / (x+y))
    return dist
def hellinger(x,y):
    dist = 2 * safe_sqrt(1- np.sum(safe_sqrt(x*y)))
    return dist
def innerproduct(x,y):
    dist = np.sum(x*y)
    return dist
def intersection(x,y):
    dist = 0.5 * np.sum(np.abs(x-y))
    return dist
def jaccard(x,y):
    dist = np.sum((x-y)**2) / np.sum(x**2 + y**2 -(x*y))
    return dist 
def jansen_shannon(x,y):
    logxy = safe_log(x+y)
    dist = 0.5 * np.sum(x * (safe_log(2*x) - logxy) + y * (safe_log(2*y) - logxy))
    return dist
def jeffrey(x,y):
    dist = np.sum((x-y) * safe_log(x/y))
    return dist
def jensen_difference(x,y):
    xyh = (x+y) / 2
    dist = np.sum((x * safe_log(x) + y * safe_log(y)) / (2 - xyh * safe_log(xyh)))
    return dist
def k_divergence(x,y):
    dist = np.sum(x*safe_log((2*x) / (x+y)))
    return dist
def kulczynski(x,y):
    dist = np.sum(np.abs(x-y)) / np.sum(np.minimum(x,y))
    return dist
def kumar_johnson(x,y):
    dist = np.sum((x**2 - y**2)**2 / (2 * (x*y)**(3/2)))
    return dist
def kumarhasserbrook(x,y):
    dist = np.sum(x*y) / (np.sum(x*2) + np.sum(y*2) - np.sum(x*y))
    return dist
def lorentzian(x,y):
    dist = np.sum(safe_log(1+np.abs(x-y)))
    return dist
def manhattan(x,y):
    dist = np.sum(np.abs(x-y))
    return dist
def matusia(x,y):
    dist = safe_sqrt(2 - 2*np.sum(safe_sqrt(x*y)))
    return dist
def max_symmetric_chi(x,y):
    xyds = (x-y)**2
    dist = np.max([np.sum(xyds / x),np.sum(xyds / y)])
    return dist
def min_symmetric_chi(x,y):
    xyds = (x-y)**2
    dist = np.min([np.sum(xyds / x),np.sum(xyds / y)])
    return dist
def minkowski(x,y,p):
    dist = np.sum(np.abs(x-y)**p)**(1/p)
    return dist
def motyka(x,y):
    dist = np.sum(np.maximum(x,y)) / np.sum(x+y)
    return dist
def neyman(x,y):
    dist = np.sum((((x-y) ** 2) / x))
    return dist
def pearson(x,y):
    dist = np.sum((x-y)**2 / y)
    return dist
def prob_symmetric_chi(x,y):
    dist = 2 * np.sum(((x-y) **2) / (x+y))
    return dist
def soergel(x,y):
    dist =  np.sum(np.abs(x-y)) / np.sum(np.maximum(x,y))
    return dist
def sorenson(x,y):
    dist = np.sum(np.abs(x-y)) / np.sum(x+y)
    return dist
def square_chord(x,y):
    dist = np.sum((safe_sqrt(x) - safe_sqrt(y))**2)
    return dist
def squared_chi(x,y):
    dist = np.sum((x-y)**2 / (x+y))
    return dist
def squared_euclidean(x,y):
    dist = np.sum((x-y)**2)
    return dist
def taneja(x,y):
    xyh = (x+y) / 2
    dist = np.sum(xyh * safe_log(xyh / safe_sqrt(x*y)))
    return dist
def tanimoto(x,y):
    minxy = np.minimum(x,y)
    sumxy = np.sum(x) + np.sum(y)
    
    dist = np.sum((sumxy - 2 * minxy) / (sumxy - minxy))
    return dist
def topsoe(x,y):
    logxy = safe_log(x+y)
    dist = np.sum(x * (safe_log(2*x) - logxy) + y * (safe_log(2*y) - logxy))
    return dist
def vicis_wave_hedges(x,y):
    dist = np.sum(np.abs(x-y) / np.minimum(x,y))
    return dist
def wavehedges(x,y):
    dist = len(x) - np.sum(np.minimum(x,y) / np.maximum(x,y))
    return dist
 

distance_metrics = {
    'euclidean':euclidean,
    'pairwise':pairwise_scaling,
    'absolute_euclidean':absolute_euclidean,
    'additive_symm_chi':additive_symm_chi,
    'avg_l1_linf':avg_l1_linf,
    'bhattycharyya':bhattycharyya,
    'canberra':canberra,
    'chebyshev':chebyshev,
    'clark':clark,
    'cosine':cosine,
    'czekanowski':czekanowski,
    'dice':dice,
    'divergence':divergence,
    'eamon2':eamon2,
    'eamon3':eamon3,
    'eamon4':eamon4,
    'fidelity':fidelity,
    'gower':gower,
    'harmonicmean':harmonicmean,
    'hellinger':hellinger,
    'innerproduct':innerproduct,
    'intersection':intersection,
    'jaccard':jaccard,
    'jansen_shannon':jansen_shannon,
    'jeffrey':jeffrey,
    'jensen_difference':jensen_difference,
    'k_divergence':k_divergence,
    'kulcynski':kulczynski,
    'kumar_johnson':kumar_johnson,
    'kumarhasserbrook':kumarhasserbrook,
    'lorentzian':lorentzian,
    'manhattan':manhattan,
    'matusia':matusia,
    'max_symmetric_chi':max_symmetric_chi,
    'min_symmetric_chi':min_symmetric_chi,
    'motyka':motyka,
    'neyman':neyman,
    'pearson':pearson,
    'prob_symmetric_chi':prob_symmetric_chi,
    'soergel':soergel,
    'sorenson':sorenson,
    'square_chord':square_chord,
    'squared_chi':squared_chi,
    'squared_euclidean':squared_euclidean,
    'taneja':taneja,
    'tanimoto':tanimoto,
    'topsoe':topsoe,
    'vicis_wave_hedges':vicis_wave_hedges,
    'wavehedges':wavehedges,
    'dtw':dtw,
    'shape_dtw':shape_dtw,
    'shape_dtw_ndim':shape_dtw_ndim,
    'dtw_ndim':dtw_ndim,
    'ncc':ncc
}

def pairwise_distance(X,Y=None,symmetric = True, distance='euclidean',metric_params=None):
    if Y is None:
        Y=X
    distance = distance_metrics[distance]
    X_samples = X.shape[0]
    Y_samples = Y.shape[0]

    pairwise_matrix = np.zeros((X_samples,Y_samples))

    for i in range(X_samples):
        curr_x = X[i]
        for j in range(Y_samples):
            if symmetric and j < i:
                pairwise_matrix[i,j] = pairwise_matrix[j,i]
            else:
                if metric_params is None:
                    pairwise_matrix[i,j] = distance(curr_x,Y[j])
                else:
                    pairwise_matrix[i,j] = distance(curr_x,Y[j],**metric_params)
    return pairwise_matrix