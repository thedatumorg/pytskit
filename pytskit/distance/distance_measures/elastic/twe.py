import numpy as np

from pytskit.distance.distance_measures.dist import local_alignment
from pytskit.distance.distance_measures.elastic.lower_bounding import resolve_bounding_matrix
from pytskit.distance.distance_measures.elastic.twe_numba import twe, twe_d_dist_mat,twe_i_dist_mat, pad_ts


def twe_distance(A, B, nu=0.001, lmbda=1.0, p=2):
    A_padded = pad_ts(A)
    B_padded = pad_ts(B)
    bounding_matrix = np.ones((A_padded.shape[1], B_padded.shape[1]), dtype=np.bool_)
    return twe(A_padded, B_padded, bounding_matrix, lmbda, nu, p)


def twe_all(X,Y,mode='dependent',sakoe_chiba_radius=None,itakura_max_slope=None,nu=0.001,lmbda=1.0,p=2, adaptive_scaling=False, **kwargs):
    if mode == 'dependent':
        nu = nu
        lmbda = lmbda * np.sqrt(X.shape[1])
        
        bounding_matrix = resolve_bounding_matrix(X[0],Y[0],window=sakoe_chiba_radius,itakura_max_slope=itakura_max_slope)
        dist_mat = twe_d_dist_mat(X,Y,bounding_matrix,lmbda,nu,p,adaptive_scaling, **kwargs)
    elif mode =='independent':
        bounding_matrix = resolve_bounding_matrix(X[0,[0],:],Y[0,[0],:],window = sakoe_chiba_radius,itakura_max_slope = itakura_max_slope)
        dist_mat = twe_i_dist_mat(X,Y,bounding_matrix,lmbda,nu,p,adaptive_scaling, **kwargs)
    return dist_mat

def twe_d(A, B, nu, lmbda):
    return twe_distance(A, B, nu=nu, lmbda=lmbda, p=2)

def twe_i(A,B, nu, lmbda):
    return local_alignment(A, B, twe_distance, nu=nu, lmbda=lmbda)
