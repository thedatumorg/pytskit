import numpy as np

from ..distance.distance_measures.lock_step.lp import (
    lp_all,
    l1_all,
    lorentzian_all,
    avg_l1_linf_all,
    jaccard_all,
    emanon4_all,
    soergel_all,
    topsoe_all,
    clark_all,
    chord_all,
    canberra_all
)
from ..distance.distance_measures.elastic.dtw import dtw_all
from ..distance.distance_measures.sliding.sbd_numba_rocket_test import (
    SBD_Local_all_rocket,
    SBD_Global_all_rocket
)
from ..distance.distance_measures.elastic.lcss import lcss_all
from ..distance.distance_measures.elastic.erp import erp_all
from ..distance.distance_measures.elastic.twe import twe_all
from ..distance.distance_measures.elastic.msm import msm_all
from ..distance.distance_measures.kernel.rbf import rbf_all
from ..distance.distance_measures.kernel.gak import gak_d_all, gak_i_all
from ..distance.distance_measures.kernel.sink import (
    sink_d_all,
    sink_d_denom_all,
    sink_i_all,
    sink_i_denom_all
)
from ..distance.distance_measures.kernel.kdtw import kdtw_d_all, kdtw_i_all
from ..distance.distance_measures.embedding.pca import pca_all, eros_all
from ..distance.distance_measures.model.hmm import hmmdiv_d_all, hmmdiv_i_all
from ..distance.distance_measures.model.kl import kl_d_all, kl_i_all
from ..distance.distance_measures.feature.catch22 import catch22_all
from ..distance.distance_measures.embedding.grail import (
    grail_d_all,
    grail_d_denom_all,
    grail_i_all,
    grail_i_denom_all
)
from ..distance.distance_measures.embedding.ts2vec import (
    ts2vec_d_all,
    ts2vec_i_all
)
from ..distance.distance_measures.embedding.tloss import (
    tloss_d_all,
    tloss_i_all
)

from ..distance.utils import unify_shape


def l2_measure(X: np.ndarray, Y: np.ndarray, **kwargs) -> np.ndarray:
    """
    Derive the distance using Euclidean (L2) distance over all dimensions and time steps.
    
    Parameters
    ----------
    X : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The real input multivariate time series batch.
    Y : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The estimated input multivariate time series batch.
    Returns
    -------
    score : np.ndarray, shape=(n_mts, n_mts)
        Dissimilarity matrix where each entry is the L2 distance between two multivariate series.
    """
    X = unify_shape(X)
    Y = unify_shape(Y)
    return lp_all(X, Y, 2, **kwargs)


def l1_measure(X: np.ndarray, Y: np.ndarray, **kwargs) -> np.ndarray:
    """
    Derive the distance using Manhattan (L1) distance aggregated across dimensions and time.
    
    Parameters
    ----------
    X : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The real input multivariate time series batch.
    Y : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The estimated input multivariate time series batch.
    Returns
    -------
    score : np.ndarray, shape=(n_mts, n_mts)
        Dissimilarity matrix where each entry is the L1 distance between two multivariate series.
    """
    X = unify_shape(X)
    Y = unify_shape(Y)
    return l1_all(X, Y, **kwargs)


def lorentzian_measure(X: np.ndarray, Y: np.ndarray, **kwargs) -> np.ndarray:
    """
    Derive the distance using a Lorentzian (log-based) penalty on absolute differences.
    
    Parameters
    ----------
    X : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The real input multivariate time series batch.
    Y : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The estimated input multivariate time series batch.
    Returns
    -------
    score : np.ndarray, shape=(n_mts, n_mts)
        Dissimilarity matrix where large deviations are down-weighted via the Lorentzian transform.
    """
    X = unify_shape(X)
    Y = unify_shape(Y)
    return lorentzian_all(X, Y, **kwargs)


def avg_l1_inf_measure(X: np.ndarray, Y: np.ndarray, **kwargs) -> np.ndarray:
    """
    Derive the distance combining L1 and L-infinity (max) deviations into a hybrid lock-step metric.
    
    Parameters
    ----------
    X : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The real input multivariate time series batch.
    Y : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The estimated input multivariate time series batch.
    Returns
    -------
    score : np.ndarray, shape=(n_mts, n_mts)
        Dissimilarity matrix that averages per-pair L1 and L-infinity distances.
    """
    X = unify_shape(X)
    Y = unify_shape(Y)
    return avg_l1_linf_all(X, Y, **kwargs)


def jaccard_measure(X: np.ndarray, Y: np.ndarray, **kwargs) -> np.ndarray:
    """
    Derive the distance using Jaccard distance on non-negative feature profiles.
    
    Parameters
    ----------
    X : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The real input multivariate time series batch.
    Y : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The estimated input multivariate time series batch.
    Returns
    -------
    score : np.ndarray, shape=(n_mts, n_mts)
        Pairwise Jaccard-based dissimilarity matrix derived from aggregated feature values.
    """
    X = unify_shape(X)
    Y = unify_shape(Y)
    return jaccard_all(X, Y, **kwargs)


def emanon4_measure(X: np.ndarray, Y: np.ndarray, **kwargs) -> np.ndarray:
    """
    Derive the distance using the Emanon4 divergence-style metric on amplitude distributions.
    
    Parameters
    ----------
    X : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The real input multivariate time series batch.
    Y : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The estimated input multivariate time series batch.
    Returns
    -------
    score : np.ndarray, shape=(n_mts, n_mts)
        Dissimilarity matrix where entries reflect the Emanon4 divergence between series.
    """
    X = unify_shape(X)
    Y = unify_shape(Y)
    return emanon4_all(X, Y, **kwargs)


def soergel_measure(X: np.ndarray, Y: np.ndarray, **kwargs) -> np.ndarray:
    """
    Derive the distance using Soergel distance (normalized L1) across flattened series.
    
    Parameters
    ----------
    X : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The real input multivariate time series batch.
    Y : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The estimated input multivariate time series batch.
    Returns
    -------
    score : np.ndarray, shape=(n_mts, n_mts)
        Normalized L1-based dissimilarity matrix sensitive to relative component magnitudes.
    """
    X = unify_shape(X)
    Y = unify_shape(Y)
    return soergel_all(X, Y, **kwargs)


def topsoe_measure(X: np.ndarray, Y: np.ndarray, **kwargs) -> np.ndarray:
    """
    Derive the distance using the Topsoe divergence on probability-like series representations.
    
    Parameters
    ----------
    X : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The real input multivariate time series batch.
    Y : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The estimated input multivariate time series batch.
    Returns
    -------
    score : np.ndarray, shape=(n_mts, n_mts)
        Dissimilarity matrix where entries encode the Topsoe divergence between normalized sequences.
    """
    X = unify_shape(X)
    Y = unify_shape(Y)
    return topsoe_all(X, Y, **kwargs)


def clark_measure(X: np.ndarray, Y: np.ndarray, **kwargs) -> np.ndarray:
    """
    Derive the distance using Clark distance (L2 of relative differences) between components.
    
    Parameters
    ----------
    X : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The real input multivariate time series batch.
    Y : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The estimated input multivariate time series batch.
    Returns
    -------
    score : np.ndarray, shape=(n_mts, n_mts)
        Relative-error-based dissimilarity matrix emphasizing proportional deviations.
    """
    X = unify_shape(X)
    Y = unify_shape(Y)
    return clark_all(X, Y, **kwargs)


def chord_measure(X: np.ndarray, Y: np.ndarray, **kwargs) -> np.ndarray:
    """
    Derive the distance using Chord distance between L2-normalized multivariate signals.
    
    Parameters
    ----------
    X : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The real input multivariate time series batch.
    Y : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The estimated input multivariate time series batch.
    Returns
    -------
    score : np.ndarray, shape=(n_mts, n_mts)
        Dissimilarity matrix capturing angular differences via normalized Euclidean distance.
    """
    X = unify_shape(X)
    Y = unify_shape(Y)
    return chord_all(X, Y, **kwargs)


def canberra_measure(X: np.ndarray, Y: np.ndarray, **kwargs) -> np.ndarray:
    """
    Derive the distance using Canberra distance to highlight relative small-magnitude changes.
    
    Parameters
    ----------
    X : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The real input multivariate time series batch.
    Y : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The estimated input multivariate time series batch.
    Returns
    -------
    score : np.ndarray, shape=(n_mts, n_mts)
        Dissimilarity matrix that up-weights discrepancies for components with small absolute values.
    """
    X = unify_shape(X)
    Y = unify_shape(Y)
    return canberra_all(X, Y, **kwargs)

def dtw_d_measure(X: np.ndarray, Y: np.ndarray, **kwargs) -> np.ndarray:
    """
    Derive the distance using dependent Dynamic Time Warping with a shared warping path.
    
    Parameters
    ----------
    X : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The real input multivariate time series batch.
    Y : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The estimated input multivariate time series batch.
    Returns
    -------
    score : np.ndarray, shape=(n_mts, n_mts)
        DTW-based dissimilarity matrix where all dimensions are jointly aligned in time.
    """
    X = unify_shape(X)
    Y = unify_shape(Y)
    return dtw_all(X, Y, "dependent", **kwargs)


def dtw_i_measure(X: np.ndarray, Y: np.ndarray, **kwargs) -> np.ndarray:
    """
    Derive the distance using independent Dynamic Time Warping per dimension.
    
    Parameters
    ----------
    X : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The real input multivariate time series batch.
    Y : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The estimated input multivariate time series batch.
    Returns
    -------
    score : np.ndarray, shape=(n_mts, n_mts)
        DTW-based dissimilarity matrix where each dimension has its own optimal warping path.
    """
    X = unify_shape(X)
    Y = unify_shape(Y)
    return dtw_all(X, Y, "independent", **kwargs)


def lcss_d_measure(X: np.ndarray, Y: np.ndarray, **kwargs) -> np.ndarray:
    """
    Derive the distance using dependent LCSS to compare aligned subsequences under one path.
    
    Parameters
    ----------
    X : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The real input multivariate time series batch.
    Y : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The estimated input multivariate time series batch.
    Returns
    -------
    score : np.ndarray, shape=(n_mts, n_mts)
        LCSS-based dissimilarity matrix where matches are counted along a shared multivariate alignment.
    """
    X = unify_shape(X)
    Y = unify_shape(Y)
    return lcss_all(X, Y, "dependent", **kwargs)


def lcss_i_measure(X: np.ndarray, Y: np.ndarray, **kwargs) -> np.ndarray:
    """
    Derive the distance using independent LCSS to match subsequences per dimension.
    
    Parameters
    ----------
    X : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The real input multivariate time series batch.
    Y : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The estimated input multivariate time series batch.
    Returns
    -------
    score : np.ndarray, shape=(n_mts, n_mts)
        LCSS-based dissimilarity matrix where each channel contributes its own subsequence matches.
    """
    X = unify_shape(X)
    Y = unify_shape(Y)
    return lcss_all(X, Y, "independent", **kwargs)


def erp_d_measure(X: np.ndarray, Y: np.ndarray, **kwargs) -> np.ndarray:
    """
    Derive the distance using dependent ERP with a shared warping path and gap penalties.
    
    Parameters
    ----------
    X : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The real input multivariate time series batch.
    Y : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The estimated input multivariate time series batch.
    Returns
    -------
    score : np.ndarray, shape=(n_mts, n_mts)
        ERP-based dissimilarity matrix where gaps are penalized jointly across dimensions.
    """
    X = unify_shape(X)
    Y = unify_shape(Y)
    return erp_all(X, Y, "dependent", **kwargs)


def erp_i_measure(X: np.ndarray, Y: np.ndarray, **kwargs) -> np.ndarray:
    """
    Derive the distance using independent ERP with separate gap handling per dimension.
    
    Parameters
    ----------
    X : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The real input multivariate time series batch.
    Y : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The estimated input multivariate time series batch.
    Returns
    -------
    score : np.ndarray, shape=(n_mts, n_mts)
        ERP-based dissimilarity matrix where each channel is aligned with its own gap structure.
    """
    X = unify_shape(X)
    Y = unify_shape(Y)
    return erp_all(X, Y, "independent", **kwargs)


def twe_d_measure(X: np.ndarray, Y: np.ndarray, **kwargs) -> np.ndarray:
    """
    Derive the distance using dependent Time Warp Edit distance (TWE) with shared operations.
    
    Parameters
    ----------
    X : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The real input multivariate time series batch.
    Y : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The estimated input multivariate time series batch.
    Returns
    -------
    score : np.ndarray, shape=(n_mts, n_mts)
        TWE-based dissimilarity matrix that blends warping and edit penalties across all dimensions.
    """
    X = unify_shape(X)
    Y = unify_shape(Y)
    return twe_all(X, Y, "dependent", **kwargs)


def twe_i_measure(X: np.ndarray, Y: np.ndarray, **kwargs) -> np.ndarray:
    """
    Derive the distance using independent TWE with edit paths per channel.
    
    Parameters
    ----------
    X : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The real input multivariate time series batch.
    Y : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The estimated input multivariate time series batch.
    Returns
    -------
    score : np.ndarray, shape=(n_mts, n_mts)
        TWE-based dissimilarity matrix where time-editing operations are applied independently per dimension.
    """
    X = unify_shape(X)
    Y = unify_shape(Y)
    return twe_all(X, Y, "independent", **kwargs)


def msm_d_measure(X: np.ndarray, Y: np.ndarray, **kwargs) -> np.ndarray:
    """
    Derive the distance using dependent MSM (Move-Split-Merge) operations along one shared path.
    
    Parameters
    ----------
    X : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The real input multivariate time series batch.
    Y : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The estimated input multivariate time series batch.
    Returns
    -------
    score : np.ndarray, shape=(n_mts, n_mts)
        MSM-based dissimilarity matrix aligning all channels with a common move/split/merge sequence.
    """
    X = unify_shape(X)
    Y = unify_shape(Y)
    return msm_all(X, Y, "dependent", **kwargs)


def msm_i_measure(X: np.ndarray, Y: np.ndarray, **kwargs) -> np.ndarray:
    """
    Derive the distance using independent MSM with separate edit operations per dimension.
    
    Parameters
    ----------
    X : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The real input multivariate time series batch.
    Y : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The estimated input multivariate time series batch.
    Returns
    -------
    score : np.ndarray, shape=(n_mts, n_mts)
        MSM-based dissimilarity matrix where each channel can move/split/merge independently.
    """
    X = unify_shape(X)
    Y = unify_shape(Y)
    return msm_all(X, Y, "independent", **kwargs)


def rbf_measure(X: np.ndarray, Y: np.ndarray, **kwargs) -> np.ndarray:
    """
    Derive the distance using an RBF kernel-induced distance on flattened multivariate series.
    
    Parameters
    ----------
    X : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The real input multivariate time series batch.
    Y : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The estimated input multivariate time series batch.
    Returns
    -------
    score : np.ndarray, shape=(n_mts, n_mts)
        Dissimilarity matrix obtained from radial basis kernel similarities between sequences.
    """
    X = unify_shape(X)
    Y = unify_shape(Y)
    return rbf_all(X, Y, **kwargs)


def gak_d_measure(X: np.ndarray, Y: np.ndarray, **kwargs) -> np.ndarray:
    """
    Derive the distance using a dependent Global Alignment Kernel over all dimensions jointly.
    
    Parameters
    ----------
    X : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The real input multivariate time series batch.
    Y : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The estimated input multivariate time series batch.
    Returns
    -------
    score : np.ndarray, shape=(n_mts, n_mts)
        Kernel-induced dissimilarity matrix based on globally aligned multivariate sequences.
    """
    X = unify_shape(X)
    Y = unify_shape(Y)
    return gak_d_all(X, Y, **kwargs)


def gak_i_measure(X: np.ndarray, Y: np.ndarray, **kwargs) -> np.ndarray:
    """
    Derive the distance using an independent Global Alignment Kernel per dimension.
    
    Parameters
    ----------
    X : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The real input multivariate time series batch.
    Y : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The estimated input multivariate time series batch.
    Returns
    -------
    score : np.ndarray, shape=(n_mts, n_mts)
        Kernel-induced dissimilarity matrix where alignment contributions are aggregated across channels.
    """
    X = unify_shape(X)
    Y = unify_shape(Y)
    return gak_i_all(X, Y, **kwargs)


def sink_d_measure(X: np.ndarray, Y: np.ndarray, **kwargs) -> np.ndarray:
    """
    Derive the distance using dependent Sinkhorn divergence between temporal distributions.
    
    Parameters
    ----------
    X : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The real input multivariate time series batch.
    Y : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The estimated input multivariate time series batch.
    Returns
    -------
    score : np.ndarray, shape=(n_mts, n_mts)
        Optimal transport-based dissimilarity matrix with joint coupling across dimensions.
    """
    X = unify_shape(X)
    Y = unify_shape(Y)
    return sink_d_all(X, Y, **kwargs)


def sink_d_denom_measure(X: np.ndarray, Y: np.ndarray, **kwargs) -> np.ndarray:
    """
    Derive the distance using normalized dependent Sinkhorn divergence with denominator correction.
    
    Parameters
    ----------
    X : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The real input multivariate time series batch.
    Y : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The estimated input multivariate time series batch.
    Returns
    -------
    score : np.ndarray, shape=(n_mts, n_mts)
        Normalized Sinkhorn-based dissimilarity matrix for jointly transported sequences.
    """
    X = unify_shape(X)
    Y = unify_shape(Y)
    return sink_d_denom_all(X, Y, **kwargs)


def sink_i_measure(X: np.ndarray, Y: np.ndarray, **kwargs) -> np.ndarray:
    """
    Derive the distance using independent Sinkhorn divergence per dimension or feature axis.
    
    Parameters
    ----------
    X : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The real input multivariate time series batch.
    Y : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The estimated input multivariate time series batch.
    Returns
    -------
    score : np.ndarray, shape=(n_mts, n_mts)
        Optimal transport-based dissimilarity matrix aggregated from per-dimension Sinkhorn problems.
    """
    X = unify_shape(X)
    Y = unify_shape(Y)
    return sink_i_all(X, Y, **kwargs)


def sink_i_denom_measure(X: np.ndarray, Y: np.ndarray, **kwargs) -> np.ndarray:
    """
    Derive the distance using normalized independent Sinkhorn divergence with denominator scaling.
    
    Parameters
    ----------
    X : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The real input multivariate time series batch.
    Y : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The estimated input multivariate time series batch.
    Returns
    -------
    score : np.ndarray, shape=(n_mts, n_mts)
        Normalized optimal transport-based dissimilarity matrix across multivariate series.
    """
    X = unify_shape(X)
    Y = unify_shape(Y)
    return sink_i_denom_all(X, Y, **kwargs)


def kdtw_d_measure(X: np.ndarray, Y: np.ndarray, **kwargs) -> np.ndarray:
    """
    Derive the distance using kernelized DTW (KDTW) with a shared multivariate warping path.
    
    Parameters
    ----------
    X : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The real input multivariate time series batch.
    Y : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The estimated input multivariate time series batch.
    Returns
    -------
    score : np.ndarray, shape=(n_mts, n_mts)
        Dissimilarity matrix obtained from a DTW-inspired kernel over all dimensions jointly.
    """
    X = unify_shape(X)
    Y = unify_shape(Y)
    return kdtw_d_all(X, Y, **kwargs)


def kdtw_i_measure(X: np.ndarray, Y: np.ndarray, **kwargs) -> np.ndarray:
    """
    Derive the distance using kernelized DTW computed independently per dimension.
    
    Parameters
    ----------
    X : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The real input multivariate time series batch.
    Y : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The estimated input multivariate time series batch.
    Returns
    -------
    score : np.ndarray, shape=(n_mts, n_mts)
        Dissimilarity matrix formed by aggregating per-dimension KDTW similarities.
    """
    X = unify_shape(X)
    Y = unify_shape(Y)
    return kdtw_i_all(X, Y, **kwargs)


def kl_d_measure(X: np.ndarray, Y: np.ndarray, **kwargs) -> np.ndarray:
    """
    Derive the distance using KL-based divergence for dependent probabilistic time-series models.
    
    Parameters
    ----------
    X : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The real input multivariate time series batch.
    Y : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The estimated input multivariate time series batch.
    Returns
    -------
    score : np.ndarray, shape=(n_mts, n_mts)
        Dissimilarity matrix where entries approximate KL divergence between multivariate distributions.
    """
    X = unify_shape(X)
    Y = unify_shape(Y)
    return kl_d_all(X, Y, **kwargs)


def kl_i_measure(X: np.ndarray, Y: np.ndarray, **kwargs) -> np.ndarray:
    """
    Derive the distance using KL divergence computed independently across dimensions or features.
    
    Parameters
    ----------
    X : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The real input multivariate time series batch.
    Y : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The estimated input multivariate time series batch.
    Returns
    -------
    score : np.ndarray, shape=(n_mts, n_mts)
        Dissimilarity matrix built from per-dimension KL divergences between modeled distributions.
    """
    X = unify_shape(X)
    Y = unify_shape(Y)
    return kl_i_all(X, Y, **kwargs)


def hmm_rescale_d_measure(X: np.ndarray, Y: np.ndarray, **kwargs) -> np.ndarray:
    """
    Derive the distance using dependent HMM-based divergence with probability rescaling enabled.
    
    Parameters
    ----------
    X : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The real input multivariate time series batch.
    Y : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The estimated input multivariate time series batch.
    Returns
    -------
    score : np.ndarray, shape=(n_mts, n_mts)
        HMM-divergence dissimilarity matrix for jointly modeled multivariate time series.
    """
    X = unify_shape(X)
    Y = unify_shape(Y)
    return hmmdiv_d_all(X, Y, normalize_probs=True, **kwargs)


def hmm_rescale_i_measure(X: np.ndarray, Y: np.ndarray, **kwargs) -> np.ndarray:
    """
    Derive the distance using independent HMM-based divergences with probability rescaling per dimension.
    
    Parameters
    ----------
    X : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The real input multivariate time series batch.
    Y : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The estimated input multivariate time series batch.
    Returns
    -------
    score : np.ndarray, shape=(n_mts, n_mts)
        Dissimilarity matrix representing HMM divergence aggregated from independently modeled channels.
    """
    X = unify_shape(X)
    Y = unify_shape(Y)
    return hmmdiv_i_all(X, Y, normalize_probs=True, **kwargs)


def pca_measure(X: np.ndarray, Y: np.ndarray, **kwargs) -> np.ndarray:
    """
    Derive the distance using PCA-projected representations of multivariate time series.
    
    Parameters
    ----------
    X : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The real input multivariate time series batch.
    Y : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The estimated input multivariate time series batch.
    Returns
    -------
    score : np.ndarray, shape=(n_mts, n_mts)
        Dissimilarity matrix computed in a lower-dimensional PCA feature space.
    """
    X = unify_shape(X)
    Y = unify_shape(Y)
    return pca_all(X, Y, **kwargs)


def eros_measure(X: np.ndarray, Y: np.ndarray, **kwargs) -> np.ndarray:
    """
    Derive the distance using EROS to compare principal subspaces of multivariate series.
    
    Parameters
    ----------
    X : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The real input multivariate time series batch.
    Y : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The estimated input multivariate time series batch.
    Returns
    -------
    score : np.ndarray, shape=(n_mts, n_mts)
        Subspace-based dissimilarity matrix reflecting similarity of dominant eigen-directions.
    """
    X = unify_shape(X)
    Y = unify_shape(Y)
    return eros_all(X, Y, **kwargs)


def sbd_i_measure(X: np.ndarray, Y: np.ndarray, **kwargs) -> np.ndarray:
    """
    Derive the distance using local Shape-Based Distance (SBD) via sliding cross-correlation.
    
    Parameters
    ----------
    X : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The real input multivariate time series batch.
    Y : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The estimated input multivariate time series batch.
    Returns
    -------
    score : np.ndarray, shape=(n_mts, n_mts)
        Dissimilarity matrix where entries reflect maximum normalized cross-correlation over lags.
    """
    X = unify_shape(X)
    Y = unify_shape(Y)
    return SBD_Local_all_rocket(X, Y, **kwargs)


def sbd_d_measure(X: np.ndarray, Y: np.ndarray, **kwargs) -> np.ndarray:
    """
    Derive the distance using global Shape-Based Distance over whole time series alignments.
    
    Parameters
    ----------
    X : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The real input multivariate time series batch.
    Y : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The estimated input multivariate time series batch.
    Returns
    -------
    score : np.ndarray, shape=(n_mts, n_mts)
        Global shape-based dissimilarity matrix derived from cross-correlation of full sequences.
    """
    X = unify_shape(X)
    Y = unify_shape(Y)
    return SBD_Global_all_rocket(X, Y, **kwargs)


def catch22_i_measure(X: np.ndarray, Y: np.ndarray, **kwargs) -> np.ndarray:
    """
    Derive the distance using Catch-22 time-series features as fixed-length embeddings.
    
    Parameters
    ----------
    X : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The real input multivariate time series batch.
    Y : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The estimated input multivariate time series batch.
    Returns
    -------
    score : np.ndarray, shape=(n_mts, n_mts)
        Feature-space dissimilarity matrix after extracting Catch-22 descriptors from each series.
    """
    X = unify_shape(X)
    Y = unify_shape(Y)
    return catch22_all(X, Y, **kwargs)


def grail_d_measure(X: np.ndarray, Y: np.ndarray, **kwargs) -> np.ndarray:
    """
    Derive the distance using dependent GRAIL embeddings for multivariate time series comparison.
    
    Parameters
    ----------
    X : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The real input multivariate time series batch.
    Y : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The estimated input multivariate time series batch.
    Returns
    -------
    score : np.ndarray, shape=(n_mts, n_mts)
        Dissimilarity matrix derived from learned GRAIL representations aggregated across dimensions.
    """
    X = unify_shape(X)
    Y = unify_shape(Y)
    return grail_d_all(X, Y, **kwargs)


def grail_d_denom_measure(X: np.ndarray, Y: np.ndarray, **kwargs) -> np.ndarray:
    """
    Derive the distance using dependent GRAIL embeddings with denominator-based normalization.
    
    Parameters
    ----------
    X : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The real input multivariate time series batch.
    Y : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The estimated input multivariate time series batch.
    Returns
    -------
    score : np.ndarray, shape=(n_mts, n_mts)
        Normalized GRAIL-based dissimilarity matrix that stabilizes across-scale variations.
    """
    X = unify_shape(X)
    Y = unify_shape(Y)
    return grail_d_denom_all(X, Y, **kwargs)


def grail_i_measure(X: np.ndarray, Y: np.ndarray, **kwargs) -> np.ndarray:
    """
    Derive the distance using independent GRAIL embeddings per dimension or feature axis.
    
    Parameters
    ----------
    X : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The real input multivariate time series batch.
    Y : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The estimated input multivariate time series batch.
    Returns
    -------
    score : np.ndarray, shape=(n_mts, n_mts)
        Dissimilarity matrix formed from GRAIL embeddings aggregated over independently encoded channels.
    """
    X = unify_shape(X)
    Y = unify_shape(Y)
    return grail_i_all(X, Y, **kwargs)


def grail_i_denom_measure(X: np.ndarray, Y: np.ndarray, **kwargs) -> np.ndarray:
    """
    Derive the distance using independently computed GRAIL embeddings with denominator normalization.
    
    Parameters
    ----------
    X : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The real input multivariate time series batch.
    Y : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The estimated input multivariate time series batch.
    Returns
    -------
    score : np.ndarray, shape=(n_mts, n_mts)
        Normalized dissimilarity matrix capturing per-channel GRAIL representation differences.
    """
    X = unify_shape(X)
    Y = unify_shape(Y)
    return grail_i_denom_all(X, Y, **kwargs)


def ts2vec_d_measure(X: np.ndarray, Y: np.ndarray, **kwargs) -> np.ndarray:
    """
    Derive the distance using dependent TS2Vec embeddings learned jointly over all dimensions.
    
    Parameters
    ----------
    X : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The real input multivariate time series batch.
    Y : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The estimated input multivariate time series batch.
    Returns
    -------
    score : np.ndarray, shape=(n_mts, n_mts)
        Embedding-space dissimilarity matrix computed from joint TS2Vec representations.
    """
    X = unify_shape(X)
    Y = unify_shape(Y)
    return ts2vec_d_all(X, Y, **kwargs)


def ts2vec_i_measure(X: np.ndarray, Y: np.ndarray, **kwargs) -> np.ndarray:
    """
    Derive the distance using independent TS2Vec embeddings across feature dimensions or channels.
    
    Parameters
    ----------
    X : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The real input multivariate time series batch.
    Y : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The estimated input multivariate time series batch.
    Returns
    -------
    score : np.ndarray, shape=(n_mts, n_mts)
        Embedding-space dissimilarity matrix obtained from per-dimension TS2Vec encodings.
    """
    X = unify_shape(X)
    Y = unify_shape(Y)
    return ts2vec_i_all(X, Y, **kwargs)


def tloss_d_measure(X: np.ndarray, Y: np.ndarray, y_labels: np.ndarray, **kwargs) -> np.ndarray:
    """
    Derive the distance using dependent triplet-loss embeddings conditioned on class labels.
    
    Parameters
    ----------
    X : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The real input multivariate time series batch.
    Y : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The estimated input multivariate time series batch.
    y_labels : np.ndarray, shape=(n_mts,)
        Class labels associated with each multivariate time series for supervised distance learning.
    Returns
    -------
    score : np.ndarray, shape=(n_mts, n_mts)
        Supervised dissimilarity matrix where nearby points in label-aware embedding space have low scores.
    """
    X = unify_shape(X)
    Y = unify_shape(Y)
    return tloss_d_all(X, Y, y_labels, **kwargs)


def tloss_i_measure(X: np.ndarray, Y: np.ndarray, y_labels: np.ndarray, **kwargs) -> np.ndarray:
    """
    Derive the distance using independent triplet-loss embeddings computed per dimension with labels.
    
    Parameters
    ----------
    X : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The real input multivariate time series batch.
    Y : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The estimated input multivariate time series batch.
    y_labels : np.ndarray, shape=(n_mts,)
        Class labels associated with each multivariate time series for supervised distance learning.
    Returns
    -------
    score : np.ndarray, shape=(n_mts, n_mts)
        Supervised dissimilarity matrix aggregating label-aware distances from independently learned embeddings.
    """
    X = unify_shape(X)
    Y = unify_shape(Y)
    return tloss_i_all(X, Y, y_labels, **kwargs)

__all__ = [
    "l2_measure",
    "l1_measure",
    "lorentzian_measure",
    "avg_l1_inf_measure",
    "jaccard_measure",
    "emanon4_measure",
    "soergel_measure",
    "topsoe_measure",
    "clark_measure",
    "chord_measure",
    "canberra_measure",
    "dtw_d_measure",
    "dtw_i_measure",
    "lcss_d_measure",
    "lcss_i_measure",
    "erp_d_measure",
    "erp_i_measure",
    "twe_d_measure",
    "twe_i_measure",
    "msm_d_measure",
    "msm_i_measure",
    "rbf_measure",
    "gak_d_measure",
    "gak_i_measure",
    "sink_d_measure",
    "sink_d_denom_measure",
    "sink_i_measure",
    "sink_i_denom_measure",
    "kdtw_d_measure",
    "kdtw_i_measure",
    "kl_d_measure",
    "kl_i_measure",
    "hmm_rescale_d_measure",
    "hmm_rescale_i_measure",
    "pca_measure",
    "eros_measure",
    "sbd_i_measure",
    "sbd_d_measure",
    "catch22_i_measure",
    "grail_d_measure",
    "grail_d_denom_measure",
    "grail_i_measure",
    "grail_i_denom_measure",
    "ts2vec_d_measure",
    "ts2vec_i_measure",
    "tloss_d_measure",
    "tloss_i_measure",
]
