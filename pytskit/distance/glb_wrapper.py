import numpy as np
import pytskit.distance.GLB.LB as LB
from pytskit.distance.utils import unify_shape

def lb_keogh_measure(
    X: np.ndarray,
    Y: np.ndarray,
    w: int = 2,
) -> np.ndarray:
    """Derive the distance based on the LB_Keogh lower bound for DTW.
    LB_Keogh builds an upper/lower envelope around the reference series and
    penalizes query values that fall outside this band, summed over dimensions.

    Parameters
    ----------
    X : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The reference multivariate time series batch (acts as DTW template).
    Y : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The query multivariate time series batch.
    w : int, optional
        Sakoe-Chiba window size used to build upper/lower envelopes per dimension.

    Returns
    -------
    score : np.ndarray, shape=(n_mts, n_mts)
        Dissimilarity matrix where each entry is the LB_Keogh lower bound on DTW,
        summed across all dimensions for a pair of multivariate series.
    """
    X = unify_shape(X)
    Y = unify_shape(Y)

    nX, C, _ = X.shape
    nY = Y.shape[0]
    D = np.zeros((nX, nY), dtype=float)

    for i in range(nX):
        for j in range(nY):
            s = 0.0
            for c in range(C):
                s += LB.lb_keogh(Y[j, c], X[i, c], w)
            D[i, j] = s
    return D


def glb_dtw_measure(
    X: np.ndarray,
    Y: np.ndarray,
    w: int = 2,
) -> np.ndarray:
    """Derive the distance based on GLB_DTW, a global lower bound on DTW.
    GLB_DTW combines boundary contributions and envelope-based penalties to give
    a tighter DTW lower bound, then sums across dimensions.

    Parameters
    ----------
    X : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The reference multivariate time series batch (DTW templates).
    Y : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The query multivariate time series batch.
    w : int, optional
        Sakoe-Chiba window size controlling the envelope width for each dimension.

    Returns
    -------
    score : np.ndarray, shape=(n_mts, n_mts)
        Dissimilarity matrix where each entry is the GLB_DTW lower bound on DTW,
        obtained by summing the per-dimension GLB_DTW values.
    """
    X = unify_shape(X)
    Y = unify_shape(Y)

    nX, C, _ = X.shape
    nY = Y.shape[0]
    D = np.zeros((nX, nY), dtype=float)

    for i in range(nX):
        for j in range(nY):
            s = 0.0
            for c in range(C):
                s += LB.glb_dtw(Y[j, c], X[i, c], w)
            D[i, j] = s
    return D


def lb_kim_measure(
    X: np.ndarray,
    Y: np.ndarray,
) -> np.ndarray:
    """Derive the distance based on LB_Kim, a very cheap DTW lower bound.
    LB_Kim only uses the series endpoints and global extrema to prune candidates,
    making it an inexpensive bound that we sum across dimensions.

    Parameters
    ----------
    X : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The reference multivariate time series batch.
    Y : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The query multivariate time series batch.

    Returns
    -------
    score : np.ndarray, shape=(n_mts, n_mts)
        Dissimilarity matrix where each entry is the LB_Kim lower bound on DTW,
        summed over all dimensions for a pair of multivariate series.
    """
    X = unify_shape(X)
    Y = unify_shape(Y)

    nX, C, _ = X.shape
    nY = Y.shape[0]
    D = np.zeros((nX, nY), dtype=float)

    for i in range(nX):
        for j in range(nY):
            s = 0.0
            for c in range(C):
                s += LB.lb_kim(Y[j, c], X[i, c])
            D[i, j] = s
    return D


def lb_new_measure(
    X: np.ndarray,
    Y: np.ndarray,
    w: int = 2,
) -> np.ndarray:
    """Derive the distance based on LB_New, a tighter DTW lower bound.
    LB_New uses local windows around each point to capture minimal alignment
    costs more precisely than LB_Keogh, then we sum across dimensions.

    Parameters
    ----------
    X : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The reference multivariate time series batch.
    Y : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The query multivariate time series batch.
    w : int, optional
        Window radius defining the local region used to form the LB_New bound.

    Returns
    -------
    score : np.ndarray, shape=(n_mts, n_mts)
        Dissimilarity matrix where each entry is the LB_New lower bound on DTW,
        obtained by summing the per-dimension contributions.
    """
    X = unify_shape(X)
    Y = unify_shape(Y)

    nX, C, _ = X.shape
    nY = Y.shape[0]
    D = np.zeros((nX, nY), dtype=float)

    for i in range(nX):
        for j in range(nY):
            s = 0.0
            for c in range(C):
                s += LB.lb_new(Y[j, c], X[i, c], w)
            D[i, j] = s
    return D


def lb_improved_measure(
    X: np.ndarray,
    Y: np.ndarray,
    w: int = 2,
) -> np.ndarray:
    """Derive the distance based on LB_Improved, a refined DTW lower bound.
    LB_Improved extends LB_Keogh by also projecting the query into the envelope
    space, giving tighter bounds that we sum across dimensions.

    Parameters
    ----------
    X : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The reference multivariate time series batch.
    Y : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The query multivariate time series batch, used to define envelopes.
    w : int, optional
        Window radius used to construct envelopes and projection neighborhoods.

    Returns
    -------
    score : np.ndarray, shape=(n_mts, n_mts)
        Dissimilarity matrix where each entry is the LB_Improved lower bound on DTW,
        summed over all dimensions for each pair of multivariate series.
    """
    X = unify_shape(X)
    Y = unify_shape(Y)

    nX, C, _ = X.shape
    nY = Y.shape[0]
    D = np.zeros((nX, nY), dtype=float)

    for i in range(nX):
        for j in range(nY):
            s = 0.0
            for c in range(C):
                YUE, YLE = LB.MakeEnvForSingleTS(Y[j, c], w)
                s += LB.lb_improved(X[i, c], Y[j, c], w, YUE, YLE)
            D[i, j] = s
    return D


def lb_erp_measure(
    X: np.ndarray,
    Y: np.ndarray,
) -> np.ndarray:
    """Derive the distance based on LB_ERP, a simple ERP lower bound.
    LB_ERP compares sums of values as a coarse proxy for ERP cost, then we
    add these channel-wise contributions across dimensions.

    Parameters
    ----------
    X : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The reference multivariate time series batch.
    Y : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The query multivariate time series batch.

    Returns
    -------
    score : np.ndarray, shape=(n_mts, n_mts)
        Dissimilarity matrix where each entry is the LB_ERP lower bound on ERP,
        summed across all dimensions.
    """
    X = unify_shape(X)
    Y = unify_shape(Y)

    nX, C, _ = X.shape
    nY = Y.shape[0]
    D = np.zeros((nX, nY), dtype=float)

    for i in range(nX):
        for j in range(nY):
            s = 0.0
            for c in range(C):
                s += LB.lb_erp(X[i, c], Y[j, c])
            D[i, j] = s
    return D


def lb_kim_erp_measure(
    X: np.ndarray,
    Y: np.ndarray,
    m: float = 0.0,
) -> np.ndarray:
    """Derive the distance based on LB_Kim_ERP, a Kim-style ERP bound.
    LB_Kim_ERP adapts the LB_Kim heuristic to ERP by incorporating the gap
    value m, and we aggregate its effect across dimensions.

    Parameters
    ----------
    X : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The reference multivariate time series batch.
    Y : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The query multivariate time series batch.
    m : float, optional
        Gap value used by ERP and its lower bound.

    Returns
    -------
    score : np.ndarray, shape=(n_mts, n_mts)
        Dissimilarity matrix where each entry is the LB_Kim_ERP lower bound on ERP,
        aggregated across all dimensions.
    """
    X = unify_shape(X)
    Y = unify_shape(Y)

    nX, C, _ = X.shape
    nY = Y.shape[0]
    D = np.zeros((nX, nY), dtype=float)

    for i in range(nX):
        for j in range(nY):
            s = 0.0
            for c in range(C):
                s += LB.lb_kim_erp(Y[j, c], X[i, c], m)
            D[i, j] = s
    return D


def lb_keogh_erp_measure(
    X: np.ndarray,
    Y: np.ndarray,
    m: float = 0.0,
    w: int = 2,
) -> np.ndarray:
    """Derive the distance based on LB_Keogh_ERP, a Keogh-style ERP bound.
    LB_Keogh_ERP builds envelopes around the reference series while also
    accounting for the ERP gap value m, then we sum across dimensions.

    Parameters
    ----------
    X : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The reference multivariate time series batch (used to form envelopes).
    Y : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The query multivariate time series batch.
    m : float, optional
        Gap value used in ERP and its lower bound.
    w : int, optional
        Window radius used to construct envelopes for the reference series.

    Returns
    -------
    score : np.ndarray, shape=(n_mts, n_mts)
        Dissimilarity matrix where each entry is the LB_Keogh_ERP lower bound on ERP,
        summed over all dimensions.
    """
    X = unify_shape(X)
    Y = unify_shape(Y)

    nX, C, _ = X.shape
    nY = Y.shape[0]
    D = np.zeros((nX, nY), dtype=float)

    for i in range(nX):
        for j in range(nY):
            s = 0.0
            for c in range(C):
                XUE, XLE = LB.MakeEnvForSingleTS(X[i, c], w)
                s += LB.lb_keogh_erp(Y[j, c], X[i, c], m, XUE, XLE)
            D[i, j] = s
    return D


def glb_erp_measure(
    X: np.ndarray,
    Y: np.ndarray,
    m: float = 0.0,
    w: int = 2,
) -> np.ndarray:
    """Derive the distance based on GLB_ERP, a global lower bound for ERP.
    GLB_ERP combines boundary choices and envelope-based penalties in the
    presence of a gap value m, then aggregates across all dimensions.

    Parameters
    ----------
    X : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The reference multivariate time series batch.
    Y : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The query multivariate time series batch.
    m : float, optional
        Gap value used in the ERP alignment.
    w : int, optional
        Window radius used to form envelopes for both reference and query series.

    Returns
    -------
    score : np.ndarray, shape=(n_mts, n_mts)
        Dissimilarity matrix where each entry is the GLB_ERP lower bound on ERP,
        obtained by summing the per-dimension bounds.
    """
    X = unify_shape(X)
    Y = unify_shape(Y)

    nX, C, _ = X.shape
    nY = Y.shape[0]
    D = np.zeros((nX, nY), dtype=float)

    for i in range(nX):
        for j in range(nY):
            s = 0.0
            for c in range(C):
                XUE, XLE = LB.MakeEnvForSingleTS(X[i, c], w)
                YUE, YLE = LB.MakeEnvForSingleTS(Y[j, c], w)
                s += LB.glb_erp(Y[j, c], X[i, c], m, XUE, XLE, YUE, YLE)
            D[i, j] = s
    return D


def lb_keogh_lcss_measure(
    X: np.ndarray,
    Y: np.ndarray,
    epsilon: float = 0.2,
    w: int = 2,
) -> np.ndarray:
    """Derive the distance based on LB_Keogh_LCSS, a Keogh-style LCSS bound.
    LB_Keogh_LCSS adapts envelope-based constraints to count possible matches
    under a threshold epsilon, then sums across all dimensions.

    Parameters
    ----------
    X : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The reference multivariate time series batch (used to form envelopes).
    Y : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The query multivariate time series batch.
    epsilon : float, optional
        LCSS matching threshold; values closer than epsilon are treated as matches.
    w : int, optional
        Window radius used to construct envelopes for the reference series per dimension.

    Returns
    -------
    score : np.ndarray, shape=(n_mts, n_mts)
        Dissimilarity matrix where each entry is the LB_Keogh_LCSS lower bound on LCSS,
        summed over all dimensions.
    """
    X = unify_shape(X)
    Y = unify_shape(Y)

    nX, C, _ = X.shape
    nY = Y.shape[0]
    D = np.zeros((nX, nY), dtype=float)

    for i in range(nX):
        for j in range(nY):
            s = 0.0
            for c in range(C):
                XUE, XLE = LB.MakeEnvForSingleTS(X[i, c], w)
                s += LB.lb_keogh_lcss(Y[j, c], X[i, c], epsilon, XUE, XLE)
            D[i, j] = s
    return D


def glb_lcss_measure(
    X: np.ndarray,
    Y: np.ndarray,
    epsilon: float = 0.2,
    w: int = 2,
) -> np.ndarray:
    """Derive the distance based on GLB_LCSS, a global lower bound for LCSS.
    GLB_LCSS uses boundary matches and envelope-based rewards to estimate the
    best possible LCSS score, converted to a distance and summed over dimensions.

    Parameters
    ----------
    X : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The reference multivariate time series batch.
    Y : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The query multivariate time series batch.
    epsilon : float, optional
        LCSS matching threshold for point-wise similarity.
    w : int, optional
        Window radius used to construct envelopes for both reference and query series.

    Returns
    -------
    score : np.ndarray, shape=(n_mts, n_mts)
        Dissimilarity matrix where each entry is the GLB_LCSS lower bound on LCSS-based distance,
        summed over all dimensions.
    """
    X = unify_shape(X)
    Y = unify_shape(Y)

    nX, C, _ = X.shape
    nY = Y.shape[0]
    D = np.zeros((nX, nY), dtype=float)

    for i in range(nX):
        for j in range(nY):
            s = 0.0
            for c in range(C):
                XUE, XLE = LB.MakeEnvForSingleTS(X[i, c], w)
                YUE, YLE = LB.MakeEnvForSingleTS(Y[j, c], w)
                s += LB.glb_lcss(Y[j, c], X[i, c], epsilon, XUE, XLE, YUE, YLE)
            D[i, j] = s
    return D


def glb_edr_measure(
    X: np.ndarray,
    Y: np.ndarray,
    epsilon: float = 0.2,
    w: int = 2,
) -> np.ndarray:
    """Derive the distance based on GLB_EDR, a global lower bound for EDR.
    GLB_EDR uses envelopes to bound substitution costs under a tolerance epsilon,
    and we sum these lower bounds across all dimensions.

    Parameters
    ----------
    X : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The reference multivariate time series batch.
    Y : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The query multivariate time series batch.
    epsilon : float, optional
        EDR matching tolerance for treating two points as equal.
    w : int, optional
        Window radius used to build envelopes for both reference and query series per dimension.

    Returns
    -------
    score : np.ndarray, shape=(n_mts, n_mts)
        Dissimilarity matrix where each entry is the GLB_EDR lower bound on EDR,
        summed over all dimensions.
    """
    X = unify_shape(X)
    Y = unify_shape(Y)

    nX, C, _ = X.shape
    nY = Y.shape[0]
    D = np.zeros((nX, nY), dtype=float)

    for i in range(nX):
        for j in range(nY):
            s = 0.0
            for c in range(C):
                XUE, XLE = LB.MakeEnvForSingleTS(X[i, c], w)
                YUE, YLE = LB.MakeEnvForSingleTS(Y[j, c], w)
                s += LB.glb_edr(X[i, c], Y[j, c], epsilon, XUE, XLE, YUE, YLE)
            D[i, j] = s
    return D


def glb_swale_measure(
    X: np.ndarray,
    Y: np.ndarray,
    p: float = 5.0,
    r: float = 1.0,
    epsilon: float = 0.2,
    w: int = 2,
) -> np.ndarray:
    """Derive the distance based on GLB_SWALE, a global lower bound for SWALE.
    GLB_SWALE uses envelopes to bound match/mismatch rewards and penalties in SWALE,
    then aggregates these bounds across all dimensions.

    Parameters
    ----------
    X : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The reference multivariate time series batch.
    Y : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The query multivariate time series batch.
    p : float, optional
        Penalty for insert/delete operations in SWALE.
    r : float, optional
        Reward for matches in SWALE.
    epsilon : float, optional
        Matching tolerance for SWALE comparisons.
    w : int, optional
        Window radius used to form envelopes for both reference and query series.

    Returns
    -------
    score : np.ndarray, shape=(n_mts, n_mts)
        Dissimilarity matrix where each entry is the GLB_SWALE lower bound on SWALE-based distance,
        summed across all dimensions.
    """
    X = unify_shape(X)
    Y = unify_shape(Y)

    nX, C, _ = X.shape
    nY = Y.shape[0]
    D = np.zeros((nX, nY), dtype=float)

    for i in range(nX):
        for j in range(nY):
            s = 0.0
            for c in range(C):
                XUE, XLE = LB.MakeEnvForSingleTS(X[i, c], w)
                YUE, YLE = LB.MakeEnvForSingleTS(Y[j, c], w)
                s += LB.glb_swale(X[i, c], Y[j, c], p, r, epsilon, XUE, XLE, YUE, YLE)
            D[i, j] = s
    return D


def lb_msm_measure(
    X: np.ndarray,
    Y: np.ndarray,
    c: float = 0.5,
    w: int = 2,
) -> np.ndarray:
    """Derive the distance based on LB_MSM, a lower bound for MSM distance.
    LB_MSM uses envelopes around the query and the MSM cost parameter c to bound
    the move/split/merge operations, then sums across dimensions.

    Parameters
    ----------
    X : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The reference multivariate time series batch.
    Y : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The query multivariate time series batch.
    c : float, optional
        Cost parameter controlling move/split/merge penalties in MSM.
    w : int, optional
        Window radius for building envelopes used in the lower bound.

    Returns
    -------
    score : np.ndarray, shape=(n_mts, n_mts)
        Dissimilarity matrix where each entry is the LB_MSM lower bound on MSM distance,
        summed across all dimensions.
    """
    X = unify_shape(X)
    Y = unify_shape(Y)

    nX, C, _ = X.shape
    nY = Y.shape[0]
    D = np.zeros((nX, nY), dtype=float)

    for i in range(nX):
        for j in range(nY):
            s = 0.0
            for c_dim in range(C):
                YUE, YLE = LB.MakeEnvForSingleTS(Y[j, c_dim], w)
                s += LB.lb_msm(X[i, c_dim], Y[j, c_dim], c, YUE, YLE)
            D[i, j] = s
    return D


def glb_msm_measure(
    X: np.ndarray,
    Y: np.ndarray,
    c: float = 0.5,
    w: int = 2,
) -> np.ndarray:
    """Derive the distance based on GLB_MSM, a global lower bound for MSM.
    GLB_MSM combines endpoint behavior and envelope-based MSM costs to bound
    the Move-Split-Merge distance, summed across dimensions.

    Parameters
    ----------
    X : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The reference multivariate time series batch.
    Y : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The query multivariate time series batch.
    c : float, optional
        MSM cost parameter controlling edit operations.
    w : int, optional
        Window radius used to construct envelopes for both reference and query series.

    Returns
    -------
    score : np.ndarray, shape=(n_mts, n_mts)
        Dissimilarity matrix where each entry is the GLB_MSM lower bound on MSM distance,
        summed over all dimensions.
    """
    X = unify_shape(X)
    Y = unify_shape(Y)

    nX, C, _ = X.shape
    nY = Y.shape[0]
    D = np.zeros((nX, nY), dtype=float)

    for i in range(nX):
        for j in range(nY):
            s = 0.0
            for c_dim in range(C):
                XUE, XLE = LB.MakeEnvForSingleTS(X[i, c_dim], w)
                YUE, YLE = LB.MakeEnvForSingleTS(Y[j, c_dim], w)
                s += LB.glb_msm(X[i, c_dim], Y[j, c_dim], c, XUE, XLE, YUE, YLE)
            D[i, j] = s
    return D


def lb_twed_measure(
    X: np.ndarray,
    Y: np.ndarray,
    lamb: float = 1.0,
    nu: float = 1e-4,
    w: int = 2,
) -> np.ndarray:
    """Derive the distance based on LB_TWED, a lower bound for TWED.
    LB_TWED leverages envelopes of the query to bound Time Warp Edit Distance
    under penalties (lambda, nu), and we sum across all dimensions.

    Parameters
    ----------
    X : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The reference multivariate time series batch.
    Y : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The query multivariate time series batch.
    lamb : float, optional
        TWED penalty parameter for editing operations.
    nu : float, optional
        Time-stiffness parameter controlling temporal penalties in TWED.
    w : int, optional
        Window radius for building envelopes used by the lower bound.

    Returns
    -------
    score : np.ndarray, shape=(n_mts, n_mts)
        Dissimilarity matrix where each entry is the LB_TWED lower bound on TWED,
        summed across all dimensions.
    """
    X = unify_shape(X)
    Y = unify_shape(Y)

    nX, C, _ = X.shape
    nY = Y.shape[0]
    D = np.zeros((nX, nY), dtype=float)

    for i in range(nX):
        for j in range(nY):
            s = 0.0
            for c_dim in range(C):
                YUE, YLE = LB.MakeEnvForSingleTS(Y[j, c_dim], w)
                s += LB.lb_twed(Y[j, c_dim], X[i, c_dim], lamb, nu, YUE, YLE)
            D[i, j] = s
    return D


def glb_twed_measure(
    X: np.ndarray,
    Y: np.ndarray,
    lamb: float = 1.0,
    w: int = 2,
) -> np.ndarray:
    """Derive the distance based on GLB_TWED, a global lower bound for TWED.
    GLB_TWED mixes boundary behavior and envelope-based TWED costs to bound the
    Time Warp Edit Distance, then aggregates across all dimensions.

    Parameters
    ----------
    X : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The reference multivariate time series batch.
    Y : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The query multivariate time series batch.
    lamb : float, optional
        TWED editing penalty parameter.
    w : int, optional
        Window radius for constructing envelopes for both reference and query series.

    Returns
    -------
    score : np.ndarray, shape=(n_mts, n_mts)
        Dissimilarity matrix where each entry is the GLB_TWED lower bound on TWED,
        summed over all dimensions.
    """
    X = unify_shape(X)
    Y = unify_shape(Y)

    nX, C, _ = X.shape
    nY = Y.shape[0]
    D = np.zeros((nX, nY), dtype=float)

    for i in range(nX):
        for j in range(nY):
            s = 0.0
            for c_dim in range(C):
                XUE, XLE = LB.MakeEnvForSingleTS(X[i, c_dim], w)
                YUE, YLE = LB.MakeEnvForSingleTS(Y[j, c_dim], w)
                s += LB.glb_twed(X[i, c_dim], Y[j, c_dim], lamb, XUE, XLE, YUE, YLE)
            D[i, j] = s
    return D




import numpy as np

from pytskit.distance.GLB import LB


def unify_shape(X: np.ndarray) -> np.ndarray:
    """Normalize input to shape (n_mts, n_dimensions, n_samples).

    Accepts:
    - (L,)               → (1, 1, L)
    - (B, L)             → (B, 1, L)
    - (B, C, L)          → (B, C, L)
    """
    X = np.asarray(X)

    if X.ndim == 1:
        return X[None, None, :]
    elif X.ndim == 2:
        return X[:, None, :]
    elif X.ndim == 3:
        return X
    else:
        raise ValueError(
            f"Expected X with ndim in {{1, 2, 3}}, got {X.ndim} and shape {X.shape}"
        )


def cas_keogh_new_measure(
    X: np.ndarray,
    Y: np.ndarray,
    w: int = 2,
) -> np.ndarray:
    """Derive the distance based on Cas_Keogh_New, combining LB_Keogh and LB_New.

    This measure mimics the cascade of LB_Keogh and LB_New from the GLB paper such that for each pair (x, y), it takes the maximum of LB_Keogh and LB_New as the final lower bound, then sums over all dimensions.

    Parameters
    ----------
    X : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The reference multivariate time series batch.
    Y : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The query multivariate time series batch.
    w : int, optional
        Window radius used in the LB_Keogh and LB_New computations.

    Returns
    -------
    score : np.ndarray, shape=(n_mts, n_mts)
        Dissimilarity matrix where each entry is the Cas_Keogh_New lower bound
        (max of LB_Keogh and LB_New) summed over all dimensions.
    """
    X = unify_shape(X)
    Y = unify_shape(Y)

    nX, C, _ = X.shape
    nY = Y.shape[0]
    D = np.zeros((nX, nY), dtype=float)

    for i in range(nX):
        for j in range(nY):
            s = 0.0
            for c in range(C):
                lb_k = LB.lb_keogh(Y[j, c], X[i, c], w)
                lb_n = LB.lb_new(Y[j, c], X[i, c], w)
                s += max(lb_k, lb_n)
            D[i, j] = s
    return D


def cas_keogh_improved_measure(
    X: np.ndarray,
    Y: np.ndarray,
    w: int = 2,
) -> np.ndarray:
    """Derive the distance based on Cas_Keogh_Improved, mixing LB_Keogh and LB_Improved.

    This measure replicates the cascade of LB_Keogh and LB_Improved from the GLB paper such that for each pair (x, y), it takes the maximum of LB_Keogh and LB_Improved as the final lower bound, then sums over all dimensions.

    Parameters
    ----------
    X : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The reference multivariate time series batch.
    Y : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The query multivariate time series batch.
    w : int, optional
        Window radius controlling local envelopes.

    Returns
    -------
    score : np.ndarray, shape=(n_mts, n_mts)
        Dissimilarity matrix where each entry is the Cas_Keogh_Improved lower bound
        (max of LB_Keogh and LB_Improved) summed over all dimensions.
    """
    X = unify_shape(X)
    Y = unify_shape(Y)

    nX, C, _ = X.shape
    nY = Y.shape[0]
    D = np.zeros((nX, nY), dtype=float)

    for i in range(nX):
        for j in range(nY):
            s = 0.0
            for c in range(C):
                lb_k = LB.lb_keogh(Y[j, c], X[i, c], w)
                YUE, YLE = LB.MakeEnvForSingleTS(Y[j, c], w)
                lb_imp = LB.lb_improved(X[i, c], Y[j, c], w, YUE, YLE)
                s += max(lb_k, lb_imp)
            D[i, j] = s
    return D


def cas_keogh_glb_measure(
    X: np.ndarray,
    Y: np.ndarray,
    w: int = 2,
) -> np.ndarray:
    """Derive the distance based on Cas_Keogh_GLB, combining LB_Keogh and GLB_DTW.

    This measure follows the cascade of LB_Keogh and GLB_DTW from the GLB paper such that for each pair (x, y), it takes the maximum of LB_Keogh and GLB_DTW as the final lower bound, then sums over all dimensions.

    Parameters
    ----------
    X : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The reference multivariate time series batch.
    Y : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The query multivariate time series batch.
    w : int, optional
        Window radius for constructing envelopes in GLB_DTW.

    Returns
    -------
    score : np.ndarray, shape=(n_mts, n_mts)
        Dissimilarity matrix where each entry is the GLB_DTW lower bound,
        summed over all dimensions (i.e., Cas_Keogh_GLB in value).
    """
    X = unify_shape(X)
    Y = unify_shape(Y)

    nX, C, _ = X.shape
    nY = Y.shape[0]
    D = np.zeros((nX, nY), dtype=float)

    for i in range(nX):
        for j in range(nY):
            s = 0.0
            for c in range(C):
                s += LB.glb_dtw(Y[j, c], X[i, c], w)
            D[i, j] = s
    return D


def breakdown_queryonly_measure(
    X: np.ndarray,
    Y: np.ndarray,
    w: int = 2,
) -> np.ndarray:
    """Derive the distance based on GLB_DTW_QueryOnly (Breakdown_QueryOnly).

    This measure isolates the part of GLB_DTW that uses only the query series
    against the reference envelope. It precomputes an envelope on the reference
    series and penalizes the query whenever it falls outside that envelope,
    then sums across dimensions.

    Parameters
    ----------
    X : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The reference multivariate time series batch.
    Y : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The query multivariate time series batch.
    w : int, optional
        Window radius for constructing envelopes of the reference series.

    Returns
    -------
    score : np.ndarray, shape=(n_mts, n_mts)
        Dissimilarity matrix where each entry is the GLB_DTW_QueryOnly lower bound,
        summed over all dimensions.
    """
    X = unify_shape(X)
    Y = unify_shape(Y)

    nX, C, _ = X.shape
    nY = Y.shape[0]
    D = np.zeros((nX, nY), dtype=float)

    for i in range(nX):
        for j in range(nY):
            s = 0.0
            for c in range(C):
                XUE, XLE = LB.MakeEnvForSingleTS(X[i, c], w)
                s += LB.glb_dtw_QueryOnly(Y[j, c], X[i, c], XUE, XLE)
            D[i, j] = s
    return D

def breakdown_queryboundary_measure(
    X: np.ndarray,
    Y: np.ndarray,
    w: int = 2,
) -> np.ndarray:
    """Derive the distance based on GLB_DTW_QueryBoundary (Breakdown_QueryBoundary).

    This measure extends the QueryOnly component by additionally encoding the
    effect of matching the first and last points (boundary behavior). It still
    uses only the reference-side envelope, but adds a fixed boundary cost,
    then sums over all dimensions.

    Parameters
    ----------
    X : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The reference multivariate time series batch.
    Y : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The query multivariate time series batch.
    w : int, optional
        Window radius for constructing envelopes of the reference series.

    Returns
    -------
    score : np.ndarray, shape=(n_mts, n_mts)
        Dissimilarity matrix where each entry is the GLB_DTW_QueryBoundary
        lower bound, summed over all dimensions.
    """
    X = unify_shape(X)
    Y = unify_shape(Y)

    nX, C, _ = X.shape
    nY = Y.shape[0]
    D = np.zeros((nX, nY), dtype=float)

    for i in range(nX):
        for j in range(nY):
            s = 0.0
            for c in range(C):
                XUE, XLE = LB.MakeEnvForSingleTS(X[i, c], w)
                s += LB.glb_dtw_QueryBoundary(Y[j, c], X[i, c], XUE, XLE)
            D[i, j] = s
    return D


def breakdown_querydata_measure(
    X: np.ndarray,
    Y: np.ndarray,
    w: int = 2,
) -> np.ndarray:
    """Derive the distance based on GLB_DTW_QueryData (Breakdown_QueryData).

    This measure corresponds to the full envelope-based part of GLB_DTW that
    uses:
      - query series versus reference envelope, and
      - reference series versus query envelope,
    but without explicitly adding the boundary cost in the combination used
    for the final GLB_DTW formula. It thus isolates the envelope-data
    interaction from the complete GLB construction.

    Parameters
    ----------
    X : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The reference multivariate time series batch.
    Y : np.ndarray, shape=(n_mts, n_dimensions, n_samples)
        The query multivariate time series batch.
    w : int, optional
        Window radius for constructing envelopes for both reference and query.

    Returns
    -------
    score : np.ndarray, shape=(n_mts, n_mts)
        Dissimilarity matrix where each entry is the GLB_DTW_QueryData lower
        bound, summed over all dimensions.
    """
    X = unify_shape(X)
    Y = unify_shape(Y)

    nX, C, _ = X.shape
    nY = Y.shape[0]
    D = np.zeros((nX, nY), dtype=float)

    for i in range(nX):
        for j in range(nY):
            s = 0.0
            for c in range(C):
                XUE, XLE = LB.MakeEnvForSingleTS(X[i, c], w)
                YUE, YLE = LB.MakeEnvForSingleTS(Y[j, c], w)
                s += LB.glb_dtw_QueryData(Y[j, c], X[i, c], XUE, XLE, YUE, YLE)
            D[i, j] = s
    return D


__all__ = [
    "lb_keogh_measure",
    "glb_dtw_measure",
    "lb_kim_measure",
    "lb_new_measure",
    "lb_improved_measure",
    "lb_erp_measure",
    "lb_kim_erp_measure",
    "lb_keogh_erp_measure",
    "glb_erp_measure",
    "lb_keogh_lcss_measure",
    "glb_lcss_measure",
    "glb_edr_measure",
    "glb_swale_measure",
    "lb_msm_measure",
    "glb_msm_measure",
    "lb_twed_measure",
    "glb_twed_measure",
    "cas_keogh_new_measure",
    "cas_keogh_improved_measure",
    "cas_keogh_glb_measure",
    "breakdown_queryonly_measure",
    "breakdown_queryboundary_measure",
    "breakdown_querydata_measure",
]
