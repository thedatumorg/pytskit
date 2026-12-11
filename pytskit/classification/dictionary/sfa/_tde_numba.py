#adapted from sktime implementation
#https://github.com/sktime/sktime/blob/main/sktime/classification/dictionary_based/_tde_numba.py


"""TDE classifiers - numba methods."""

__author__ = ["MatthewMiddlehurst"]

from numba import njit
from pytskit.classification.dictionary.sfa._dependencies import _check_soft_dependencies

if _check_soft_dependencies("numba", severity="none"):
    from numba import types


@njit(fastmath=True, cache=True)
def _histogram_intersection_dict(first, second):
    sim = 0
    for word, val_a in first.items():
        val_b = second.get(word, types.uint32(0))
        sim += min(val_a, val_b)
    return sim