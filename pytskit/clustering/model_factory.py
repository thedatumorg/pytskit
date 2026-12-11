from ..clustering.kmeans.KmeansCluster import KmeansCluster
from ..clustering.KernelClustering.KernalKmeansCluster import KernalKMeansCluster
from ..clustering.KMedoids.KMedoidsCluster import KMedoidsCluster
from ..clustering.KMedoids.ExponentialSmoothingCluster import ExponentialSmoothingCluster
from ..clustering.KMedoids.ARCoefficientCluster import ARCoefficientCluster
from ..clustering.KMedoids.ARPValueCluster import ARPValueCluster
from ..clustering.KMedoids.ARLPCCCluster import ARLPCCCluster
from ..clustering.kdba.kdbaCluster import KDBACluster
from ..clustering.dbscan.DBSCANCluster import DBSCANCluster
from ..clustering.Densitypeak.DensitypeakCluster import DensitypeakCluster
from ..clustering.DeepLearning.models.VADE.VADECluster import VADECluster
from ..clustering.Sklearn.GMMCluster import GMMCluster
from ..clustering.Sklearn.AgglomerativeCluster import AgglomerativeCluster
from ..clustering.Sklearn.BirchCluster import BirchCluster
from ..clustering.DeepLearning.models.DTC.DTCCluster import DTCCluster
from ..clustering.DeepLearning.models.DTSCNRV.DTSCNRVCluster import DTSCNRVCluster
from ..clustering.DeepLearning.models.DTSCNRV.FCNCluster import FCNCluster
from ..clustering.Sklearn.AffinityPropagationCluster import AffinityPropagationCluster
from ..clustering.PyKSC.KSCCluster import KSCCluster
from ..clustering.DeepLearning.models.DCN_keras.DCNCluster import DCNCluster
from ..clustering.pam.PAMCluster import PartitioningAroundMedoidsCluster
from ..clustering.kshape.KShapeCluster import KShapeCluster
from ..clustering.optics.OpticsCluster import OPTICSCluster
from ..clustering.spectral.SpectralCluster import SpectralCluster
from ..clustering.DeepLearning.models.SOM_VAE.SOMVAECluster import SOMVAECluster
from ..clustering.DeepLearning.models.IDEC.DECCluster import DECCluster
from ..clustering.DeepLearning.models.IDEC.IDECCluster import IDECCluster
from ..clustering.DeepLearning.models.SDCN.SDCNCluster import SDCNCluster
from ..clustering.LDPS.LDPSCluster import LDPSCluster
from ..clustering.UShapelet.UShapeletCluster import UShapeletCluster
from ..clustering.CHRONOS.ChronosCluster import ChronosCluster
from ..clustering.MOMENT.MomentCluster import MomentCluster
from ..clustering.OFA.OFACluster import OFACluster
from ..clustering.DeepLearning.models.DEPICT.DEPICTCluster import DEPICTCluster

models = {
    'dec': DECCluster,
    'idec': IDECCluster,
    'dtc': DTCCluster,
    'dtscnrv': DTSCNRVCluster,
    'fcncluster': FCNCluster,
    'somvae': SOMVAECluster,
    'kmeans': KmeansCluster,
    'kernalkmeans': KernalKMeansCluster,
    'kmedoids':KMedoidsCluster,
    'exponential_smoothing': ExponentialSmoothingCluster,
    'ar_coefficient': ARCoefficientCluster,
    'ar_pvalue': ARPValueCluster,
    'ar_lpcc': ARLPCCCluster,
    'kdba':KDBACluster,
    "pam": PartitioningAroundMedoidsCluster,
    'vade': VADECluster,
    'kshape': KShapeCluster,
    'ksc': KSCCluster,
    'optics': OPTICSCluster,
    'dbscan': DBSCANCluster,
    'gmm': GMMCluster,
    'agglomerative': AgglomerativeCluster,
    'birch': BirchCluster,
    'ldps': LDPSCluster,
    'densitypeak': DensitypeakCluster,
    'affinity_propagation': AffinityPropagationCluster,
    'spectral': SpectralCluster,
    'ushapelet': UShapeletCluster,
    'sdcn': SDCNCluster,
    'chronos': ChronosCluster,
    'moment': MomentCluster,
    'ofa': OFACluster,
    'dcn': DCNCluster,
    'depict': DEPICTCluster,
    'somvae': SOMVAECluster
}

def build_model(name = 'linear', model_kwargs = None):

    cluster = models[name](**model_kwargs)

    return cluster

__all__ = [
    "DECCluster",
    "IDECCluster",
    "DTCCluster",
    "DTSCNRVCluster",
    "FCNCluster",
    "SOMVAECluster",
    "KmeansCluster",
    "KernalKMeansCluster",
    "KMedoidsCluster",
    "ExponentialSmoothingCluster",
    "ARCoefficientCluster",
    "ARPValueCluster",
    "ARLPCCCluster",
    "KDBACluster",
    "PartitioningAroundMedoidsCluster",
    "VADECluster",
    "KShapeCluster",
    "KSCCluster",
    "OPTICSCluster",
    "DBSCANCluster",
    "GMMCluster",
    "AgglomerativeCluster",
    "BirchCluster",
    "LDPSCluster",
    "DensitypeakCluster",
    "AffinityPropagationCluster",
    "SpectralCluster",
    "UShapeletCluster",
    "SDCNCluster",
    "ChronosCluster",
    "MomentCluster",
    "OFACluster",
    "DCNCluster",
    "DEPICTCluster",
    "SOMVAECluster"
]
