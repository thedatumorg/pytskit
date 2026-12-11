from ..classification.dictionary.WEASELClassifier import WEASEL
from ..classification.dictionary.WEASEL_2_Classifier import WEASEL_V2
from ..classification.dictionary.WEASEL_MUSEClassifier import MUSE
from ..classification.dictionary.saxvsm import SAXVSM
from ..classification.dictionary.bossvs import BOSSVS
from ..classification.deep_learning.classifiers.LSTM_FCNClassifier import LSTM_FCNClassifier
from ..classification.deep_learning.classifiers.MLPClassifier import MLPClassifier
from ..classification.deep_learning.classifiers.CNNClassifier import CNNClassifier
from ..classification.deep_learning.classifiers.InceptionTimeClassifier import InceptionTimeClassifier
from ..classification.deep_learning.classifiers.InceptionTimeClassifier import InceptionTimeEnsembleClassifier
from ..classification.deep_learning.classifiers.ResNetClassifier import ResNetClassifier
from ..classification.deep_learning.classifiers.gMLPClassifier import gMLPClassifier
from ..classification.deep_learning.classifiers.MLPClassifier import MLPClassifier
from ..classification.deep_learning.classifiers.TCNClassifier import TCNClassifier
from ..classification.deep_learning.classifiers.MACNNClassifier import MACNNClassifier
from ..classification.deep_learning.classifiers.HInceptionTimeClassifier import HInceptionTimeClassifier
from ..classification.dictionary.TDEClassifier import TemporalDictionaryEnsemble
from ..classification.dictionary import BOSSEnsemble
from ..classification.linear.linear_classifier import Ridge
from ..classification.kernel.svc import SupportVectorClassifier
from ..classification.distance import OneNNTSClassifier
from ..classification.intervals.RandomIntervalSpectralEnsemble import RandomIntervalSpectralEnsemble
from ..classification.dictionary.ContractableBOSSClassifier import ContractableBOSSClassifier
from ..classification.shapelet.LearningShapelets import LearningShapelets
from ..classification.shapelet.CrossEntropyLearningShapelets import CrossEntropyLearningShapelets
from ..classification.shapelet.ShapeletTransformClassifier import ShapeletTransformClassifier
from ..classification.shapelet.RDST import RandomDilatedShapeletClassifier
from ..classification.shapelet._mrsqm import MrSQM
from ..classification.shapelet._mrseql import MrSEQL
from ..classification.intervals.ContinuousIntervalTree import ContinuousIntervalTree
from ..classification.intervals.CanonicalIntervalForest import CanonicalIntervalForest
from ..classification.intervals.QUANTClassifier import Quant
from ..classification.intervals.DrCIFClassifier import DrCIFClassifier
from ..classification.tree import TSForestClassifier
from ..classification.tsbf import TSBFClassifier
from ..classification.feature_extraction.matrixprofile import MatrixProfileClassifier
from ..classification.feature_extraction.catch22 import Catch22Classifier
from ..classification.dictionary.BossSPClassifier import BossSPClassifier
from ..classification.feature_extraction.freshPRINCE_classifier import FreshPRINCE
from ..classification.randomized_kernels.arsenal.arsenal import ArsenalClassifier
from ..classification.randomized_kernels import MinirocketClassifier, MultiRocketClassifier, RocketClassifier, HydraClassifier
from ..classification.deep_learning.classifiers.OmniScaleCNNClassifier import OmniScaleCNNClassifier
from ..classification.deep_learning.classifiers.TWIESNClassifier import TWIESNClassifier
from ..classification.deep_learning.classifiers.GRUFCNClassifier import GRUFCNClassifier
from ..classification.deep_learning.classifiers.XCMClassifier import XCMClassifier
from ..classification.deep_learning.classifiers.tlenetClassifier import tlenetClassifier
from ..classification.deep_learning.classifiers.FlowFormerClassifier import FlowFormerClassifier
from ..classification.distance.distance_classifier import KNeighborsTSClassifier
from ..classification.deep_learning.classifiers.DKNClassifier import DKNClassifier
from ..classification.deep_learning.classifiers.LITEClassifier import LITEClassifier
from ..classification.deep_learning.classifiers.FPTClassifier import FPTClassifier
from ..classification.intervals.r_stsf import R_STSFClassifier
from ..classification.deep_learning.classifiers.TapNetClassifier import TapNetClassifier
from ..classification.distance.Proximity_Forest import ProximityForest

models = {
    'linear': Ridge,
    '1nn': OneNNTSClassifier,
    'knn':KNeighborsTSClassifier,
    'svc': SupportVectorClassifier,
    'rocket': RocketClassifier,
    'minirocket': MinirocketClassifier,
    'multirocket': MultiRocketClassifier,
    'hydra': HydraClassifier,
    'mlp': MLPClassifier,
    'resnet': ResNetClassifier,
    'cnn': CNNClassifier,
    'inceptiontime':InceptionTimeClassifier,
    'inceptionensemble':InceptionTimeEnsembleClassifier,
    'boss':BOSSEnsemble,
    'cBoss': ContractableBOSSClassifier,
    'bosssp': BossSPClassifier,
    'learningshapelets':LearningShapelets,
    'stc': ShapeletTransformClassifier,
    'learningshapelets_CE': CrossEntropyLearningShapelets,
    'gmlp':gMLPClassifier,
    'tsforest':TSForestClassifier,
    'tsbf':TSBFClassifier,
    'tcn':TCNClassifier,
    'weasel': WEASEL,
    'weaselmuse': MUSE,  
    'weaselv2': WEASEL_V2,
    'catch22':Catch22Classifier,
    'quant': Quant,
    'r_stsf': R_STSFClassifier,
    'xcm': XCMClassifier,
    'rise':RandomIntervalSpectralEnsemble,
    'matrixprofile': MatrixProfileClassifier,
    'tde': TemporalDictionaryEnsemble,
    'arsenal': ArsenalClassifier,
    'saxvsm': SAXVSM,
    'bossvs': BOSSVS,
    'macnn': MACNNClassifier,
    'mrsqm': MrSQM,
    'mrseql': MrSEQL,
    'grufcn': GRUFCNClassifier,
    'mrsqm': MrSQM,
    'twiesn': TWIESNClassifier,
    'oscnn' : OmniScaleCNNClassifier,
    'lite': LITEClassifier,
    'tlenet':tlenetClassifier,
    'freshprince':FreshPRINCE,
    'proximity_forest': ProximityForest,
    'rdst': RandomDilatedShapeletClassifier,
    'fpt': FPTClassifier,
    'flowformer': FlowFormerClassifier,
    'dkn': DKNClassifier,
    'lstm_fcn': LSTM_FCNClassifier,
    'h_inception': HInceptionTimeClassifier,
    'drcif': DrCIFClassifier,
    'tapnet': TapNetClassifier,
    'cif': CanonicalIntervalForest,
    'cit': ContinuousIntervalTree
}

def build_model(name = 'linear', model_kwargs = None):

    print("="* 80)
    print("==> Final model_kwargs:")
    for k, v in model_kwargs.items():
        print(f"{k}: {v}")
    print("="* 80)

    classifier = models[name](**model_kwargs)

    return classifier

__all__ = [
    "Ridge", "SupportVectorClassifier", 
    "OneNNTSClassifier", "KNeighborsTSClassifier",
    "WEASEL", "WEASEL_V2", "MUSE", "SAXVSM", "BOSSVS",
    "TemporalDictionaryEnsemble", "BOSSEnsemble",
    "LearningShapelets", "CrossEntropyLearningShapelets",
    "ShapeletTransformClassifier", "MrSQM", "MrSEQL",
    "RandomDilatedShapeletClassifier",
    "MLPClassifier", "LSTM_FCNClassifier", "CNNClassifier",
    "InceptionTimeClassifier", "InceptionTimeEnsembleClassifier",
    "ResNetClassifier", "gMLPClassifier", "TCNClassifier",
    "MACNNClassifier", "HInceptionTimeClassifier",
    "DKNClassifier", "TapNetClassifier", "OmniScaleCNNClassifier",
    "TWIESNClassifier", "GRUFCNClassifier", "XCMClassifier",
    "tlenetClassifier", "FPTClassifier", "LITEClassifier",
    "FlowFormerClassifier",
    "RocketClassifier", "MinirocketClassifier",
    "MultiRocketClassifier", "HydraClassifier",
    "RandomIntervalSpectralEnsemble",
    "CanonicalIntervalForest",
    "ContinuousIntervalTree",
    "Quant", "DrCIFClassifier", "R_STSFClassifier",
    "MatrixProfileClassifier", "Catch22Classifier", 
    "FreshPRINCE", "TSForestClassifier", "TSBFClassifier", 
    "ProximityForest", "ArsenalClassifier",
    "ContractableBOSSClassifier", "BossSPClassifier"
]