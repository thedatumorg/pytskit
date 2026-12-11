import multiprocessing
import platform
import torch
# Set global multiprocessing start method for dataloader compatability
if platform.system() == "Windows":
    multiprocessing.set_start_method('spawn', force=True)
else:
    multiprocessing.set_start_method('fork', force=True)

torch.set_num_threads(1)

__all__ = []
from .helpers.tools import compute_classification_metrics

from .data.data_loader import load_from_tsfile_to_dataframe
from .data.data_modules import TSDataModule
from .data.data_preprocessing import load_from_tsfile
from .data.dataset_factory import create_numpy_dataset
from .data.dataset import UCRDataset, create_torch_dataset, UEADataset
from .slidingWindows import *
from .cluster_metrics import ClusterMetrics


__all__.extend(slidingWindows.__all__)
__all__ += ["load_from_tsfile_to_dataframe", 
            "TSDataModule", "load_from_tsfile", "create_numpy_dataset",
            "UCRDataset", "create_torch_dataset", "UEADataset",
            "compute_classification_metrics", "ClusterMetrics"
]
