import random

import numpy as np
import torch


def get_device() -> torch.device:
    # PyTorch exposes ROCm devices through the CUDA API as well.
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    try:
        import torch_directml
    except ImportError:
        return torch.device("cpu")
    if torch_directml.is_available():
        return torch_directml.device()
    return torch.device("cpu")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
