import torch
import torchvision
import sklearn
import matplotlib
import numpy as np

print("=== CEK ENVIRONMENT PROJECT ===")
print("PyTorch version      :", torch.__version__)
print("Torchvision version  :", torchvision.__version__)
print("CUDA available       :", torch.cuda.is_available())

if torch.cuda.is_available():
    print("CUDA device count    :", torch.cuda.device_count())
    print("CUDA device name     :", torch.cuda.get_device_name(0))
else:
    print("CUDA device name     : CPU mode")

print("Scikit-learn version :", sklearn.__version__)
print("Matplotlib version   :", matplotlib.__version__)
print("NumPy version        :", np.__version__)