"""Default compute device: CUDA when available (e.g. Google Colab), else CPU."""
import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
