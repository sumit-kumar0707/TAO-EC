"""Stage 0 check: confirm every library the pipeline needs imports on this machine (CPU-only)."""
import importlib
import os
import platform
import sys

print(f"Python      : {sys.version.split()[0]}  ({sys.executable})")
print(f"Platform    : {platform.platform()}")
print(f"CPU threads : {os.cpu_count()}")

checks = [
    ("torch", "torch"), ("torchvision", "torchvision"), ("transformers", "transformers"),
    ("sam2", "sam2"), ("faiss", "faiss"), ("cv2", "opencv-python"), ("sklearn", "scikit-learn"),
    ("scipy", "scipy"), ("numpy", "numpy"), ("av", "av"), ("PIL", "pillow"), ("tqdm", "tqdm"),
    ("huggingface_hub", "huggingface_hub"), ("matplotlib", "matplotlib"), ("pandas", "pandas"),
]
ok = True
for mod, pkg in checks:
    try:
        m = importlib.import_module(mod)
        ver = getattr(m, "__version__", "?")
        print(f"  OK   {pkg:<16} {ver}")
    except Exception as e:  # noqa: BLE001
        ok = False
        print(f"  FAIL {pkg:<16} {type(e).__name__}: {e}")

import torch  # noqa: E402
print(f"torch CUDA available : {torch.cuda.is_available()}  (expected False on this laptop)")
print(f"torch intra-op threads: {torch.get_num_threads()}")
x = torch.randn(256, 256)
print(f"matmul sanity        : {(x @ x).shape}")
print("ENV OK" if ok else "ENV HAS FAILURES")
sys.exit(0 if ok else 1)
