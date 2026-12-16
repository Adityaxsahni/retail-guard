"""Step 1 check: run `python setup_check.py` after installing requirements.

Prints the version of each library, whether a GPU is visible, and runs a tiny
YOLOv8 + MediaPipe smoke test on a blank frame so you know the install works.
"""
from __future__ import annotations

import importlib
import platform
import sys

PACKAGES = [
    ("cv2", "opencv-python"),
    ("numpy", "numpy"),
    ("torch", "torch"),
    ("torchvision", "torchvision"),
    ("ultralytics", "ultralytics"),
    ("mediapipe", "mediapipe"),
    ("skimage", "scikit-image"),
    ("sklearn", "scikit-learn"),
    ("pandas", "pandas"),
    ("yaml", "pyyaml"),
    ("kagglehub", "kagglehub"),
    ("sqlalchemy", "sqlalchemy"),      # Step 6
    ("psycopg", "psycopg[binary]"),   # Step 6, only needed for PostgreSQL
    ("rapidfuzz", "rapidfuzz"),        # Step 7 (optional: falls back to difflib)
]


def main() -> int:
    print(f"Python {platform.python_version()} on {platform.system()}")
    if sys.version_info >= (3, 13):
        print("  ! MediaPipe may not have wheels for Python 3.13+. Use 3.10 or 3.11 if install fails.")
    missing = []
    for mod, pip_name in PACKAGES:
        try:
            m = importlib.import_module(mod)
            print(f"  ok  {pip_name:<16} {getattr(m, '__version__', '?')}")
        except Exception as e:  # noqa: BLE001
            print(f"  --  {pip_name:<16} MISSING ({e.__class__.__name__})")
            missing.append(pip_name)

    try:
        import torch
        if torch.cuda.is_available():
            print(f"GPU: {torch.cuda.get_device_name(0)} (CUDA {torch.version.cuda})")
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            print("GPU: Apple MPS")
        else:
            print("GPU: none found, training will run on CPU (use Colab or Kaggle for Step 4)")
    except ImportError:
        pass

    if not missing:
        import numpy as np
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        from ultralytics import YOLO
        YOLO("yolov8n.pt")(frame, verbose=False)  # downloads ~6 MB weights once
        print("YOLOv8n smoke test passed")
        try:  # Step 5 path: MediaPipe Tasks Pose Landmarker (downloads a ~6 MB model once)
            from cv.action.config import ActionConfig
            from cv.action.pose import PoseEstimator
            pe = PoseEstimator(ActionConfig())
            pe(frame, [100, 50, 300, 450])
            pe.close()
            print("MediaPipe Pose Landmarker smoke test passed")
        except OSError as e:
            print(f"  ! MediaPipe could not load a system library ({e}).")
            print("    On Ubuntu/Debian servers: sudo apt-get install -y libegl1 libgles2")

    if missing:
        print("\nInstall missing packages: pip install " + " ".join(missing))
        return 1
    print("\nStep 1 environment is ready.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
