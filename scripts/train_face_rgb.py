"""Run face deepfake RGB training."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.training.rgb_baseline import main
import sys

sys.argv = [
    "rgb_baseline.py",
    "--task", "face_manipulation",
    "--dataset", "deepfake_2026",
    "--manifest-dir", "external_datasets/_staging/kaggle/deepfake_2026/v1/manifests-smoke-balanced",
    "--output-dir", "experiments/kaggle-2026/deepfake-2026/rgb",
    "--epochs", "1",
    "--batch-size", "4",
    "--learning-rate", "1e-4",
    "--amp",
    "--grad-clip-norm", "1.0",
    "--source-resolution", "512x768",
    "--model-input-size", "224",
]

if __name__ == "__main__":
    import sys
    sys.exit(main())
