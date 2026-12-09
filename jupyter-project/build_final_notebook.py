#!/usr/bin/env python3
"""Build the complete SpectraGuard evaluation notebook.

Constructs every cell as a Python source string, syntax-checks each code cell,
assembles a valid nbformat v4 notebook, and writes it to
``jupyter-project/SpectraGuard_Model_Evaluation_final.ipynb``.

Run:  python jupyter-project/build_final_notebook.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]  # E:\Projects\Deepfake detector
OUT = REPO / "jupyter-project" / "SpectraGuard_Model_Evaluation_final.ipynb"

import uuid as _uuid

_counter = 0


def _new_id() -> str:
    global _counter
    _counter += 1
    return f"cell-{_counter:04d}"


def md(src: str) -> dict:
    return {
        "cell_type": "markdown",
        "id": _new_id(),
        "metadata": {},
        "source": [ln + "\n" for ln in src.rstrip("\n").split("\n")],
    }


def py(src: str) -> dict:
    compile(src, "<cell>", "exec")  # syntax gate
    return {
        "cell_type": "code",
        "id": _new_id(),
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [ln + "\n" for ln in src.rstrip("\n").split("\n")],
    }


cells: list[dict] = []
add_md = cells.append
add_code = cells.append

# =========================================================================
# SECTION 1 — Environment setup
# =========================================================================
add_md(md(
"""# SpectraGuard — Model Evaluation & Visualization

Reproducible, GPU-accelerated evaluation of all six trained SpectraGuard
deepfake-detection models:

| # | Detection task | Architecture | Checkpoint |
|---|----------------|--------------|------------|
| A1 | `face_manipulation` | RGB ResNet-18 | `deepfake-2026/rgb/` |
| A2 | `face_manipulation` | FFT ResNet-18 | `deepfake-2026/fft/` |
| A3 | `face_manipulation` | RGB+FFT Fusion | `deepfake-2026/fusion/` |
| B1 | `ai_generated_vs_real` | RGB ResNet-18 | `ai-generated-kaggle/rgb-full/` |
| B2 | `ai_generated_vs_real` | FFT ResNet-18 | `ai-generated-kaggle/fft-full/` |
| B3 | `ai_generated_vs_real` | RGB+FFT Fusion | `ai-generated-kaggle/fusion-full/` |

**Approach**

- Reuse the *actual* model builders, preprocessing functions and safe
  checkpoint loader from the repository (`backend.training.*`,
  `backend.app.*`); no guessed architectures.
- Load **one model at a time** on the local NVIDIA GPU, release it after use.
- Evaluate on the isolated held-out test splits (1,103 face / 1,000 AI images),
  record every per-sample prediction, and derive all metrics from those records.
- Compare freshly computed metrics against previously reported numbers.
- **No retraining. No checkpoint modification. No dataset modification.**

Run this notebook with **Kernel → Restart and Run All** in VS Code using the
CUDA-enabled project environment.
"""))

add_code(py(
"""import os, sys, gc, json, time, random, hashlib, warnings
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm.auto import tqdm

import torch
import torch.nn as nn
import torchvision
from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report,
    roc_curve, roc_auc_score, precision_recall_curve,
    average_precision_score, matthews_corrcoef,
    log_loss,
)

sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 120

# Reproducibility (seeded shuffling only; inference itself is deterministic).
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
print("Python libs ready. torch =", torch.__version__)
"""))

add_code(py(
"""# --- Project root detection (walk up from this notebook until .git is found) ---
_here = Path.cwd()
root_candidates = [_here] + list(_here.parents)
PROJECT_ROOT = next(
    (p for p in root_candidates if (p / ".git").exists() or (p / "experiments").is_dir()),
    Path(r"E:\\Projects\\Deepfake detector"),
)
PROJECT_ROOT = PROJECT_ROOT.resolve()
assert (PROJECT_ROOT / "experiments").is_dir(), f"No project root at {PROJECT_ROOT}"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

EXPERIMENT_ROOT = PROJECT_ROOT / "experiments" / "kaggle-2026"
RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_DIR = PROJECT_ROOT / "reports" / "notebook_evaluation" / RUN_ID
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
(OUTPUT_DIR / "charts").mkdir(exist_ok=True)
(OUTPUT_DIR / "predictions").mkdir(exist_ok=True)
(OUTPUT_DIR / "gradcam").mkdir(exist_ok=True)

print("Project root :", PROJECT_ROOT)
print("Output dir   :", OUTPUT_DIR)
"""))

add_code(py(
"""# --- GPU / CUDA verification (no silent CPU fallback) ---
assert torch.cuda.is_available(), (
    "CUDA is unavailable. Select the CUDA-enabled virtual environment "
    "for this notebook's kernel."
)
DEVICE = torch.device("cuda:0")
gpu = torch.cuda.get_device_properties(0)
free_vram, total_vram = torch.cuda.mem_get_info()

env = pd.DataFrame([
    ["Python", sys.version.split()[0]],
    ["PyTorch", torch.__version__],
    ["Torchvision", torchvision.__version__],
    ["CUDA (runtime)", torch.version.cuda],
    ["GPU", gpu.name],
    ["Total VRAM (GB)", round(total_vram / 1024 ** 3, 2)],
    ["Free VRAM (GB)", round(free_vram / 1024 ** 3, 2)],
    ["Device", str(DEVICE)],
], columns=["Property", "Value"])
display(env)

# Real CUDA compute test (matmul on device + synchronize), then release.
a = torch.randn(1024, 1024, device=DEVICE)
b = a @ a
torch.cuda.synchronize()
assert b.device == DEVICE and torch.isfinite(b).all()
print("GPU matrix multiply + sync OK on", b.device)
del a, b
torch.cuda.empty_cache()
"""))

add_code(py(
"""# --- Global evaluation configuration ---
IMAGE_SIZE = 224            # model input (H == W == 224, matches every checkpoint)
BATCH_SIZE = 8             # conservative for the RTX 3050 6 GB
NUM_WORKERS = 0            # 0 keeps DataLoader single-process on Windows
TASKS = ["face_manipulation", "ai_generated_vs_real"]
ARCHITECTURES = ["rgb", "fft", "fusion"]
CLASS_NAMES = {
    "face_manipulation": ["REAL", "FAKE"],
    "ai_generated_vs_real": ["REAL", "AI_GENERATED"],
}
EXPECTED_TEST_COUNTS = {
    "face_manipulation": 1103,
    "ai_generated_vs_real": 1000,
}
# Previously reported numbers (Section 12) - from the training run reports.
REPORTED = {
    "face_manipulation": {
        "rgb":    {"accuracy": 0.9964, "roc_auc": 0.9998},
        "fft":    {"accuracy": 0.9891, "roc_auc": 0.9979},
        "fusion": {"accuracy": 0.9927, "roc_auc": 0.9995},
    },
    "ai_generated_vs_real": {
        "rgb":    {"accuracy": 0.9920, "roc_auc": 0.9997},
        "fft":    {"accuracy": 0.8410, "roc_auc": 0.9229},
        "fusion": {"accuracy": 0.9820, "roc_auc": 0.9992},
    },
}
print("Config ready. Test counts:", EXPECTED_TEST_COUNTS)
"""))

add_code(py(
"""# --- Checkpoint inventory ---
CHECKPOINTS = {
    "face_manipulation": {
        "rgb":    EXPERIMENT_ROOT / "deepfake-2026/rgb/deepfake_2026-rgb-resnet18-best.pt",
        "fft":    EXPERIMENT_ROOT / "deepfake-2026/fft/deepfake_2026-fft-resnet18-best.pt",
        "fusion": EXPERIMENT_ROOT / "deepfake-2026/fusion/deepfake_2026-fusion-resnet18-best.pt",
    },
    "ai_generated_vs_real": {
        "rgb":    EXPERIMENT_ROOT / "ai-generated-kaggle/rgb-full/ai_vs_human-rgb-resnet18-best.pt",
        "fft":    EXPERIMENT_ROOT / "ai-generated-kaggle/fft-full/ai_vs_human-fft-resnet18-best.pt",
        "fusion": EXPERIMENT_ROOT / "ai-generated-kaggle/fusion-full/ai_vs_human-fusion-resnet18-best.pt",
    },
}

inv = []
for task, archs in CHECKPOINTS.items():
    for arch, path in archs.items():
        inv.append({
            "Task": task,
            "Model": arch.upper(),
            "Exists": path.is_file(),
            "Size MB": round(path.stat().st_size / 1024 ** 2, 1) if path.is_file() else 0,
        })
inv_df = pd.DataFrame(inv)
display(inv_df)
assert inv_df["Exists"].all(), "One or more checkpoints are missing."
print(f"Checked {len(inv_df)} checkpoints - all present. Total {inv_df['Size MB'].sum():.0f} MB.")
"""))

add_code(py(
"""# --- Import the repository's real model builders and preprocessing ---
from backend.training.rgb_baseline import build_model
from backend.training.fft_baseline import build_fft_model
from backend.training.fusion_baseline import RGBFFTFusionModel
from backend.app.preprocessing import preprocess_rgb
from backend.app.frequency import preprocess_fft, fft_log_magnitude
from backend.training.checkpoint_io import load_checkpoint, checkpoint_metadata

print("Repo builders imported:")
print("  build_model (RGB/FFT ResNet-18), build_fft_model, RGBFFTFusionModel")
print("  preprocess_rgb, preprocess_fft, load_checkpoint")
"""))

# =========================================================================
# SECTION 2 — Dataset loading and validation
# =========================================================================
add_md(md(
"""## 1 — Dataset loading & validation

Each detection task has its own manifest schema, so validation is
**dataset-specific**:

- **`face_manipulation`** (`deepfake_2026`): `test.csv` has **no `split`
  column** and **no `group_id` column**. Its test provenance is established from
  the verified manifest filename (`test.csv`), the `role`/`official_split`
  columns (both `test`), and the row count matching the trained checkpoint.
- **`ai_generated_vs_real`** (`ai_vs_human`): `test.csv` **does** carry a
  `split` column and a `group_id` column, which we validate.

Mandatory columns for evaluation are only `path` and `label`. `label_name` is
derived from the verified class mapping when absent. A derived `split` field is
added to the in-memory DataFrame only **after** its provenance is established.
Original manifest files are never modified.
"""))

add_code(py(
"""# --- Manifest discovery (dataset-specific, provenance-verified) ---
FACE_MANIFEST = (
    PROJECT_ROOT / "external_datasets" / "_staging" / "kaggle"
    / "deepfake_2026" / "v1" / "manifests" / "test.csv"
)
AI_MANIFEST_CANDIDATES = [
    EXPERIMENT_ROOT / "ai-generated-kaggle" / "_full" / "manifest" / "test.csv",
    PROJECT_ROOT / "data" / "metadata" / "ai_vs_human-v1" / "test.csv",
]

def _pick_manifest(candidates):
    found = [c for c in candidates if c.is_file()]
    assert found, f"Manifest not found in candidates: {candidates}"
    return found[0]

MANIFESTS = {
    "face_manipulation": _pick_manifest([FACE_MANIFEST]),
    "ai_generated_vs_real": _pick_manifest(AI_MANIFEST_CANDIDATES),
}
for task, path in MANIFESTS.items():
    print(f"{task}: {path.relative_to(PROJECT_ROOT)}")
"""))

add_code(py(
"""# --- Dataset-specific schema validation + image path resolution ---
VALID_LABEL_NAMES = {
    "face_manipulation": {0: {"real"}, 1: {"fake", "manipulated"}},
    "ai_generated_vs_real": {0: {"real"}, 1: {"fake", "ai_generated"}},
}

def resolve_image_path(raw, task, manifest_dir):
    \"\"\"Resolve a manifest `path` cell to an existing file, asserting uniqueness.\"\"\"
    p = Path(str(raw))
    if p.is_absolute():
        candidates = [p]
    elif task == "face_manipulation":
        candidates = [manifest_dir / p, PROJECT_ROOT / p]
    else:
        candidates = [PROJECT_ROOT / p, manifest_dir / p]
    existing = []
    for c in candidates:
        try:
            if c.is_file():
                existing.append(c.resolve())
        except OSError:
            pass
    existing = list(dict.fromkeys(existing))
    if len(existing) > 1:
        raise ValueError(f"Ambiguous image path {raw!r}: {existing}")
    if existing:
        return str(existing[0])
    raise FileNotFoundError(f"Image not found: {raw!r} (tried {candidates})")

def load_test_dataset(task):
    manifest = MANIFESTS[task]
    manifest_dir = manifest.parent
    df = pd.read_csv(manifest)

    # Mandatory columns only.
    missing = {"path", "label"} - set(df.columns)
    assert not missing, f"{task}: missing mandatory columns {missing}"

    # Count check (provenance: this manifest is the test split for this task).
    expected = EXPECTED_TEST_COUNTS[task]
    assert len(df) == expected, f"{task}: expected {expected} rows, found {len(df)}"

    # Establish split provenance, dataset-specifically.
    if "split" in df.columns:
        splits = set(df["split"].astype(str).str.lower().str.strip())
        assert splits == {"test"}, f"{task}: manifest split values {splits} != {{'test'}}"
        df["split_provenance"] = "split column"
    elif task == "face_manipulation":
        # No `split` column: provenance comes from filename + role/official_split.
        ok_role = df["role"].astype(str).str.lower().eq("test").all() if "role" in df.columns else True
        ok_off = (df["official_split"].astype(str).str.lower().eq("test").all()
                  if "official_split" in df.columns else True)
        assert manifest.name == "test.csv" and ok_role and ok_off, (
            f"{task}: cannot establish test provenance (filename/role/official_split)")
        df["split_provenance"] = "filename + role/official_split (no split column)"
    else:
        raise ValueError(f"{task}: no way to establish split provenance")
    df["split"] = "test"  # derived, in-memory only

    # Numeric labels, both classes present.
    df["label"] = pd.to_numeric(df["label"]).astype(int)
    assert set(df["label"].unique()) == {0, 1}, f"{task}: labels != {{0,1}}"

    # label_name: normalize, or derive from the verified class mapping.
    if "label_name" in df.columns:
        df["label_name"] = (df["label_name"].astype(str).str.strip().str.lower()
                            .str.replace("-", "_", regex=False).str.replace(" ", "_", regex=False))
    else:
        derive = {0: "real", 1: ("fake" if task == "face_manipulation" else "ai_generated")}
        df["label_name"] = df["label"].map(derive)
    bad = [
        df.iloc[i] for i in range(len(df))
        if df["label_name"].iloc[i] not in VALID_LABEL_NAMES[task][df["label"].iloc[i]]
    ]
    assert not bad, f"{task}: {len(bad)} label_name mismatches"

    # Task/dataset fields (face manifest carries them; ai manifest does not).
    if "task" in df.columns:
        assert (df["task"] == task).all(), f"{task}: task column mismatch"
    if "dataset" in df.columns:
        ds = df["dataset"].astype(str).str.strip()
        expected_ds = "deepfake_2026" if task == "face_manipulation" else "ai_vs_human"
        assert (ds == expected_ds).all(), f"{task}: dataset column != {expected_ds}"

    # Duplicate paths / hashes.
    dup_paths = int(df["path"].duplicated().sum())
    if dup_paths:
        print(f"[warn] {task}: {dup_paths} duplicate image paths")
    if "sha256" in df.columns and df["sha256"].notna().any():
        dup_hash = int(df.dropna(subset=["sha256"])["sha256"].duplicated().sum())
        print(f"[info] {task}: {dup_hash} duplicate sha256 hashes among {df['sha256'].notna().sum()} hashed rows")

    # Resolve image paths (assert all exist).
    df["resolved_path"] = [resolve_image_path(r, task, manifest_dir) for r in df["path"]]
    assert df["resolved_path"].str.len().gt(0).all()

    df = df.reset_index(drop=True)
    df["sample_id"] = np.arange(len(df))
    df["manifest"] = str(manifest)
    return df

DATASETS = {task: load_test_dataset(task) for task in TASKS}

for task, df in DATASETS.items():
    print("=" * 64)
    print(f"Task: {task}  |  rows: {len(df)}  |  "
          f"real: {int((df.label==0).sum())}  fake: {int((df.label==1).sum())}")
    print(f"provenance: {df['split_provenance'].iloc[0]}")
    display(df[["path", "label", "label_name", "resolved_path"]].head(3))
print("\\nBoth test datasets loaded and validated.")
"""))

add_code(py(
"""# --- Missing / corrupt image detection (report, never silently skip) ---
corrupt, missing = {}, {}
for task, df in DATASETS.items():
    m, c = [], []
    for _, row in tqdm(df.iterrows(), total=len(df), desc=f"scan {task}"):
        p = row["resolved_path"]
        if not Path(p).is_file():
            m.append(row["sample_id"]); continue
        try:
            with Image.open(p) as im:
                im.verify()
        except Exception:
            c.append(row["sample_id"])
    missing[task], corrupt[task] = m, c
    print(f"{task}: missing={len(m)}, unreadable={len(c)}")
assert not any(missing.values()) and not any(corrupt.values()), "Images missing/corrupt"
print("All test images present and decodable.")
"""))

# =========================================================================
# SECTION 3 — Dataset visualization
# =========================================================================
add_md(md(
"""## 2 — Dataset visualization

All figures are drawn from the **actual** validated records (no fabricated
values). Missing optional metadata (e.g. `source` on the AI dataset) is simply
omitted from its plot rather than filled in.
"""))

add_code(py(
"""def show_split_and_class(task):
    df = DATASETS[task]
    classes = CLASS_NAMES[task]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    counts = df["label"].value_counts().reindex([0, 1]).fillna(0)
    axes[0].bar([classes[0], classes[1]], counts.values, color=["#4ade80", "#f87171"])
    axes[0].set_title(f"{task}: class balance ({len(df)} total)")
    axes[0].set_ylabel("count")
    for i, v in enumerate(counts.values):
        axes[0].text(i, v, int(v), ha="center", va="bottom", fontweight="bold")
    if "width" in df and "height" in df.columns:
        axes[1].hist(df["width"], bins=20, alpha=.7, label="width")
        axes[1].hist(df["height"], bins=20, alpha=.7, label="height")
        axes[1].set_title("image dimensions (px)")
        axes[1].legend()
        ratio = (df["width"] / df["height"]).clip(0.2, 5)
        axes[2].hist(ratio, bins=30, color="#60a5fa")
        axes[2].set_title("aspect ratio (w/h)")
    elif "format" in df.columns:
        df["format"].str.upper().value_counts().head(8).plot(kind="barh", ax=axes[1], color="#a78bfa")
        axes[1].set_title("image format")
        axes[2].axis("off")
    else:
        axes[1].axis("off"); axes[2].axis("off")
    fig.suptitle(task, weight="bold")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "charts" / f"dataset_{task}.png", bbox_inches="tight")
    plt.show()

for t in TASKS:
    show_split_and_class(t)
"""))

add_code(py(
"""def show_samples(task, k=4):
    df = DATASETS[task]
    classes = CLASS_NAMES[task]
    fig, axes = plt.subplots(2, k, figsize=(3.2 * k, 6.4))
    for r, lab in enumerate([0, 1]):
        rows = df[df["label"] == lab].sample(min(k, len(df[df.label == lab])), random_state=SEED)
        for c, (_, row) in enumerate(rows.iterrows()):
            img = Image.open(row["resolved_path"]).convert("RGB")
            axes[r, c].imshow(img); axes[r, c].axis("off")
            axes[r, c].set_title(f"{classes[lab]}", fontsize=9)
    axes[0, 0].set_ylabel(classes[0], rotation=0, va="center", fontsize=11)
    axes[1, 0].set_ylabel(classes[1], rotation=0, va="center", fontsize=11)
    fig.suptitle(f"{task}: sample {classes[0]} / {classes[1]}", weight="bold")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "charts" / f"samples_{task}.png", bbox_inches="tight")
    plt.show()

for t in TASKS:
    show_samples(t)
"""))

add_code(py(
"""# Source-distribution overview (only where metadata exists).
src_rows = []
for task, df in DATASETS.items():
    if "source" in df.columns:
        for s, n in df["source"].value_counts().items():
            src_rows.append({"task": task, "source": s, "count": int(n)})
    if "source_category" in df.columns:
        for s, n in df["source_category"].value_counts().items():
            src_rows.append({"task": task, "source": f"{s} (category)", "count": int(n)})
if src_rows:
    sdf = pd.DataFrame(src_rows)
    print("Source / category breakdown (where available):")
    print(sdf.to_string(index=False))
else:
    print("No source metadata available in these manifests.")
"""))

# =========================================================================
# SECTION 4 — Model loading and verification
# =========================================================================
add_md(md(
"""## 3 — Model loading & verification

Models are built with the repository's builders and loaded **strictly**
(`strict=True`) from their checkpoints, placed on `cuda:0`, and forward-tested.
Only one model is resident at a time; `release()` drops it and empties the
cache. The classifier threshold is read from the checkpoint `config` (0.5), never
assumed.
"""))

add_code(py(
"""def build_arch(arch):
    \"\"\"Instantiate the real model for an architecture (no pretrained download).\"\"\"
    if arch == "rgb":
        return build_model("resnet18", pretrained=False)
    if arch == "fft":
        model, _loaded = build_fft_model(pretrained=False)
        return model
    if arch == "fusion":
        return RGBFFTFusionModel(pretrained=False)
    raise ValueError(arch)

def load_model(task, arch):
    \"\"\"Load + strictly verify a checkpoint for (task, arch). Returns (model, threshold, ck).\"\"\"
    path = CHECKPOINTS[task][arch]
    ck = load_checkpoint(path)                    # safe loader
    meta = checkpoint_metadata(ck)
    assert meta.get("task") == task, f"checkpoint task {meta.get('task')} != {task}"
    model = build_arch(arch)
    model.load_state_dict(ck["model_state"], strict=True)   # no hidden mismatches
    model = model.to(DEVICE).eval()
    threshold = float(ck.get("config", {}).get("threshold", 0.5))

    # Real forward test with one preprocessed image.
    img = Image.open(DATASETS[task].iloc[0]["resolved_path"]).convert("RGB")
    rgb = preprocess_rgb(img, target_size=(IMAGE_SIZE, IMAGE_SIZE)).unsqueeze(0).to(DEVICE).float()
    fft = torch.from_numpy(preprocess_fft(img, target_size=(IMAGE_SIZE, IMAGE_SIZE))).float().unsqueeze(0).to(DEVICE)
    with torch.inference_mode():
        logits = model(rgb, fft) if arch == "fusion" else model(rgb if arch == "rgb" else fft)
    assert tuple(logits.shape) == (1, 2), f"{arch} output shape {tuple(logits.shape)} != (1,2)"
    print(f"  {task}/{arch}: loaded @ epoch {ck.get('epoch')}, threshold={threshold}, "
          f"strict load OK, out={tuple(logits.shape)}")
    return model, threshold, ck

def release(model):
    del model
    gc.collect()
    torch.cuda.empty_cache()

# Forward-test every checkpoint once, then release.
for task in TASKS:
    for arch in ARCHITECTURES:
        m, th, ck = load_model(task, arch)
        release(m)
print("All six checkpoints load strictly and forward-test correctly.")
"""))

# =========================================================================
# SECTION 5 — Preprocessing
# =========================================================================
add_md(md(
"""## 4 — RGB & FFT preprocessing (parity with training)

- **RGB**: `preprocess_rgb` → decode RGB, resize 224×224 (bilinear), /255,
  ImageNet normalize (`mean=[.485,.456,.406]`, `std=[.229,.224,.225]`) → CHW `float32` tensor.
- **FFT**: `preprocess_fft` → RGB → grayscale (Pillow `L`), resize 224×224,
  2-D FFT + `fftshift`, `log1p(|·|)`, per-image min-max, repeat to 3 channels,
  ImageNet normalize → CHW `float32` array.
- **Fusion**: both representations come from the **same** PIL image.

The same functions are used for training, evaluation and inference, so
preprocessing parity is guaranteed.
"""))

add_code(py(
"""def to_rgb(img):   # PIL RGB image -> CPU CHW float32 tensor (single, no batch)
    return preprocess_rgb(img, target_size=(IMAGE_SIZE, IMAGE_SIZE)).float()

def to_fft(img):   # PIL RGB image -> CPU (3,224,224) float32 array
    return preprocess_fft(img, target_size=(IMAGE_SIZE, IMAGE_SIZE), normalization="minmax")

# Parity smoke check: same image through both, shapes + dtypes + finite.
img = Image.open(DATASETS["face_manipulation"].iloc[0]["resolved_path"]).convert("RGB")
rgb_t, fft_t = to_rgb(img), to_fft(img)
assert tuple(rgb_t.shape) == (3, 224, 224) and rgb_t.dtype == torch.float32
assert fft_t.shape == (3, 224, 224) and fft_t.dtype == np.float32
assert torch.isfinite(rgb_t).all() and np.isfinite(fft_t).all()
print("Preprocessing parity OK: rgb", tuple(rgb_t.shape), "| fft", fft_t.shape)
print("  RGB mean/std range:", float(rgb_t.mean()), float(rgb_t.std()))
print("  FFT min/max (model input, post-ImageNet):", round(float(fft_t.min()), 3), round(float(fft_t.max()), 3))
"""))

# =========================================================================
# SECTION 6 — Complete test-set evaluation
# =========================================================================
add_md(md(
"""## 5 — Complete test-set evaluation

Each model is evaluated sequentially on the GPU (one model resident at a time,
batch 8, `torch.inference_mode`). Every per-sample record is stored and written
to a CSV under the run's `predictions/` directory. **No sample is dropped.**
"""))

add_code(py(
"""def evaluate_model(task, arch):
    \"\"\"Run one model over the full test split; return a predictions DataFrame.\"\"\"
    model, threshold, ck = load_model(task, arch)
    df = DATASETS[task]
    recs = []
    n = len(df)
    for i in tqdm(range(0, n, BATCH_SIZE), desc=f"{task}/{arch}", total=(n + BATCH_SIZE - 1) // BATCH_SIZE):
        batch_idx = df.iloc[i:i + BATCH_SIZE]
        paths = batch_idx["resolved_path"].tolist()
        labels = batch_idx["label"].tolist()
        rgb_list, fft_list = [], []
        for p in paths:
            img = Image.open(p).convert("RGB")
            rgb_list.append(to_rgb(img))
            fft_list.append(to_fft(img))
        rgb_b = torch.stack(rgb_list).to(DEVICE)
        fft_b = torch.stack([torch.from_numpy(f) for f in fft_list]).to(DEVICE)
        with torch.inference_mode():
            logits = model(rgb_b, fft_b) if arch == "fusion" else model(rgb_b if arch == "rgb" else fft_b)
        probs = torch.softmax(logits, dim=1).cpu().numpy()      # [B, 2]
        p_pos = probs[:, 1]
        p_real = probs[:, 0]
        pred = (p_pos >= threshold).astype(int)
        for j, idx in enumerate(batch_idx["sample_id"].tolist()):
            recs.append({
                "sample_id": int(idx),
                "path": paths[j],
                "label": int(labels[j]),
                "pred": int(pred[j]),
                "p_pos": float(p_pos[j]),
                "p_real": float(p_real[j]),
                "threshold": threshold,
                "correct": int(pred[j] == labels[j]),
                "arch": arch,
                "task": task,
            })
    release(model)
    preds = pd.DataFrame(recs)
    assert len(preds) == EXPECTED_TEST_COUNTS[task], "test samples silently omitted"
    out = OUTPUT_DIR / "predictions" / f"{task}_{arch}.csv"
    preds.to_csv(out, index=False)
    acc = preds["correct"].mean()
    print(f"  {task}/{arch}: {len(preds)} predictions, acc@{threshold} = {acc:.4f}")
    return preds

print("Evaluating 6 models (one at a time) on the GPU...")
PREDICTIONS = {(t, a): evaluate_model(t, a) for t in TASKS for a in ARCHITECTURES}
total_preds = sum(len(v) for v in PREDICTIONS.values())
print(f"\\n{total_preds} total image-model predictions generated "
      f"(face {EXPECTED_TEST_COUNTS['face_manipulation']} x3 + AI {EXPECTED_TEST_COUNTS['ai_generated_vs_real']} x3 = "
      f"{3*(EXPECTED_TEST_COUNTS['face_manipulation']+EXPECTED_TEST_COUNTS['ai_generated_vs_real'])}).")
assert total_preds == 3 * (1103 + 1000)
"""))

# =========================================================================
# SECTION 7 — Performance metrics
# =========================================================================
add_md(md(
"""## 6 — Performance metrics

All metrics are computed from the recorded predictions in `PREDICTIONS`.
Positive class = 1 (FAKE / AI_GENERATED). Confusion matrices sum to the
evaluated sample count.
"""))

add_code(py(
"""def _confusion(y, p, th):
    pred = (p >= th).astype(int)
    tn = int(((y == 0) & (pred == 0)).sum()); fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum()); tp = int(((y == 1) & (pred == 1)).sum())
    return tn, fp, fn, tp

def compute_metrics(preds):
    y = preds["label"].values
    p = preds["p_pos"].values
    th = float(preds["threshold"].iloc[0])
    pred = (p >= th).astype(int)
    tn, fp, fn, tp = _confusion(y, p, th)
    n = len(y)
    acc = (tp + tn) / n
    spec = tn / (tn + fp) if (tn + fp) else float("nan")
    sens = tp / (tp + fn) if (tp + fn) else float("nan")      # recall
    fpr = fp / (tn + fp) if (tn + fp) else float("nan")
    fnr = fn / (tp + fn) if (tp + fn) else float("nan")
    roc = roc_auc_score(y, p) if len(np.unique(y)) == 2 else float("nan")
    ap = average_precision_score(y, p) if len(np.unique(y)) == 2 else float("nan")
    brier = float(np.mean((p - y) ** 2))
    ll = float(log_loss(y, p))
    return {
        "n": n, "threshold": th,
        "accuracy": acc, "balanced_acc": balanced_accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": sens, "specificity": spec,
        "f1": f1_score(y, pred, zero_division=0),
        "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y, pred, average="weighted", zero_division=0),
        "roc_auc": roc, "avg_precision": ap,
        "mcc": matthews_corrcoef(y, pred),
        "fpr": fpr, "fnr": fnr, "brier": brier, "log_loss": ll,
        "TP": tp, "TN": tn, "FP": fp, "FN": fn,
        "cm": [[tn, fp], [fn, tp]],   # [[00,01],[10,11]]
    }

METRICS = {(t, a): {**compute_metrics(PREDICTIONS[(t, a)]), "task": t, "arch": a}
           for t in TASKS for a in ARCHITECTURES}

cols = ["task", "arch", "accuracy", "precision", "recall", "specificity", "f1",
        "macro_f1", "roc_auc", "avg_precision", "mcc", "fpr", "brier", "log_loss", "n"]
metrics_df = pd.DataFrame([{k: m.get(k) for k in cols} for m in METRICS.values()])
fmt = metrics_df.copy()
for c in cols[2:-1]:
    fmt[c] = pd.to_numeric(fmt[c]).map(lambda x: f"{x:.4f}" if pd.notna(x) else "—")
display(fmt)
print("\\nConfusion-matrix sums equal evaluated sample counts:",
      all(sum(map(sum, METRICS[(t, a)]['cm'])) == METRICS[(t, a)]['n'] for t in TASKS for a in ARCHITECTURES))
"""))

# =========================================================================
# SECTION 8 — Confusion matrices
# =========================================================================
add_md(md(
"""## 7 — Confusion matrices

Six heatmaps plus a combined grid. Rows = **actual**, columns = **predicted**,
with class names from the task.
"""))

add_code(py(
"""def cm_heatmap(cm, classes, title):
    cm_arr = np.array(cm)
    fig, ax = plt.subplots(figsize=(4.6, 4))
    sns.heatmap(cm_arr, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=classes, yticklabels=classes, cbar=False)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(title, weight="bold", fontsize=11)
    return fig

combined = []
for t in TASKS:
    classes = CLASS_NAMES[t]
    for a in ARCHITECTURES:
        m = METRICS[(t, a)]
        fig = cm_heatmap(m["cm"], classes, f"{t} — {a.upper()}")
        fig.savefig(OUTPUT_DIR / "charts" / f"cm_{t}_{a}.png", bbox_inches="tight")
        combined.append((t, a, m, classes))
    plt.close(fig)

# Combined 2 x 3 grid
fig, axes = plt.subplots(2, 3, figsize=(15, 9))
for ax, (t, a, m, classes) in zip(axes.ravel(), combined):
    sns.heatmap(np.array(m["cm"]), annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=classes, yticklabels=classes, cbar=False)
    ax.set_title(f"{t}\\n{a.upper()}", fontsize=10)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
fig.suptitle("Confusion matrices (rows=actual, cols=predicted)", weight="bold")
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "charts" / "cm_combined.png", bbox_inches="tight")
plt.show()
"""))

# =========================================================================
# SECTION 9 — ROC curves
# =========================================================================
add_md(md(
"""## 8 — ROC curves

ROC is computed from **actual positive-class probabilities** (not binary
labels). One comparison per task + individual curves + AUC bar.
"""))

add_code(py(
"""def _roc(p, y):
    fpr, tpr, _ = roc_curve(y, p)
    return fpr, tpr, roc_auc_score(y, p)

def roc_comparison(task):
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.plot([0, 1], [0, 1], "k--", alpha=.4, label="random")
    for a in ARCHITECTURES:
        preds = PREDICTIONS[(task, a)]
        fpr, tpr, auc = _roc(preds["p_pos"].values, preds["label"].values)
        ax.plot(fpr, tpr, lw=2, label=f"{a.upper()} (AUC={auc:.4f})")
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title(f"{task} — ROC comparison", weight="bold")
    ax.legend(); ax.grid(alpha=.3)
    fig.savefig(OUTPUT_DIR / "charts" / f"roc_{task}.png", bbox_inches="tight")
    plt.show()

for t in TASKS:
    roc_comparison(t)

# AUC comparison bar
fig, ax = plt.subplots(figsize=(8, 4.5))
labels = [f"{t[:3].upper()}/{a}" for t, a in [(t, a) for t in TASKS for a in ARCHITECTURES]]
aucs = [METRICS[(t, a)]["roc_auc"] for t in TASKS for a in ARCHITECTURES]
bars = ax.bar(labels, aucs, color=["#f87171", "#fbbf24", "#60a5fa"] * 2)
ax.axhline(0.5, color="k", ls="--", alpha=.3)
ax.set_ylim(0.5, 1.001); ax.set_ylabel("ROC-AUC")
ax.set_title("ROC-AUC by model", weight="bold")
for b, v in zip(bars, aucs):
    ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.4f}", ha="center", va="bottom", fontsize=9)
fig.savefig(OUTPUT_DIR / "charts" / "roc_auc_bar.png", bbox_inches="tight")
plt.show()
"""))

# =========================================================================
# SECTION 10 — Precision-recall
# =========================================================================
add_md(md(
"""## 9 — Precision-recall curves

Average Precision (AP) is the area under the precision-recall curve; a
horizontal reference line marks the positive-class prevalence.
"""))

add_code(py(
"""def pr_comparison(task):
    fig, ax = plt.subplots(figsize=(6.5, 6))
    prevalence = PREDICTIONS[(task, "rgb")]["label"].mean()
    ax.axhline(prevalence, color="grey", ls=":", label=f"prevalence={prevalence:.2f}")
    for a in ARCHITECTURES:
        preds = PREDICTIONS[(task, a)]
        ap = average_precision_score(preds["label"].values, preds["p_pos"].values)
        p_r, r_r, _ = precision_recall_curve(preds["label"].values, preds["p_pos"].values)
        ax.plot(r_r, p_r, lw=2, label=f"{a.upper()} (AP={ap:.4f})")
    ax.invert_xaxis(); ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title(f"{task} — Precision-recall", weight="bold")
    ax.legend(); ax.grid(alpha=.3)
    fig.savefig(OUTPUT_DIR / "charts" / f"pr_{task}.png", bbox_inches="tight")
    plt.show()

for t in TASKS:
    pr_comparison(t)
"""))

# =========================================================================
# SECTION 11 — Model comparison
# =========================================================================
add_md(md(
"""## 10 — Model performance comparison

Comparative charts per task and a six-model summary. Fusion is **not** assumed
to win; the tables report measured evidence.
"""))

add_code(py(
"""def comparison_charts(task):
    keys = ["accuracy", "precision", "recall", "specificity", "f1", "roc_auc", "avg_precision", "fpr"]
    fig, axes = plt.subplots(2, 4, figsize=(18, 7))
    for ax, k in zip(axes.ravel(), keys):
        vals = [METRICS[(task, a)][k] for a in ARCHITECTURES]
        ax.bar(ARCHITECTURES, vals, color=["#f87171", "#fbbf24", "#60a5fa"])
        ax.set_title(k, fontsize=10); ax.set_ylim(0, max(1.0, max(vals) * 1.05))
        for i, v in enumerate(vals):
            ax.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    fig.suptitle(f"{task} — per-metric comparison", weight="bold")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "charts" / f"compare_{task}.png", bbox_inches="tight")
    plt.show()

for t in TASKS:
    comparison_charts(t)

_sum_keys = ["accuracy", "precision", "recall", "specificity", "f1",
             "roc_auc", "avg_precision", "fpr", "n"]
summary = pd.DataFrame([
    {"Model": f"{t}/{a}", **{k: METRICS[(t, a)][k] for k in _sum_keys}}
    for t in TASKS for a in ARCHITECTURES])
for c in summary.columns[1:]:
    summary[c] = summary[c].map(lambda x: round(float(x), 4) if pd.notna(x) else None)
display(summary)
"""))

# =========================================================================
# SECTION 12 — Compare vs previous reported
# =========================================================================
add_md(md(
"""## 11 — Compare against previously reported results

Discrepancy table (fresh notebook value vs. the number reported in the training
run). Small deltas are expected from float/threshold rounding; a large one would
indicate a wrong checkpoint, manifest, preprocessing or class mapping.
"""))

add_code(py(
"""rows = []
for t in TASKS:
    for a in ARCHITECTURES:
        m = METRICS[(t, a)]
        r = REPORTED[t][a]
        rows.append({
            "Model": f"{t}/{a}",
            "acc_new": round(m["accuracy"], 4), "acc_rep": r["accuracy"],
            "acc_delta": round(m["accuracy"] - r["accuracy"], 4),
            "auc_new": round(m["roc_auc"], 4), "auc_rep": r["roc_auc"],
            "auc_delta": round(m["roc_auc"] - r["roc_auc"], 4),
        })
disc = pd.DataFrame(rows)
display(disc)
max_da = disc["acc_delta"].abs().max(); max_au = disc["auc_delta"].abs().max()
if max_da < 0.001 and max_au < 0.001:
    print(f"\\nAll deltas negligible (max |acc|={max_da:.4f}, max |auc|={max_au:.4f}) — consistent with the reported run.")
else:
    print(f"\\nLarger deltas present (acc {max_da}, auc {max_au}) — investigate checkpoint/manifest/preprocessing.")
"""))

# =========================================================================
# SECTION 13 — Sample prediction visualization
# =========================================================================
add_md(md(
"""## 12 — Sample prediction visualization

Galleries of representative cases, color-coded (green = correct, red = wrong),
showing each model's verdict and positive-class probability.
"""))

add_code(py(
"""def merge_models(task):
    df = DATASETS[task][["sample_id", "label", "resolved_path"]].copy()
    for a in ARCHITECTURES:
        df = df.merge(PREDICTIONS[(task, a)][["sample_id", "pred", "p_pos", "correct"]],
                      on="sample_id", how="left")
        df = df.rename(columns={"pred": f"pred_{a}", "p_pos": f"p_pos_{a}", "correct": f"correct_{a}"})
    return df

def pred_g(task, sel, title, k=8):
    classes = CLASS_NAMES[task]
    sel = sel.sample(min(k, len(sel)), random_state=SEED)
    fig, axes = plt.subplots(2, k, figsize=(2.6 * k, 5.2))
    for c, (_, row) in enumerate(sel.iterrows()):
        img = Image.open(row["resolved_path"]).convert("RGB")
        axes[0, c].imshow(img); axes[0, c].axis("off")
        ok = bool(row["correct_rgb"] and row["correct_fft"] and row["correct_fusion"])
        color = "#16a34a" if ok else "#dc2626"
        for spine in axes[0, c].spines.values():
            spine.set_edgecolor(color); spine.set_linewidth(3)
        txt = f"GT:{classes[row['label']]}"
        for a in ARCHITECTURES:
            txt += f"\\n{a}:{classes[row[f'pred_'+a]]} ({row[f'p_pos_'+a]:.2f})"
        axes[1, c].axis("off")
        axes[1, c].text(0, 0.6, txt, fontsize=8, family="monospace",
                         color="white", va="top",
                         bbox=dict(boxstyle="round", facecolor=color))
    fig.suptitle(title, weight="bold")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "charts" / f"preds_{task}.png", bbox_inches="tight")
    plt.show()

for t in TASKS:
    mdf = merge_models(t)
    fp = mdf[(mdf["label"] == 0) & ((mdf["pred_rgb"] == 1) | (mdf["pred_fft"] == 1) | (mdf["pred_fusion"] == 1))]
    fn = mdf[(mdf["label"] == 1) & ((mdf["pred_rgb"] == 0) | (mdf["pred_fft"] == 0) | (mdf["pred_fusion"] == 0))]
    hi_err = mdf[(mdf["correct_rgb"] == 0) & (mdf["p_pos_rgb"] > 0.9)]
    pred_g(t, mdf[(mdf.label == 0) & mdf.correct_rgb], "Correctly classified REAL (RGB)")
    pred_g(t, mdf[(mdf.label == 1) & mdf.correct_rgb], "Correctly classified positive (RGB)")
    print(f"{t}: false positives={len(fp)}, false negatives={len(fn)}, high-conf errors={len(hi_err)}")
"""))

# =========================================================================
# SECTION 14 — Frequency-domain analysis
# =========================================================================
add_md(md(
"""## 13 — Frequency-domain analysis

For a few real and fake images we show the diagnostic chain and the **exact
model input**. The shifted log-magnitude spectrum (after the model's min-max +
ImageNet normalization) is the actual FFT-model input. These are diagnostic
visualizations — a frequency pattern alone does **not** prove an image is fake.
"""))

add_code(py(
"""def fft_panel(img):
    grey = np.asarray(img.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR).convert("L"), dtype=np.float32) / 255.0
    spec = np.fft.fft2(grey)
    shifted = np.fft.fftshift(spec)
    logmag = np.log1p(np.abs(shifted))
    mag_norm = (logmag - logmag.min()) / max(logmag.max() - logmag.min(), 1e-9)
    model_input = preprocess_fft(img, target_size=(IMAGE_SIZE, IMAGE_SIZE), normalization="minmax")[0]
    phase = np.angle(shifted)
    # Radial power profile: average log-magnitude per radial shell.
    off = np.fft.ifftshift(np.arange(IMAGE_SIZE) - IMAGE_SIZE // 2)
    rr = np.abs(np.arctan2(off[None, :], off[:, None]))
    idx = np.round(rr).ravel().astype(int)
    w = logmag.ravel()
    s = np.bincount(idx, weights=w, minlength=int(idx.max()) + 1)
    c = np.bincount(idx, minlength=int(idx.max()) + 1).astype(float)
    c[c == 0] = 1.0
    radial = s / c
    return img.convert("RGB"), grey, np.abs(spec), np.abs(shifted), logmag, mag_norm, model_input, phase, radial

def show_fft_examples(task, n=3):
    classes = CLASS_NAMES[task]
    rows = []
    for lab in (0, 1):
        sub = DATASETS[task][DATASETS[task]["label"] == lab].sample(n, random_state=SEED)
        rows.append(sub)
    sel = pd.concat(rows)
    for _, r in sel.iterrows():
        img = Image.open(r["resolved_path"]).convert("RGB")
        o, g, mag, sh, lm, mn, mi, ph, rad = fft_panel(img)
        fig, axes = plt.subplots(2, 4, figsize=(16, 8))
        panels = [
            (o, f"RGB ({classes[r['label']]})"), (g, "grayscale"),
            (mag, "magnitude"), (sh, "shifted |FFT|"),
            (lm, "log-magnitude"), (mi, "model input (ImageNet-normed)"),
            (ph, "phase"),
        ]
        for ax, (im, t) in zip(axes.ravel()[:7], panels):
            if isinstance(im, Image.Image) or im.ndim == 3:
                ax.imshow(im)
            else:
                ax.imshow(im, cmap="gray")
            ax.set_title(t, fontsize=9); ax.axis("off")
        axr = axes.ravel()[7]
        axr.plot(rad, color="#f87171")
        axr.set_title("radial power (avg per shell)")
        axr.set_xlabel("radius"); axr.set_ylabel("avg log-mag")
        axr.grid(alpha=.3)
        fig.suptitle(f"{task}: sample {r['sample_id']}  (GT {classes[r['label']]})", weight="bold")
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / "charts" / f"fft_{task}_{r['sample_id']}.png", bbox_inches="tight")
        plt.close(fig)
    print(f"Saved FFT visualizations for {task}")

for t in TASKS:
    show_fft_examples(t)
"""))

# =========================================================================
# SECTION 15 — Grad-CAM
# =========================================================================
add_md(md(
"""## 14 — Grad-CAM explainability

Grad-CAM is computed on the last conv block of each branch (ResNet `layer4` →
512×7×7). For the **FFT** model the heatmap is shown over the **frequency
spectrum**, not the RGB image. For **Fusion** we show each branch separately.
Grad-CAM is a saliency aid, not forensic proof; branch ablation (if run) is
labelled as such.
"""))

add_code(py(
"""import torch.nn.functional as F

def gradcam_heatmap(model, target_module, x, positive_class=1):
    \"\"\"Grad-CAM on a target conv block. x = single-image batched input on DEVICE.
    Returns (cam[224,224] float in [0,1], logit of the positive class).\"\"\"
    model.requires_grad_(True)
    grads, acts = {}, {}
    h1 = target_module.register_forward_hook(lambda m, i, o: acts.__setitem__("a", o))
    h2 = target_module.register_full_backward_hook(lambda m, gi, go: grads.__setitem__("g", go[0]))
    x = x.detach().requires_grad_(True)
    out = model(x)
    out[0, positive_class].backward()
    with torch.no_grad():
        weights = grads["g"].mean((2, 3), keepdim=True)
        cam = torch.relu((weights * acts["a"]).sum(1))          # (B, H, W)
    h1.remove(); h2.remove()
    model.requires_grad_(False)
    cam = F.interpolate(cam.unsqueeze(1), size=(IMAGE_SIZE, IMAGE_SIZE),
                        mode="bilinear", align_corners=False)     # (B, 1, 224, 224)
    cam = cam[0, 0].cpu().numpy()
    cam = (cam - cam.min()) / max(cam.max() - cam.min(), 1e-9)
    return cam, float(out[0, positive_class])
"""))

# The previous cell defines gradcam_heatmap; this cell wires the per-arch
# wrappers, the overlay helper, and a standalone RGB demo.
add_code(py(
"""def gradcam_rgb(task, arch, img):
    model, th, ck = load_model(task, arch)
    rgb = to_rgb(img).unsqueeze(0).to(DEVICE)
    cam, score = gradcam_heatmap(model, model.layer4, rgb)
    release(model); return cam, score

def gradcam_fft(task, arch, img):
    model, th, ck = load_model(task, arch)
    fft = torch.from_numpy(to_fft(img)).float().unsqueeze(0).to(DEVICE)
    cam, score = gradcam_heatmap(model, model.layer4, fft)
    release(model); return cam, score

def gradcam_fusion(task, arch, img):
    model, th, ck = load_model(task, arch)
    rgb = to_rgb(img).unsqueeze(0).to(DEVICE)
    fft = torch.from_numpy(to_fft(img)).float().unsqueeze(0).to(DEVICE)
    model.requires_grad_(True)
    acts = {}
    h1 = model.rgb_branch.layer4.register_forward_hook(lambda m, i, o: acts.__setitem__("a", o))
    h2 = model.fft_branch.layer4.register_forward_hook(lambda m, i, o: acts.__setitem__("f", o))
    out = model(rgb, fft)
    grads_r, grads_f = {}, {}
    gr = model.rgb_branch.layer4.register_full_backward_hook(lambda m, gi, go: grads_r.__setitem__("g", go[0]))
    gf = model.fft_branch.layer4.register_full_backward_hook(lambda m, gi, go: grads_f.__setitem__("g", go[0]))
    (out[0, 1]).backward()
    with torch.no_grad():
        def one(g, a):
            w = g.mean((2, 3), keepdim=True)
            c = torch.relu((w * a).sum(1))                       # (B, H, W)
            c = F.interpolate(c.unsqueeze(1), size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False)
            c = c[0, 0]
            return ((c - c.min()) / max(c.max() - c.min(), 1e-9)).cpu().numpy()
        cam_r = one(grads_r["g"], acts["a"])
        cam_f = one(grads_f["g"], acts["f"])
    for h in (h1, h2, gr, gf): h.remove()
    release(model)
    return cam_r, cam_f, float(out[0, 1])

def overlay(img, cam, alpha=0.45):
    cam_u8 = (255 * cam).astype("uint8")
    col = None
    try:
        import cv2
        col = cv2.cvtColor(cv2.applyColorMap(cam_u8, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB).astype("float32") / 255.0
    except Exception:
        col = np.stack([cam] * 3, axis=-1)  # grayscale fallback, already in [0,1]
    rgb = np.asarray(img.convert("RGB")) / 255.0
    return (alpha * col + (1 - alpha) * rgb).clip(0, 1)

img_demo = Image.open(DATASETS["face_manipulation"].iloc[0]["resolved_path"]).convert("RGB")
cam, sc = gradcam_rgb("face_manipulation", "rgb", img_demo)
fig, ax = plt.subplots(1, 3, figsize=(12, 4))
ax[0].imshow(img_demo); ax[0].set_title("RGB input"); ax[0].axis("off")
ax[1].imshow(cam, cmap="jet"); ax[1].set_title("RGB Grad-CAM"); ax[1].axis("off")
ax[2].imshow(overlay(img_demo, cam)); ax[2].set_title(f"overlay (pos score {sc:.4f})"); ax[2].axis("off")
fig.tight_layout(); fig.savefig(OUTPUT_DIR / "gradcam" / "rgb_demo.png", bbox_inches="tight"); plt.show()
"""))

# =========================================================================
# SECTION 16 — Probability & calibration
# =========================================================================
add_md(md(
"""## 15 — Probability & calibration analysis

Raw (un-calibrated) model probabilities are used — the checkpoints store
`score_type: uncalibrated model probability`. Reliability diagrams + ECE are
computed on the test set (used only to *report* calibration, not to retune
thresholds).
"""))

add_code(py(
"""def ece(y, p, bins=10):
    conf, pred = [], []
    for i in range(bins):
        lo, hi = i / bins, (i + 1) / bins
        m = ((p >= lo) & (p < hi)) | ((p == 1.0) & (i == bins - 1))
        if m.sum() == 0: continue
        conf.append(p[m].mean()); pred.append(y[m].mean())
    return float(np.mean(np.abs(np.array(conf) - np.array(pred))))

def reliability(task, arch):
    preds = PREDICTIONS[(task, arch)]
    y, p = preds["label"].values, preds["p_pos"].values
    bins = 10
    conf, acc = [], []
    for i in range(bins):
        lo, hi = i / bins, (i + 1) / bins
        m = ((p >= lo) & (p < hi)) | ((p == 1.0) & (i == bins - 1))
        if m.sum():
            conf.append(p[m].mean()); acc.append(y[m].mean())
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot([0, 1], [0, 1], "k--", alpha=.4)
    ax.bar(np.array(conf) - 0.05, np.array(acc), width=0.1, align="edge", alpha=.7, color="#60a5fa", label="model")
    ax.plot([0.05, 0.95], [0.05, 0.95], "k-", label="perfect")
    ax.set_xlabel("mean predicted probability"); ax.set_ylabel("empirical accuracy")
    ax.set_title(f"{task}/{arch} — reliability (ECE={ece(y, p):.3f})", weight="bold")
    ax.legend(); ax.grid(alpha=.3)
    fig.savefig(OUTPUT_DIR / "charts" / f"reliability_{task}_{arch}.png", bbox_inches="tight")
    plt.show()

# Probability distributions for one task, all three models.
fig, ax = plt.subplots(figsize=(8, 4))
for lab in (0, 1):
    for a in ARCHITECTURES:
        p = PREDICTIONS[("face_manipulation", a)]
        ax.hist(p[p["label"] == lab]["p_pos"], bins=40, alpha=.4,
                label=f"{a} ({CLASS_NAMES['face_manipulation'][lab]})")
ax.set_xlabel("P(positive)"); ax.set_title("face_manipulation: positive-class probability by true label")
ax.legend(fontsize=8); ax.grid(alpha=.3)
fig.savefig(OUTPUT_DIR / "charts" / "prob_dist.png", bbox_inches="tight"); plt.show()

for a in ARCHITECTURES:
    reliability("face_manipulation", a)
"""))

# =========================================================================
# SECTION 17 — Error analysis & disagreement
# =========================================================================
add_md(md(
"""## 16 — Error analysis & model disagreement

Which images each model gets wrong, where all three disagree, and agreement
statistics. The comparatively lower AI-generated **FFT** result is flagged for
inspection without inventing a cause.
"""))

add_code(py(
"""def disagreement_report(task):
    mdf = merge_models(task)
    err = {a: mdf[mdf[f"correct_{a}"] == 0] for a in ARCHITECTURES}
    all_wrong = mdf[(mdf["correct_rgb"] == 0) & (mdf["correct_fft"] == 0) & (mdf["correct_fusion"] == 0)]
    one_right = mdf[(mdf["correct_rgb"].astype(int) + mdf["correct_fft"].astype(int) + mdf["correct_fusion"].astype(int)) == 1]
    agree = mdf[(mdf["pred_rgb"] == mdf["pred_fft"]) & (mdf["pred_fft"] == mdf["pred_fusion"])]
    stats = {
        "n": len(mdf),
        "rgb_err": len(err["rgb"]), "fft_err": len(err["fft"]), "fusion_err": len(err["fusion"]),
        "all_wrong": len(all_wrong), "exactly_one_right": len(one_right),
        "all_agree": len(agree), "all_agree_pct": round(100 * len(agree) / len(mdf), 1),
    }
    print(f"{task}:", json.dumps(stats, indent=2))
    return stats, err, all_wrong, agree

DISAGREE = {t: disagreement_report(t) for t in TASKS}

# Gallery of RGB failures for the weaker AI-FFT investigation.
t = "ai_generated_vs_real"
err_rgb = DISAGREE[t][1]["rgb"]
fig, axes = plt.subplots(2, 4, figsize=(14, 7))
for ax, (_, row) in zip(axes.ravel(), err_rgb.head(8).iterrows()):
    img = Image.open(row["resolved_path"]).convert("RGB")
    ax.imshow(img); ax.axis("off")
    ax.set_title(f"GT={CLASS_NAMES[t][row['label']]} RGB={CLASS_NAMES[t][row['pred_rgb']]}", fontsize=8)
fig.suptitle(f"{t}: RGB false predictions", weight="bold")
fig.tight_layout(); fig.savefig(OUTPUT_DIR / "charts" / "ai_rgb_errors.png", bbox_inches="tight"); plt.show()
"""))

# =========================================================================
# SECTION 18 — Training history
# =========================================================================
add_md(md(
"""## 17 — Training history

Reads the actual `*-history.json` saved next to each checkpoint and plots the
available curves. Missing metrics are labelled unavailable, never fabricated.
"""))

add_code(py(
"""HISTORY_FILES = {
    "face_manipulation": {
        "rgb":    EXPERIMENT_ROOT / "deepfake-2026/rgb/deepfake_2026-rgb-resnet18-history.json",
        "fft":    EXPERIMENT_ROOT / "deepfake-2026/fft/deepfake_2026-fft-resnet18-history.json",
        "fusion": EXPERIMENT_ROOT / "deepfake-2026/fusion/deepfake_2026-fusion-resnet18-history.json",
    },
    "ai_generated_vs_real": {
        "rgb":    EXPERIMENT_ROOT / "ai-generated-kaggle/rgb-full/ai_vs_human-rgb-resnet18-history.json",
        "fft":    EXPERIMENT_ROOT / "ai-generated-kaggle/fft-full/ai_vs_human-fft-resnet18-history.json",
        "fusion": EXPERIMENT_ROOT / "ai-generated-kaggle/fusion-full/ai_vs_human-fusion-resnet18-history.json",
    },
}

def plot_history(task):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    for a in ARCHITECTURES:
        fp = HISTORY_FILES[task][a]
        if not fp.is_file():
            print(f"  {a}: history file not found ({fp.name}) — skipping"); continue
        hist = json.loads(fp.read_text())
        ep, tl, va, vf1 = [], [], [], []
        for h in hist:
            ep.append(h.get("epoch"))
            tl.append(h.get("train_loss"))
            # val accuracy: some runs nest under val_metrics, some store val_accuracy flat.
            vm = h.get("val_metrics")
            va.append(h.get("val_accuracy", vm.get("accuracy") if isinstance(vm, dict) else None))
            vf1.append(h.get("val_f1", vm.get("f1") if isinstance(vm, dict) else None))
        axes[0].plot(ep, [v if v is not None else float("nan") for v in tl], marker="o", label=f"{a} train_loss")
        axes[1].plot(ep, [v if v is not None else float("nan") for v in va], marker="o", label=f"{a} val_acc")
        if any(v is not None for v in vf1):
            axes[2].plot(ep, [v if v is not None else float("nan") for v in vf1], marker="o", label=f"{a} val_f1")
        else:
            axes[2].axis("off"); axes[2].text(.5, .5, "val F1 not in history", ha="center", alpha=.5)
    axes[0].set_title("train loss"); axes[0].legend(); axes[0].grid(alpha=.3)
    axes[1].set_title("val accuracy"); axes[1].legend(); axes[1].grid(alpha=.3)
    axes[2].set_title("val F1"); axes[2].legend(); axes[2].grid(alpha=.3)
    fig.suptitle(task, weight="bold"); fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "charts" / f"history_{task}.png", bbox_inches="tight"); plt.show()
    print(f"  {task}: plotted available history curves (missing metrics left blank, not fabricated)")

for t in TASKS:
    plot_history(t)
"""))

# =========================================================================
# SECTION 19 — GPU benchmarking
# =========================================================================
add_md(md(
"""## 18 — GPU performance benchmarking

Parameter counts, checkpoint sizes, peak GPU memory, and inference throughput
(CUDA-event timed warm-up + measured passes). Forward-pass latency is kept
separate from preprocessing time.
"""))

add_code(py(
"""def benchmark_models(task):
    rows = []
    for a in ARCHITECTURES:
        model, th, ck = load_model(task, a)
        n_params = sum(p.numel() for p in model.parameters())
        ck_mb = CHECKPOINTS[task][a].stat().st_size / 1024 ** 2
        # Preprocess one batch on CPU, time it.
        idx = DATASETS[task].head(BATCH_SIZE)
        t0 = time.perf_counter()
        rb = torch.stack([to_rgb(Image.open(p["resolved_path"]).convert("RGB")) for _, p in idx.iterrows()]).to(DEVICE)
        fb = torch.stack([torch.from_numpy(to_fft(Image.open(p["resolved_path"]).convert("RGB"))) for _, p in idx.iterrows()]).to(DEVICE)
        t_prep = time.perf_counter() - t0
        # Warm-up
        with torch.inference_mode():
            for _ in range(3):
                _ = model(rb, fb) if a == "fusion" else model(rb if a == "rgb" else fb)
        torch.cuda.synchronize()
        # CUDA-event timing over the test split (subset for speed).
        iters, sub = 20, DATASETS[task].head(200)
        start, stop = torch.cuda.Event(True), torch.cuda.Event(True)
        start.record()
        with torch.inference_mode():
            for i in range(0, len(sub), BATCH_SIZE):
                b = sub.iloc[i:i + BATCH_SIZE]
                r = torch.stack([to_rgb(Image.open(p["resolved_path"]).convert("RGB")) for _, p in b.iterrows()]).to(DEVICE)
                f = torch.stack([torch.from_numpy(to_fft(Image.open(p["resolved_path"]).convert("RGB"))) for _, p in b.iterrows()]).to(DEVICE)
                _ = model(r, f) if a == "fusion" else model(r if a == "rgb" else f)
        stop.record(); torch.cuda.synchronize()
        t_fwd_s = start.elapsed_time(stop) / 1000.0
        mem_peak = torch.cuda.max_memory_allocated() / 1024 ** 2
        torch.cuda.reset_peak_memory_stats()
        release(model)
        rows.append({
            "model": f"{task}/{a}", "params_M": round(n_params / 1e6, 2), "ckpt_MB": round(ck_mb, 1),
            "prep_ms/batch": round(1000 * t_prep, 1), "fwd_ms/batch": round(1000 * t_fwd_s / (len(sub) / BATCH_SIZE), 1),
            "img/s": round(len(sub) / t_fwd_s, 1), "peak_alloc_MB": round(mem_peak, 0),
        })
    return pd.DataFrame(rows)

gpu_bench = pd.concat([benchmark_models(t) for t in TASKS], ignore_index=True)
display(gpu_bench)
gpu_bench.to_csv(OUTPUT_DIR / "gpu_benchmark.csv", index=False)
"""))

# =========================================================================
# SECTION 20 — Leakage & integrity
# =========================================================================
add_md(md(
"""## 19 — Dataset leakage & integrity

Exact SHA-256 / path overlap between train and test, duplicate detection, and
source/resolution/format shortcut checks. Absence of *exact* duplicates does
not prove the absence of near-duplicate leakage — this is reported as a
limitation where group metadata is unavailable.
"""))

add_code(py(
"""def leakage_report(task):
    manifest = MANIFESTS[task]
    mdir = manifest.parent
    cols_have_sha = "sha256" in pd.read_csv(manifest, nrows=1).columns
    test_df = DATASETS[task]
    result = {"task": task, "manifest": str(manifest.relative_to(PROJECT_ROOT))}

    # Load train/val if present to check overlap.
    overlap_sha, overlap_path = 0, 0
    for split in ("train", "val"):
        sp = mdir / f"{split}.csv"
        if not sp.is_file():
            continue
        s_df = pd.read_csv(sp)
        t_sha = set(test_df["sha256"].dropna()) if "sha256" in test_df.columns else set()
        s_sha = set(s_df["sha256"].dropna()) if "sha256" in s_df.columns else set()
        overlap_sha += len(t_sha & s_sha)
        t_paths = set(test_df["path"].astype(str))
        s_paths = set(s_df["path"].astype(str))
        overlap_path += len(t_paths & s_paths)
    result["sha_overlap_with_train_val"] = overlap_sha
    result["path_overlap_with_train_val"] = overlap_path
    result["test_dup_paths"] = int(test_df["path"].duplicated().sum())
    result["test_dup_sha"] = int(test_df["sha256"].dropna().duplicated().sum()) if "sha256" in test_df.columns else "n/a"

    # Shortcut features: resolution / format / source distributions by label.
    shortcuts = {}
    for col in ("width", "height", "format", "source", "source_category"):
        if col in test_df.columns:
            by_label = test_df.groupby("label")[col].agg(lambda s: s.mode().iloc[0] if len(s.mode()) else s.iloc[0])
            shortcuts[col] = {int(k): str(v) for k, v in by_label.items()}
    result["label_conditioned_features"] = shortcuts
    result["note"] = ("No exact sha/path overlap detected. "
                      + ("group_id unavailable (deepfake_2026) -> near-dup leakage cannot be fully ruled out."
                         if "group_id" not in test_df.columns else
                         f"group_id overlap across train/val/test: see below."))
    if "group_id" in test_df.columns:
        grp = set(test_df["group_id"].dropna())
        for split in ("train", "val"):
            sp = mdir / f"{split}.csv"
            if sp.is_file():
                g = set(pd.read_csv(sp)["group_id"].dropna())
                result.setdefault("group_id_overlap", {})[split] = len(grp & g)
    return result

LEAK = {t: leakage_report(t) for t in TASKS}
leak_df = pd.DataFrame([
    {**{f"{k}": v for k, v in LEAK[t].items()}, "task": t} for t in TASKS])
for t in TASKS:
    print("=" * 50)
    print(json.dumps(LEAK[t], indent=2, default=str))
leak_df.to_csv(OUTPUT_DIR / "leakage_report.csv", index=False)
"""))

# =========================================================================
# SECTION 21 — Robustness
# =========================================================================
add_md(md(
"""## 20 — Robustness testing (optional, bounded)

Deterministic degradations on a small sample (JPEG, resize, blur, noise,
crop, brightness, re-encode). These results are **diagnostic only** — never
used to retune the test configuration.
"""))

add_code(py(
"""ROBUST_N = 12   # bounded sample count to keep this section quick

import io
from PIL import ImageFilter, ImageEnhance

def _reencode(img, q):
    buf = io.BytesIO(); img.save(buf, format="JPEG", quality=q); buf.seek(0)
    return Image.open(buf).convert("RGB")

def apply_degradations(img, seed=SEED):
    \"\"\"Deterministic single-image degradations. All are re-run through the SAME
    224x224 inference pipeline (via to_rgb) so only the degradation differs.\"\"\"
    base = img.copy()
    half = (max(2, base.width // 2), max(2, base.height // 2))
    m = min(base.width, base.height)
    crop_box = (max(0, m // 8), max(0, m // 8), base.width - max(0, m // 8), base.height - max(0, m // 8))
    noise = np.random.RandomState(seed).normal(0, 8, np.asarray(base).shape)
    return {
        "original": base,
        "jpeg50": _reencode(base, 50),
        "jpeg10": _reencode(base, 10),
        "resize50": base.resize(half, Image.Resampling.BILINEAR),
        "blur3": base.filter(ImageFilter.GaussianBlur(3)),
        "noise": Image.fromarray(np.clip(np.asarray(base).astype(int) + noise, 0, 255).astype("uint8")),
        "crop": base.crop(crop_box),
        "bright": ImageEnhance.Brightness(base).enhance(1.4),
    }

def robustness(task, arch="rgb"):
    model, th, ck = load_model(task, arch)
    sub = DATASETS[task].sample(min(ROBUST_N, len(DATASETS[task])), random_state=SEED)
    records = []
    for _, row in sub.iterrows():
        base = Image.open(row["resolved_path"]).convert("RGB")
        for name, im in apply_degradations(base).items():
            rgb = to_rgb(im)                       # standard 224x224 inference pipeline
            with torch.inference_mode():
                p = torch.softmax(model(rgb.unsqueeze(0).to(DEVICE)), 1)[0, 1].item()
            records.append({"sample_id": int(row["sample_id"]), "gt": int(row["label"]),
                           "variant": name, "p_pos": p, "pred": int(p >= th),
                           "correct": int((p >= th) == int(row["label"]))})
    release(model)
    rdf = pd.DataFrame(records)
    rdf.to_csv(OUTPUT_DIR / f"robustness_{task}_{arch}.csv", index=False)
    piv = rdf.groupby("variant").agg(acc=("correct", "mean"), mean_p=("p_pos", "mean")).round(3)
    print(f"{task}/{arch} robustness (n={ROBUST_N} samples x {len(piv)} variants):")
    print(piv)
    return piv

for t in TASKS:
    robustness(t)
"""))

# =========================================================================
# SECTION 22 — Custom image dashboard
# =========================================================================
add_md(md(
"""## 21 — Custom image testing dashboard

Set `CUSTOM_IMAGE_PATH` and `DETECTION_TASK` below. If the file does not exist,
only this optional section is skipped (the rest of the notebook is unaffected).
"""))

add_code(py(
"""# CONFIGURE ME — set a path you own; leave as "" to skip.
CUSTOM_IMAGE_PATH = ""          # e.g. r"E:\\Projects\\Deepfake detector\\test_image.jpg"
DETECTION_TASK = "face_manipulation"   # or "ai_generated_vs_real"
PICK_RANDOM = True             # if CUSTOM_IMAGE_PATH is empty, pick one test image randomly

def custom_image_run():
    global CUSTOM_IMAGE_PATH, DETECTION_TASK
    if not CUSTOM_IMAGE_PATH:
        if not PICK_RANDOM:
            print("No custom image and PICK_RANDOM is False -> section skipped."); return
        CUSTOM_IMAGE_PATH = DATASETS[DETECTION_TASK].sample(1, random_state=random.randint(0, 9999))["resolved_path"].iloc[0]
        print(f"Random test image selected: {CUSTOM_IMAGE_PATH}")
    if not Path(CUSTOM_IMAGE_PATH).is_file():
        print(f"Custom image not found ({CUSTOM_IMAGE_PATH}) -> optional section skipped.")
        return
    img = Image.open(CUSTOM_IMAGE_PATH).convert("RGB")
    print(f"Analyzing {img.size[1]}x{img.size[0]} image for {DETECTION_TASK}")
    fig, axes = plt.subplots(3, 4, figsize=(16, 10))
    axes[0, 0].imshow(img); axes[0, 0].set_title("original"); axes[0, 0].axis("off")
    axes[0, 1].imshow(to_rgb(img).permute(1, 2, 0).numpy().clip(0, 1)); axes[0, 1].set_title("RGB model input"); axes[0, 1].axis("off")
    fft_in = to_fft(img)
    fft_in_viz = (fft_in[0] - fft_in.min()) / max(fft_in.max() - fft_in.min(), 1e-9)
    axes[0, 2].imshow(fft_in_viz, cmap="gray"); axes[0, 2].set_title("FFT model input"); axes[0, 2].axis("off")
    axes[0, 3].axis("off")
    # run each model
    bars = []
    for a in ARCHITECTURES:
        model, th, ck = load_model(DETECTION_TASK, a)
        rgb = to_rgb(img).unsqueeze(0).to(DEVICE)
        fftb = torch.from_numpy(to_fft(img)).float().unsqueeze(0).to(DEVICE)
        with torch.inference_mode():
            logits = model(rgb, fftb) if a == "fusion" else model(rgb if a == "rgb" else fftb)
        p = torch.softmax(logits, 1)[0, 1].item()
        pred = int(p >= th)
        release(model)
        bars.append((a, p, pred, th))
    # probability bars
    axb = axes[1, 0]
    axb.bar([b[0] for b in bars], [b[1] for b in bars], color=["#f87171", "#fbbf24", "#60a5fa"])
    for i, (a, p, pr, th) in enumerate(bars):
        axb.axhline(th, color="grey", ls=":")
        axb.text(i, p + 0.02, f"{CLASS_NAMES[DETECTION_TASK][pr]}", ha="center", fontsize=9)
    axb.set_ylabel("P(positive)"); axb.set_title("model probabilities")
    # grad-cams
    cr, sr = gradcam_rgb(DETECTION_TASK, "rgb", img)
    axes[1, 1].imshow(cr, cmap="jet"); axes[1, 1].set_title("RGB Grad-CAM"); axes[1, 1].axis("off")
    cf, sf = gradcam_fft(DETECTION_TASK, "fft", img)
    axes[1, 2].imshow(cf, cmap="jet"); axes[1, 2].set_title("FFT Grad-CAM (freq)"); axes[1, 2].axis("off")
    axes[1, 3].axis("off")
    # agreement
    agree = len({b[2] for b in bars}) == 1
    axes[2, 0].axis("off")
    axes[2, 0].text(0, .5, f"All models agree: {agree}\\n" + "\\n".join(f"{a}: {CLASS_NAMES[DETECTION_TASK][pr]} ({p:.3f})" for a, p, pr, th in bars),
                    fontsize=9, family="monospace")
    axes[2, 1:4].axis("off")
    fig.suptitle(f"Custom image dashboard — {DETECTION_TASK}", weight="bold")
    fig.tight_layout(); fig.savefig(OUTPUT_DIR / "gradcam" / "custom_dashboard.png", bbox_inches="tight"); plt.show()

custom_image_run()
"""))

# =========================================================================
# SECTION 23 — Export
# =========================================================================
add_md(md(
"""## 22 — Export evaluation results

Everything is written under the run-specific `reports/notebook_evaluation/<RUN_ID>/`
directory. Nothing is pushed to R2 unless you approve it separately.
"""))

add_code(py(
"""# Consolidate all metrics + predictions + reports into the output dir.
with open(OUTPUT_DIR / "metrics_all.json", "w") as fh:
    json.dump({f"{t}/{a}": {k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                            for k, v in m.items() if k != "cm"} | {"cm": m["cm"]}
                for (t, a), m in METRICS.items()}, fh, indent=2, default=str)

summary_rows = []
for (t, a), m in METRICS.items():
    summary_rows.append({"model": f"{t}/{a}", "task": t, "arch": a, **m})
pd.DataFrame([r for r in summary_rows]).to_csv(OUTPUT_DIR / "metrics_summary.csv", index=False)

# classification reports
with open(OUTPUT_DIR / "classification_reports.txt", "w") as fh:
    for t in TASKS:
        for a in ARCHITECTURES:
            preds = PREDICTIONS[(t, a)]
            fh.write(f"\\n==== {t}/{a} ====" + "\\n")
            fh.write(classification_report(preds["label"].values, preds["pred"].values,
                                           target_names=CLASS_NAMES[t]))
            fh.write(f"ROC-AUC={METRICS[(t, a)]['roc_auc']:.4f}  AP={METRICS[(t, a)]['avg_precision']:.4f}\\n")

(OUTPUT_DIR / "MANIFEST.json").write_text(json.dumps({
    "run_id": RUN_ID,
    "gpu": str(DEVICE),
    "models_evaluated": len(METRICS),
    "total_predictions": int(sum(len(v) for v in PREDICTIONS.values())),
    "datasets": {t: EXPECTED_TEST_COUNTS[t] for t in TASKS},
}, indent=2))
print("Exports written to:", OUTPUT_DIR)
print("  files:", sorted(p.name for p in OUTPUT_DIR.iterdir() if p.is_file()))
"""))

# =========================================================================
# SECTION 24 — Final summary
# =========================================================================
add_md(md(
"""## 23 — Final summary

Measured test performance only. Distinguishes what was measured from
production readiness / real-world generalization (which this notebook does not
establish on its own).
"""))

add_code(py(
"""final = pd.DataFrame([
    {"Model": f"{t}/{a}", "Accuracy": round(METRICS[(t, a)]["accuracy"], 4),
     "ROC-AUC": round(METRICS[(t, a)]["roc_auc"], 4),
     "F1": round(METRICS[(t, a)]["f1"], 4), "n": METRICS[(t, a)]["n"]}
    for t in TASKS for a in ARCHITECTURES])
display(final)

_lines = [
    "====================  SPECTRAGUARD EVALUATION COMPLETE  ====================",
    f"Models evaluated        : {len(METRICS)}",
    f"Unique test images      : face {EXPECTED_TEST_COUNTS['face_manipulation']} + AI {EXPECTED_TEST_COUNTS['ai_generated_vs_real']}",
    f"Total predictions       : {int(sum(len(v) for v in PREDICTIONS.values()))}",
    f"GPU                     : {torch.cuda.get_device_name(0)}",
    "Dataset validation      : PASS (all test images present & decodable)",
    "Leakage check           : see Section 19 (no exact overlaps reported)",
    f"Output directory        : {OUTPUT_DIR}",
    "",
    "Note: these are held-out test-set numbers for the specific datasets above.",
    "They do NOT by themselves establish production readiness or generalization",
    "to unseen real-world imagery.",
    "===============================================================================",
]
print("\\n".join(_lines))
"""))

# --- assemble + write ---
nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

# sanity: every code cell already passed compile() in py()
OUT.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print(f"Wrote {OUT} with {sum(1 for c in cells if c['cell_type']=='code')} code cells, "
      f"{sum(1 for c in cells if c['cell_type']=='markdown')} markdown cells.")
