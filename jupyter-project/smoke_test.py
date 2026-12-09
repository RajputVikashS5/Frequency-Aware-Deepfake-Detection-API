"""Fast smoke test mimicking the notebook's critical path (no full eval)."""
from __future__ import annotations
import sys, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
ROOT.chdir() if hasattr(ROOT, "chdir") else None
import os; os.chdir(ROOT)

import numpy as np, pandas as pd, torch
from PIL import Image

from backend.training.rgb_baseline import build_model
from backend.training.fft_baseline import build_fft_model
from backend.training.fusion_baseline import RGBFFTFusionModel
from backend.app.preprocessing import preprocess_rgb
from backend.app.frequency import preprocess_fft
from backend.training.checkpoint_io import load_checkpoint, checkpoint_metadata

DEVICE = torch.device("cuda:0")
assert torch.cuda.is_available()
assert torch.cuda.device_count() > 0
print("GPU:", torch.cuda.get_device_name(0), "| PyTorch", torch.__version__, "| CUDA", torch.version.cuda)

CHECKPOINTS = {
    "face_manipulation": {
        "rgb": ROOT / "experiments/kaggle-2026/deepfake-2026/rgb/deepfake_2026-rgb-resnet18-best.pt",
        "fft": ROOT / "experiments/kaggle-2026/deepfake-2026/fft/deepfake_2026-fft-resnet18-best.pt",
        "fusion": ROOT / "experiments/kaggle-2026/deepfake-2026/fusion/deepfake_2026-fusion-resnet18-best.pt",
    },
    "ai_generated_vs_real": {
        "rgb": ROOT / "experiments/kaggle-2026/ai-generated-kaggle/rgb-full/ai_vs_human-rgb-resnet18-best.pt",
        "fft": ROOT / "experiments/kaggle-2026/ai-generated-kaggle/fft-full/ai_vs_human-fft-resnet18-best.pt",
        "fusion": ROOT / "experiments/kaggle-2026/ai-generated-kaggle/fusion-full/ai_vs_human-fusion-resnet18-best.pt",
    },
}
MANIFESTS = {
    "face_manipulation": ROOT / "external_datasets/_staging/kaggle/deepfake_2026/v1/manifests/test.csv",
    "ai_generated_vs_real": ROOT / "experiments/kaggle-2026/ai-generated-kaggle/_full/manifest/test.csv",
}
EXPECT = {"face_manipulation": 1103, "ai_generated_vs_real": 1000}

def resolve(raw, task, mdir):
    p = Path(str(raw))
    cands = [mdir / p, ROOT / p] if task == "face_manipulation" else [ROOT / p, mdir / p]
    ex = [c.resolve() for c in cands if c.is_file()]
    assert len(ex) == 1, f"ambiguous/missing {raw}: {ex}"
    return str(ex[0])

# 1) dataset-specific manifest validation
for task, mpath in MANIFESTS.items():
    df = pd.read_csv(mpath)
    mdir = mpath.parent
    assert {"path", "label"} <= set(df.columns)
    assert len(df) == EXPECT[task], f"{task}: {len(df)} != {EXPECT[task]}"
    df["label"] = pd.to_numeric(df["label"]).astype(int)
    assert set(df["label"].unique()) == {0, 1}
    # provenance
    if "split" in df.columns:
        assert set(df["split"].str.lower()) == {"test"}, "split not test"
    else:
        assert mpath.name == "test.csv"
        for col in ("role", "official_split"):
            if col in df.columns:
                assert set(df[col].astype(str).str.lower()) == {"test"}
    # resolve 3 sample images
    for raw in df["path"].head(3):
        rp = resolve(raw, task, mdir)
        with Image.open(rp) as im:
            im.verify()
    print(f"[manifest] {task}: {len(df)} rows, label counts {dict(df['label'].value_counts())}, "
          f"provenance={'split col' if 'split' in df.columns else 'filename/role/official_split'}, 3 images resolved+verified")

# 2) strict model load + one-batch forward for all 6
for task, archs in CHECKPOINTS.items():
    for arch, cpath in archs.items():
        ck = load_checkpoint(cpath)
        meta = checkpoint_metadata(ck)
        assert meta.get("task") == task, f"task mismatch {meta.get('task')}"
        if arch == "rgb":
            m = build_model("resnet18", pretrained=False)
        elif arch == "fft":
            m = build_fft_model(pretrained=False)[0]
        else:
            m = RGBFFTFusionModel(pretrained=False)
        m.load_state_dict(ck["model_state"], strict=True)
        m = m.to(DEVICE).eval()
        img = Image.open(resolve(MANIFESTS[task].parent and pd.read_csv(MANIFESTS[task], nrows=1)["path"].iloc[0], task, MANIFESTS[task].parent)).convert("RGB")
        rgb = preprocess_rgb(img, target_size=(224, 224)).unsqueeze(0).to(DEVICE).float()
        fft = torch.from_numpy(preprocess_fft(img, target_size=(224, 224))).float().unsqueeze(0).to(DEVICE)
        with torch.inference_mode():
            out = m(rgb, fft) if arch == "fusion" else m(rgb if arch == "rgb" else fft)
        assert out.shape == (1, 2), f"{arch} out {out.shape}"
        del m; torch.cuda.empty_cache()
    print(f"[models] {task}: all 3 architectures strict-load + forward OK")

print("\nSMOKE TEST PASSED - all 6 checkpoints load strictly and forward on GPU.")
