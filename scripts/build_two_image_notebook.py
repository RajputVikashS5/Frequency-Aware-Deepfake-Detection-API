#!/usr/bin/env python3
"""Build SpectraGuard_TwoImage_Test.ipynb — a clean, executable notebook that runs
the SpectraGuard checkpoints on two desktop images under BOTH detection tasks
(face_manipulation and ai_generated_vs_real) and renders the forensic results.

Regenerate after editing:  python scripts/build_two_image_notebook.py
"""
import json
from pathlib import Path

ROOT = Path(r"E:\Projects\Deepfake detector")
OUT = ROOT / "jupyter-project" / "SpectraGuard_TwoImage_Test.ipynb"
IMG_DIR = r"C:\Users\Dell\Desktop\deepfake test"
IMAGE_A = "360_F_404843510_CVgjxWxhW2ipkOM8Vuk5IQEnc1Q54by6.jpg"   # suspected real
IMAGE_B = "Gemini_Generated_Image_450a1c450a1c450a.png"            # suspected AI


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}


def code(src):
    return {"cell_type": "code", "execution_count": None,
            "metadata": {}, "outputs": [], "source": src.splitlines(keepends=True)}


cells = [
    md(
"""# SpectraGuard — Two-Image Forensic Test

Runs the SpectraGuard ResNet-18 checkpoints on two images from your desktop
folder and renders the results, styled like the frontend results page.

Each image is analyzed under **both** detection tasks:

| Task | Positive class | What it detects |
|------|----------------|-----------------|
| `face_manipulation` | FAKE | Swapped / reenacted / photo-manipulated **human faces** |
| `ai_generated_vs_real` | AI_GENERATED | Synthetic images (diffusion-model output) vs real captures |

- Images: two files in `C:\\Users\\Dell\\Desktop\\deepfake test`
- Uses the real checkpoints from `experiments/kaggle-2026`. **No retraining.**

Select the CUDA-enabled kernel (the project `.venv`) and use
**Kernel → Restart and Run All**."""
),
    code(
"""import sys, gc, json, warnings
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
from PIL import Image
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from IPython.display import display
import torch

%matplotlib inline

sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 110
warnings.filterwarnings("ignore")
torch.manual_seed(42)

print("torch", torch.__version__, "| CUDA available:", torch.cuda.is_available())
"""),
    code(
"""PROJECT_ROOT = Path(r"E:\\Projects\\Deepfake detector").resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.training.rgb_baseline import build_model
from backend.training.fft_baseline import build_fft_model
from backend.training.fusion_baseline import RGBFFTFusionModel
from backend.app.preprocessing import preprocess_rgb
from backend.app.frequency import preprocess_fft
from backend.training.checkpoint_io import load_checkpoint, checkpoint_metadata

print("repository builders + safe checkpoint loader imported")
"""),
    code(
"""DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
assert DEVICE.type == "cuda", "Use the CUDA-enabled kernel (.venv) for this notebook."

IMAGE_SIZE = 224
EXP = PROJECT_ROOT / "experiments" / "kaggle-2026"
TASKS = {
    "face_manipulation": {
        "cls": ["REAL", "FAKE"],
        "pos": "FAKE",
        "ck": {
            "rgb":    EXP / "deepfake-2026/rgb/deepfake_2026-rgb-resnet18-best.pt",
            "fft":    EXP / "deepfake-2026/fft/deepfake_2026-fft-resnet18-best.pt",
            "fusion": EXP / "deepfake-2026/fusion/deepfake_2026-fusion-resnet18-best.pt",
        },
    },
    "ai_generated_vs_real": {
        "cls": ["REAL", "AI_GENERATED"],
        "pos": "AI_GENERATED",
        "ck": {
            "rgb":    EXP / "ai-generated-kaggle/rgb-full/ai_vs_human-rgb-resnet18-best.pt",
            "fft":    EXP / "ai-generated-kaggle/fft-full/ai_vs_human-fft-resnet18-best.pt",
            "fusion": EXP / "ai-generated-kaggle/fusion-full/ai_vs_human-fusion-resnet18-best.pt",
        },
    },
}
for t, spec in TASKS.items():
    for p in spec["ck"].values():
        assert p.is_file(), f"missing checkpoint: {p}"

print("device:", DEVICE, "|", torch.cuda.get_device_name(0))
"""),
    code(
"""def build(arch):
    if arch == "rgb":
        return build_model("resnet18", pretrained=False)
    if arch == "fft":
        m, _ = build_fft_model(pretrained=False)
        return m
    if arch == "fusion":
        return RGBFFTFusionModel(pretrained=False)
    raise ValueError(arch)

def to_rgb(img):
    return preprocess_rgb(img, target_size=(IMAGE_SIZE, IMAGE_SIZE)).float()

def to_fft(img):
    return preprocess_fft(img, target_size=(IMAGE_SIZE, IMAGE_SIZE), normalization="minmax")

def analyze(path, task):
    \"\"\"Run all three models of `task` on one image; return a result dict.\"\"\"
    spec = TASKS[task]
    cls = spec["cls"]
    img = Image.open(path).convert("RGB")
    rgb_t = to_rgb(img).unsqueeze(0).to(DEVICE)
    fft_t = torch.from_numpy(to_fft(img)).float().unsqueeze(0).to(DEVICE)
    rows = []
    for arch in ["rgb", "fft", "fusion"]:
        model = build(arch)
        ck = load_checkpoint(spec["ck"][arch])
        model.load_state_dict(ck["model_state"], strict=True)
        model = model.to(DEVICE).eval()
        th = float(ck.get("config", {}).get("threshold", 0.5))
        with torch.inference_mode():
            out = model(rgb_t, fft_t) if arch == "fusion" else (
                model(rgb_t) if arch == "rgb" else model(fft_t))
        p = torch.softmax(out, 1)[0].cpu().numpy()
        p_pos, p_real = float(p[1]), float(p[0])
        rows.append(dict(arch=arch.upper(), p_pos=p_pos, p_real=p_real,
                         verdict=cls[int(p_pos >= th)], conf=max(p_pos, p_real), th=th))
        del model
        gc.collect()
        torch.cuda.empty_cache()
    votes = [r["verdict"] for r in rows]
    return dict(task=task, img=img, path=str(path), models=rows,
                consensus=rows[2]["verdict"], agree=len(set(votes)) == 1)

def fft_logmag(img):
    g = np.asarray(img.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
                  .convert("L"), dtype=np.float32) / 255.0
    return np.abs(np.fft.fftshift(np.fft.fft2(g)))

def radial_profile(mag, bins=64):
    n = mag.shape[0]
    y, x = np.mgrid[0:n, 0:n]
    r = np.round(np.sqrt((x - n // 2) ** 2 + (y - n // 2) ** 2)).astype(int).ravel()
    w = np.log1p(mag).ravel()
    s = np.bincount(r, weights=w, minlength=bins)
    c = np.bincount(r, minlength=bins).astype(float)
    c[c == 0] = 1.0
    return s / c

def channel_stats(img):
    a = np.asarray(img.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE))).astype(np.float32)
    grey = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    return dict(brightness=round(float(grey.mean()), 1), contrast=round(float(grey.std()), 1))

print("helper functions ready")
"""),
    code(
"""COLORS = ["#ff6b6b", "#ffd93d", "#00d4aa"]

def show_report(res):
    \"\"\"Render a six-panel forensic figure for one image + task result.\"\"\"
    img = res["img"]
    pos = TASKS[res["task"]]["pos"]
    fig = plt.figure(figsize=(16, 8))
    gs = gridspec.GridSpec(2, 3, hspace=0.4, wspace=0.35)

    ax0 = fig.add_subplot(gs[0, 0])
    ax0.imshow(img); ax0.axis("off")
    ax0.set_title(f"Source — {Path(res['path']).name}", fontweight="bold")

    ax1 = fig.add_subplot(gs[0, 1])
    names = [m["arch"] for m in res["models"]]
    ppos = [m["p_pos"] for m in res["models"]]
    ax1.bar(names, ppos, color=COLORS)
    ax1.axhline(0.5, color="k", ls="--", alpha=0.4)
    for i, v in enumerate(ppos):
        ax1.text(i, v + 0.02, f"{v*100:.1f}%", ha="center", fontsize=9)
    ax1.set_ylim(0, 1.06); ax1.set_ylabel(f"P({pos})")
    ax1.set_title(f"P({pos}) per model — {res['task']}", fontweight="bold")

    mag = fft_logmag(img)
    ax2 = fig.add_subplot(gs[0, 2])
    ax2.imshow(np.log1p(mag), cmap="inferno", origin="lower"); ax2.axis("off")
    ax2.set_title("2D FFT log-magnitude", fontweight="bold")

    ax3 = fig.add_subplot(gs[1, 0])
    a = np.asarray(img.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE)))
    for ch, col in enumerate(["#ff6b6b", "#4ade80", "#60a5fa"]):
        ax3.hist(a[..., ch].ravel(), bins=64, color=col, alpha=0.5, label="RGB"[ch])
    ax3.legend(fontsize=8); ax3.set_title("RGB channel histogram", fontweight="bold")

    prof = radial_profile(mag)
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.plot(prof, color="#00d4aa"); ax4.fill_between(prof, prof, color="#00d4aa", alpha=0.12)
    ax4.set_xlabel("radius (0 = DC)"); ax4.set_title("Radial spectral energy", fontweight="bold")

    st = channel_stats(img)
    ax5 = fig.add_subplot(gs[1, 2]); ax5.axis("off")
    txt = (f"CONSENSUS ({res['task']}): {res['consensus']}\\n"
           f"{'All models agree' if res['agree'] else 'Models disagree'}\\n\\n"
           + "\\n".join(f"{m['arch']}: {m['verdict']}  P({pos})={m['p_pos']*100:.1f}%"
                        for m in res["models"])
           + f"\\n\\nbrightness={st['brightness']}   contrast={st['contrast']}")
    ax5.text(0.08, 0.9, txt, va="top", family="monospace", fontsize=10,
             bbox=dict(boxstyle="round", facecolor="white", edgecolor="#ccc"))
    ax5.set_title("Verdict & diagnostics", fontweight="bold")

    plt.show()

def show_ai_comparison(ai_results):
    \"\"\"Compact grouped-bar figure: P(AI_GENERATED) per model, both images.\"\"\"
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(ai_results))
    w = 0.24
    for i, arch in enumerate(["RGB", "FFT", "FUSION"]):
        vals = [r["models"][i]["p_pos"] for r in ai_results]
        ax.bar(x + i * (w - 0.03), vals, width=w, label=arch, color=COLORS[i])
    ax.axhline(0.5, color="k", ls="--", alpha=0.4)
    for j, r in enumerate(ai_results):
        ax.text(j + w, 0.98, f"consensus: {r['consensus']}", transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=9, fontweight="bold")
    ax.set_xticks(x + w)
    ax.set_xticklabels([Path(r["path"]).name for r in ai_results], rotation=12, fontsize=9)
    ax.set_ylim(0, 1.06); ax.set_ylabel("P(AI_GENERATED)")
    ax.set_title("AI-generation confidence — ai_generated_vs_real task", fontweight="bold")
    ax.legend()
    plt.show()
"""),
    md("## The two test images\n\nLoaded from `C:\\Users\\Dell\\Desktop\\deepfake test`."),
    code(
"""IMG_DIR = Path(r"C:\\Users\\Dell\\Desktop\\deepfake test")
TEST_IMAGES = [
    IMG_DIR / "360_F_404843510_CVgjxWxhW2ipkOM8Vuk5IQEnc1Q54by6.jpg",   # suspected REAL
    IMG_DIR / "Gemini_Generated_Image_450a1c450a1c450a.png",            # suspected AI
]
for p in TEST_IMAGES:
    assert p.is_file(), f"missing image: {p}"
    with Image.open(p) as im:
        im.verify()
        print(f"{p.name:55s} {im.size} {im.format}")
print("both images present and decodable")
"""),
    code(
"""# Face-manipulation task: rich six-panel figure per image.
face_results = []
for p in TEST_IMAGES:
    print("=" * 60)
    r = analyze(p, "face_manipulation")
    face_results.append(r)
    for m in r["models"]:
        print(f"   {m['arch']:7s} -> {m['verdict']:5s}  P(FAKE)={m['p_pos']:.4f}")
    print(f"   CONSENSUS: {r['consensus']}  (all agree: {r['agree']})")
    show_report(r)
"""),
    code(
"""# AI-generation task: one compact comparison figure.
ai_results = []
for p in TEST_IMAGES:
    r = analyze(p, "ai_generated_vs_real")
    ai_results.append(r)
    for m in r["models"]:
        print(f"   {p.name[:12]:12s} {m['arch']:7s} -> {m['verdict']:14s} P(AI)={m['p_pos']:.4f}")
    print(f"   CONSENSUS: {r['consensus']}  (all agree: {r['agree']})")
show_ai_comparison(ai_results)
"""),
    code(
"""rows = []
for r in face_results:
    rows.append({"image": Path(r["path"]).name, "task": "face_manipulation",
                 **{f"{m['arch']} P(pos)": round(m["p_pos"], 4) for m in r["models"]},
                 "consensus": r["consensus"], "all_agree": r["agree"]})
for r in ai_results:
    rows.append({"image": Path(r["path"]).name, "task": "ai_generated_vs_real",
                 **{f"{m['arch']} P(pos)": round(m["p_pos"], 4) for m in r["models"]},
                 "consensus": r["consensus"], "all_agree": r["agree"]})
display(pd.DataFrame(rows))

out = PROJECT_ROOT / "reports" / "two_image_test" / datetime.now().strftime("%Y%m%d_%H%M%S")
out.mkdir(parents=True, exist_ok=True)
payload = [{k: v for k, v in r.items() if k != "img"} for r in face_results + ai_results]
(out / "results.json").write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
print("exported ->", out / "results.json")
"""),
    md(
"""## Metrics reference & test-set results matrix

The two desktop images above are an **unlabeled spot-check**, so classification
metrics are only well-defined on the **labeled held-out test splits** (face:
1,103 / AI: 1,000 images). This section shows the reference definitions, then
the measured value of every metric for all six model configurations.
"""),
    code(
"""from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    balanced_accuracy_score, roc_auc_score, average_precision_score,
    matthews_corrcoef, log_loss, cohen_kappa_score)

REF = pd.DataFrame({
    "Metric": ["Accuracy", "Precision", "Recall (Sensitivity)", "Specificity", "F1-Score",
               "False Positive Rate", "False Negative Rate", "Balanced Accuracy", "ROC-AUC",
               "PR-AUC", "MCC", "Log Loss", "Brier Score", "Cohen's Kappa"],
    "Formula": ["(TP + TN) / Total", "TP / (TP + FP)", "TP / (TP + FN)", "TN / (TN + FP)",
                "2 \\u00d7 P \\u00d7 R / (P + R)", "FP / (FP + TN)", "FN / (FN + TP)",
                "(Sensitivity + Specificity) / 2", "Area under ROC curve",
                "Area under precision-recall curve", "Matthews correlation coefficient",
                "Cross-entropy loss", "Mean squared probability error", "Chance-adjusted agreement"],
    "Ideal": [1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 0, 0, 1],
})
display(REF)
"""),
    code(
"""def load_test_split(task):
    if task == "face_manipulation":
        m = PROJECT_ROOT / "external_datasets/_staging/kaggle/deepfake_2026/v1/manifests/test.csv"
    else:
        m = PROJECT_ROOT / "experiments/kaggle-2026/ai-generated-kaggle/_full/manifest/test.csv"
    mdir = m.parent
    df = pd.read_csv(m)
    def resolve(raw):
        p = Path(str(raw))
        for c in ([p] if p.is_absolute() else [mdir / p, PROJECT_ROOT / p]):
            if c.is_file():
                return c.resolve()
        raise FileNotFoundError(raw)
    df["resolved"] = [resolve(x) for x in df["path"]]
    df["label"] = pd.to_numeric(df["label"]).astype(int)
    return df.reset_index(drop=True)

def precompute(ds):
    rgb_all, fft_all = [], []
    for res in ds["resolved"]:
        im = Image.open(res).convert("RGB")
        rgb_all.append(to_rgb(im).numpy())
        fft_all.append(to_fft(im))
    return np.stack(rgb_all), np.stack(fft_all)

def compute_metrics(y, p, th):
    pred = (p >= th).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    n = len(y)
    acc = (tp + tn) / n
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    fnr = fn / (fn + tp) if (fn + tp) else 0.0
    P2 = np.column_stack([1 - p, p])
    return {
        "Accuracy": acc, "Precision": prec, "Recall (Sensitivity)": rec, "Specificity": spec,
        "F1-Score": f1, "False Positive Rate": fpr, "False Negative Rate": fnr,
        "Balanced Accuracy": (rec + spec) / 2, "ROC-AUC": roc_auc_score(y, p),
        "PR-AUC": average_precision_score(y, p), "MCC": matthews_corrcoef(y, pred),
        "Log Loss": log_loss(y, P2, labels=[0, 1]), "Brier Score": float(np.mean((p - y) ** 2)),
        "Cohen's Kappa": cohen_kappa_score(y, pred), "n": n,
    }

records = []
for task in TASKS:
    spec = TASKS[task]
    ds = load_test_split(task)
    y = ds["label"].values
    print(f"{task}: {len(ds)} test images  (real {int((y == 0).sum())} / pos {int((y == 1).sum())})")
    rgb_all, fft_all = precompute(ds)
    for arch in ["rgb", "fft", "fusion"]:
        model = build(arch)
        ck = load_checkpoint(spec["ck"][arch])
        model.load_state_dict(ck["model_state"], strict=True)
        model = model.to(DEVICE).eval()
        th = float(ck.get("config", {}).get("threshold", 0.5))
        ppos = []
        B = 16
        with torch.inference_mode():
            for i in range(0, len(ds), B):
                rb = torch.from_numpy(rgb_all[i:i + B]).to(DEVICE)
                fb = torch.from_numpy(fft_all[i:i + B]).to(DEVICE)
                logits = model(rb, fb) if arch == "fusion" else (model(rb) if arch == "rgb" else model(fb))
                ppos.extend(torch.softmax(logits, 1)[:, 1].cpu().numpy())
        ppos = np.array(ppos)
        rec = compute_metrics(y, ppos, th)
        kap = rec["Cohen's Kappa"]
        print(f"   {arch:6s} acc={rec['Accuracy']:.4f}  roc_auc={rec['ROC-AUC']:.4f}  "
              f"brier={rec['Brier Score']:.4f}  kappa={kap:.4f}")
        rec["Model"] = f"{task}/{arch}"
        records.append(rec)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    del rgb_all, fft_all
    gc.collect()
    torch.cuda.empty_cache()

METRIC_COLS = ["Accuracy", "Precision", "Recall (Sensitivity)", "Specificity", "F1-Score",
               "False Positive Rate", "False Negative Rate", "Balanced Accuracy", "ROC-AUC",
               "PR-AUC", "MCC", "Log Loss", "Brier Score", "Cohen's Kappa", "n"]
RM = pd.DataFrame(records).set_index("Model")[METRIC_COLS]
RM_display = RM.copy()
for c in RM_display.columns:
    RM_display[c] = RM_display[c].map(lambda x: int(x) if c == "n" else round(float(x), 4))
display(RM_display)

(out / "metrics_matrix.csv").write_text(RM.to_csv(), encoding="utf-8")
print("metrics matrix ->", out / "metrics_matrix.csv")
"""),
    md(
"""## Interpretation

- The **face_manipulation** task answers "is this a manipulated/swapped human
  face?" An AI-generated scene with no manipulated face can still read as REAL
  here.
- The **ai_generated_vs_real** task answers "is this a synthetic image?" The
  FFT branch is weaker on this task (lower P(AI)), which is why the fusion and
  RGB branches carry most of the signal.
- Spectral curves, the FFT magnitude and channel statistics are **diagnostic
  only**; a high-frequency signature alone is not proof of synthetic generation.
  Cross-check any verdict against spatial evidence before acting on it.
"""),
]

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    },
    "nbformat": 4,
    "nbformat_minor": 4,
}
OUT.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", OUT)
