#!/usr/bin/env python3
"""
Run two test images through the SpectraGuard face_manipulation models
(RGB / FFT / Fusion ResNet-18) and emit a self-contained graphical HTML
report styled like the frontend ResultsPage, plus PNG charts.

Usage:
    python run_image_test.py \
        --image1 <path> --image2 <path> [--task face_manipulation|ai_generated_vs_real]

Defaults analyze the held-out test split's first REAL and first FAKE face.
Everything is written under reports/image_test/<run_id>/.
"""
import argparse
import base64
import gc
import io
import json
import sys
import warnings
from datetime import datetime
from pathlib import Path

warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import torch

plt.rcParams['figure.dpi'] = 110


def find_project_root() -> Path:
    cwd = Path.cwd()
    for p in [cwd] + list(cwd.parents):
        if (p / '.git').exists() or (p / 'experiments').is_dir():
            return p
    return Path(r'E:\Projects\Deepfake detector')


# ---------------------------------------------------------------------------
# Model plumbing (reuses the repository's builders + safe loader)
# ---------------------------------------------------------------------------
def make_model_factory(project_root: Path):
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    from backend.training.rgb_baseline import build_model
    from backend.training.fft_baseline import build_fft_model
    from backend.training.fusion_baseline import RGBFFTFusionModel
    from backend.app.preprocessing import preprocess_rgb
    from backend.app.frequency import preprocess_fft
    from backend.training.checkpoint_io import load_checkpoint, checkpoint_metadata

    def build(arch):
        if arch == 'rgb':
            return build_model('resnet18', pretrained=False)
        if arch == 'fft':
            m, _ = build_fft_model(pretrained=False)
            return m
        if arch == 'fusion':
            return RGBFFTFusionModel(pretrained=False)
        raise ValueError(arch)

    return build, preprocess_rgb, preprocess_fft, load_checkpoint, checkpoint_metadata


def checkpoint_paths(project_root: Path):
    exp = project_root / 'experiments' / 'kaggle-2026'
    return {
        'face_manipulation': {
            'rgb': exp / 'deepfake-2026/rgb/deepfake_2026-rgb-resnet18-best.pt',
            'fft': exp / 'deepfake-2026/fft/deepfake_2026-fft-resnet18-best.pt',
            'fusion': exp / 'deepfake-2026/fusion/deepfake_2026-fusion-resnet18-best.pt',
        },
        'ai_generated_vs_real': {
            'rgb': exp / 'ai-generated-kaggle/rgb-full/ai_vs_human-rgb-resnet18-best.pt',
            'fft': exp / 'ai-generated-kaggle/fft-full/ai_vs_human-fft-resnet18-best.pt',
            'fusion': exp / 'ai-generated-kaggle/fusion-full/ai_vs_human-fusion-resnet18-best.pt',
        },
    }


def default_test_image_pair(project_root: Path, task: str):
    """Return (real_path, fake_path) from the test manifest for a task."""
    if task == 'face_manipulation':
        m = project_root / 'external_datasets/_staging/kaggle/deepfake_2026/v1/manifests/test.csv'
    else:
        m = project_root / 'experiments/kaggle-2026/ai-generated-kaggle/_full/manifest/test.csv'
    df = pd.read_csv(m)
    mdir = m.parent

    def resolve(row):
        p = Path(row['path'])
        for c in ([p] if p.is_absolute() else [mdir / p, project_root / p]):
            if c.is_file():
                return c.resolve()
        raise FileNotFoundError(row['path'])

    real = resolve(df[df['label'] == 0].iloc[0])
    fake = resolve(df[df['label'] == 1].iloc[0])
    return real, fake


# ---------------------------------------------------------------------------
# Forensic visualizations (CPU, no VRAM pressure)
# ---------------------------------------------------------------------------
def fft_magnitude(img: Image.Image, size: int = 224) -> np.ndarray:
    grey = np.asarray(
        img.convert('RGB').resize((size, size), Image.BILINEAR).convert('L'),
        dtype=np.float32) / 255.0
    spec = np.fft.fftshift(np.fft.fft2(grey))
    return np.abs(spec)


def radial_energy_profile(mag: np.ndarray, bins: int = 64) -> np.ndarray:
    n = mag.shape[0]
    cy = cx = n // 2
    y, x = np.mgrid[0:n, 0:n]
    r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
    r = np.round(r).astype(int).ravel()
    w = np.log1p(mag).ravel()
    s = np.bincount(r, weights=w, minlength=bins)
    c = np.bincount(r, minlength=bins).astype(float)
    c[c == 0] = 1.0
    return (s / c)[:bins]


def rgb_hist_b64(img: Image.Image) -> str:
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    arr = np.asarray(img.convert('RGB').resize((224, 224)))
    for ch, col in enumerate(['#ff6b6b', '#4ade80', '#60a5fa']):
        ax.hist(arr[..., ch].ravel(), bins=64, color=col, alpha=0.5, label='RGB'[ch])
    ax.set_title('RGB channel histogram', fontsize=10, fontweight='bold')
    ax.set_facecolor('#12161c')
    for s in ax.spines.values():
        s.set_edgecolor('#2f3b47')
    ax.tick_params(colors='#8899a6')
    ax.set_xlabel('pixel value', color='#8899a6', fontsize=8)
    ax.legend(fontsize=7)
    buf = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buf, format='png', facecolor='#12161c')
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def spectrum_b64(img: Image.Image) -> str:
    mag = fft_magnitude(img)
    fig, ax = plt.subplots(figsize=(4, 4))
    im = ax.imshow(np.log1p(mag), cmap='inferno', origin='lower')
    ax.set_title('2D FFT log-magnitude', fontsize=10, fontweight='bold')
    ax.set_axis_off()
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    buf = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buf, format='png', facecolor='#12161c')
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def channel_stats(img: Image.Image) -> dict:
    arr = np.asarray(img.convert('RGB').resize((224, 224))).astype(np.float32)
    grey = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    return {
        'brightness': round(float(grey.mean()), 2),
        'contrast': round(float(grey.std()), 2),
        'channels': [round(float(arr[..., c].mean()), 2) for c in range(3)],
    }


# ---------------------------------------------------------------------------
def svg_radial_curve(profile: np.ndarray, color='#00d4aa', height=180, width=520) -> str:
    """Inline SVG line chart of the radial spectral energy profile."""
    prof = profile / (profile.max() + 1e-9)
    pad = 8
    n = len(prof)
    pts = []
    for i, v in enumerate(prof):
        x = pad + i / (n - 1) * (width - 2 * pad)
        y = height - pad - v * (height - 2 * pad)
        pts.append(f'{x:.1f},{y:.1f}')
    line = ' '.join(pts)
    area = f'{pad},{height - pad} ' + line + f' {width - pad},{height - pad}'
    return f'''<svg viewBox="0 0 {width} {height}" style="width:100%;height:auto;background:#12161c;border-radius:8px">
      <polygon points="{area}" fill="{color}" fill-opacity="0.12"/>
      <polyline points="{line}" fill="none" stroke="{color}" stroke-width="2"/>
      <line x1="{pad}" y1="{height - pad}" x2="{width - pad}" y2="{height - pad}" stroke="#2f3b47" stroke-width="1"/>
      <text x="{pad}" y="{height - 4}" fill="#8899a6" font-size="9">radius 0 (DC)</text>
      <text x="{width - pad}" y="{height - 4}" fill="#8899a6" font-size="9" text-anchor="end">high freq</text>
    </svg>'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--image1', type=Path, default=None)
    ap.add_argument('--image2', type=Path, default=None)
    ap.add_argument('--task', default='face_manipulation',
                    choices=['face_manipulation', 'ai_generated_vs_real'])
    ap.add_argument('--no-default-images', action='store_true')
    args = ap.parse_args()

    project_root = find_project_root()
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    build, preprocess_rgb, preprocess_fft, load_checkpoint, _ = make_model_factory(project_root)
    paths = checkpoint_paths(project_root)[args.task]
    class_names = {
        'face_manipulation': ['REAL', 'FAKE'],
        'ai_generated_vs_real': ['REAL', 'AI_GENERATED'],
    }[args.task]

    if args.image1 is None or args.image2 is None:
        real_p, fake_p = default_test_image_pair(project_root, args.task)
        args.image1 = args.image1 or real_p
        args.image2 = args.image2 or fake_p
    print(f'Image 1: {args.image1.name}')
    print(f'Image 2: {args.image2.name}')

    imgs = [args.image1, args.image2]
    all_results = []

    # Preload all three models once, run inference, then release (VRAM-friendly).
    for ipath in imgs:
        img = Image.open(ipath).convert('RGB')
        rgb_t = preprocess_rgb(img, target_size=(224, 224)).float().unsqueeze(0).to(device)
        fft_a = preprocess_fft(img, target_size=(224, 224), normalization='minmax')
        fft_t = torch.from_numpy(fft_a).float().unsqueeze(0).to(device)

        model_rows = []
        for arch in ['rgb', 'fft', 'fusion']:
            model = build(arch)
            ck = load_checkpoint(paths[arch])
            model.load_state_dict(ck['model_state'], strict=True)
            model = model.to(device).eval()
            th = float(ck.get('config', {}).get('threshold', 0.5))
            with torch.inference_mode():
                if arch == 'fusion':
                    out = model(rgb_t, fft_t)
                elif arch == 'rgb':
                    out = model(rgb_t)
                else:
                    out = model(fft_t)
            probs = torch.softmax(out, dim=1)[0].cpu().numpy()
            p_real, p_fake = float(probs[0]), float(probs[1])
            verdict = class_names[int(p_fake >= th)]
            model_rows.append({
                'arch': arch.upper(), 'p_real': round(p_real, 4), 'p_fake': round(p_fake, 4),
                'verdict': verdict, 'confidence': round(max(probs), 4), 'threshold': th,
            })
            print(f'  {ipath.name} {arch.upper():6s} -> {verdict}  P(fake)={p_fake:.4f}')
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        prof = radial_energy_profile(fft_magnitude(img))
        stats = channel_stats(img)
        # Consensus: majority vote, tie broken by fusion (index 2)
        votes = [r['verdict'] for r in model_rows]
        consensus = votes[2]
        agreement = (len(set(votes)) == 1)

        all_results.append({
            'image': ipath.name,
            'path': str(ipath),
            'label_hint': 'REAL' if ipath.name.startswith('100') and not args.no_default_images else None,
            'models': model_rows,
            'consensus': consensus,
            'agreement': agreement,
            'radial_profile': [round(float(v), 4) for v in prof],
            'stats': stats,
            'spectrum_b64': spectrum_b64(img),
            'hist_b64': rgb_hist_b64(img),
        })

    # ------------------------------------------------------------------
    # Write the graphical HTML report
    # ------------------------------------------------------------------
    run_id = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_dir = project_root / 'reports' / 'image_test' / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'results.json').write_text(
        json.dumps({
            'task': args.task, 'device': str(device), 'run_id': run_id,
            'images': [
                {k: v for k, v in r.items() if k not in ('spectrum_b64', 'hist_b64')}
                for r in all_results
            ],
        }, indent=2, default=str), encoding='utf-8')

    html = render_html(all_results, args.task, class_names, device, run_id)
    report = out_dir / 'report.html'
    report.write_text(html, encoding='utf-8')
    print(f'\nGraphical report: {report}')
    return report


def render_html(results, task, class_names, device, run_id):
    css = """
:root{--bg:#0f1419;--card:#1e2630;--canvas:#12161c;--border:#2f3b47;--fg:#e8edf4;--muted:#8899a6;
--accent:#00d4aa;--blue:#60a5fa;--red:#ff5252;--green:#00c853;--amber:#ffab00}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);
font-family:'Inter',-apple-system,Segoe UI,sans-serif;padding:24px}
.mono{font-family:'JetBrains Mono',ui-monospace,monospace}
h1{font-size:1.5rem;margin:0 0 4px}
.wrap{max-width:1080px;margin:0 auto}
.card{background:var(--card);border:1px solid var(--border);border-radius:14px;padding:20px;margin-bottom:20px}
.eyebrow{font-size:10px;letter-spacing:.15em;text-transform:uppercase;color:var(--muted);font-family:ui-monospace,monospace}
.badge{display:inline-flex;align-items:center;gap:6px;padding:8px 14px;border-radius:8px;
font-weight:700;text-transform:uppercase;font-size:12px;font-family:ui-monospace,monospace}
.badge.real{background:rgba(0,200,83,.15);color:var(--green);border:1px solid rgba(0,200,83,.4)}
.badge.fake{background:rgba(255,82,82,.15);color:var(--red);border:1px solid rgba(255,82,82,.4)}
.grid{display:grid;gap:16px}
.imgrow{grid-template-columns:1fr 1fr}
.pct{font-size:28px;font-weight:800;font-family:ui-monospace,monospace;color:var(--accent)}
.mtable{width:100%;border-collapse:collapse;font-size:12px;font-family:ui-monospace,monospace}
.mtable th,.mtable td{padding:9px 10px;text-align:left;border-bottom:1px solid var(--border)}
.mtable th{color:var(--muted);text-transform:uppercase;font-size:10px;letter-spacing:.08em}
.bar{height:6px;background:var(--canvas);border-radius:3px;overflow:hidden;margin-top:4px}
.bar i{display:block;height:100%;background:var(--red)}
.pos{color:var(--red)} .neg{color:var(--green)}
.stat{display:flex;justify-content:space-between;padding:6px 0;font-size:12px;font-family:ui-monospace,monospace}
.stat span:last-child{color:var(--accent)}
img.spec{width:100%;border-radius:8px;display:block;background:var(--canvas)}
"""
    cards = []
    for r in results:
        is_fake = r['consensus'] == class_names[1]
        cls = 'fake' if is_fake else 'real'
        icon = '⚠️' if is_fake else '✓'
        rows = ''
        for m in r['models']:
            pf = m['p_fake']
            rows += f"""<tr>
              <td>{m['arch']}</td>
              <td><span class="{ 'pos' if pf>=0.5 else 'neg'}">{m['verdict']}</span></td>
              <td>{pf*100:.1f}%</td>
              <td>{m['confidence']*100:.1f}%</td>
            </tr>"""
        agree_badge = ('ALL MODELS AGREE' if r['agreement'] else f"{sum(m['verdict']==r['consensus'] for m in r['models'])}/3 MODELS AGREE")
        cards.append(f"""
        <div class="card">
          <div class="eyebrow">Forensic classification verdict</div>
          <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:16px;margin-top:10px">
            <div>
              <div style="display:flex;align-items:center;gap:12px">
                <span class="badge {cls}">{icon} {r['consensus']}</span>
                <span class="eyebrow">{r['image']}</span>
              </div>
              <div style="margin-top:10px;font-size:12px;color:var(--muted)">{agree_badge}</div>
            </div>
            <div style="text-align:right">
              <div class="eyebrow">Fake probability (fusion)</div>
              <div class="pct">{r['models'][2]['p_fake']*100:.1f}%</div>
            </div>
          </div>

          <table class="mtable" style="margin-top:16px">
            <tr><th>Model</th><th>Verdict</th><th>P(fake)</th><th>Confidence</th></tr>
            {rows}
          </table>

          <div class="grid imgrow" style="margin-top:16px">
            <div>
              <div class="eyebrow" style="margin-bottom:6px">2D Fourier spectrum</div>
              <img class="spec" src="data:image/png;base64,{r['spectrum_b64']}" alt="spectrum"/>
            </div>
            <div>
              <div class="eyebrow" style="margin-bottom:6px">RGB channel histogram</div>
              <img class="spec" src="data:image/png;base64,{r['hist_b64']}" alt="histogram"/>
            </div>
          </div>

          <div style="margin-top:16px">
            <div class="eyebrow" style="margin-bottom:6px">Radial spectral energy profile</div>
            {svg_radial_curve(np.array(r['radial_profile']))}
          </div>

          <div style="margin-top:16px;display:grid;grid-template-columns:1fr 1fr;gap:4px">
            <div class="stat"><span>Brightness</span><span>{r['stats']['brightness']}</span></div>
            <div class="stat"><span>Contrast (σ)</span><span>{r['stats']['contrast']}</span></div>
            <div class="stat"><span>Mean channel (R/G/B)</span>
              <span>{r['stats']['channels'][0]}/{r['stats']['channels'][1]}/{r['stats']['channels'][2]}</span></div>
          </div>
        </div>""")

    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>SpectraGuard — Two-Image Forensic Report</title>
<style>{css}</style></head>
<body><div class="wrap">
  <div class="card">
    <h1>SpectraGuard — Two-Image Forensic Report</h1>
    <div class="eyebrow" style="margin-top:4px">
      Task: {task} &nbsp;•&nbsp; Device: {device} &nbsp;•&nbsp; Run: {run_id}
    </div>
    <p style="font-size:13px;color:var(--muted);margin:12px 0 0;max-width:60ch">
      Each image was run through the RGB, FFT and Fusion ResNet-18 checkpoints from
      <code>experiments/kaggle-2026</code>. The consensus verdict comes from the fusion
      model. Spectral and histogram views are diagnostic only and are not proof of
      synthetic generation on their own.
    </p>
  </div>
  {''.join(cards)}
</div></body></html>"""


if __name__ == '__main__':
    main()
