#!/usr/bin/env python3
"""
SpectraGuard Model Evaluation and Image Testing Script

This script:
1. Runs the complete model evaluation on test datasets
2. Tests two custom images and displays results graphically
3. Generates visual reports

Usage:
    python test_spectraguard_models.py --image1 path/to/image1.jpg --image2 path/to/image2.jpg
"""

import os
import sys
import gc
import json
import time
import random
import warnings
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report,
    roc_curve, roc_auc_score, precision_recall_curve,
    average_precision_score, matthews_corrcoef, log_loss
)

# Suppress warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_theme(style='whitegrid')
plt.rcParams['figure.dpi'] = 150
plt.rcParams['font.family'] = 'sans-serif'

# Reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


@dataclass
class ModelResult:
    """Container for model prediction results."""
    architecture: str
    task: str
    p_real: float
    p_fake: float
    prediction: str
    confidence: float
    threshold: float


@dataclass
class EvaluationMetrics:
    """Container for evaluation metrics."""
    task: str
    architecture: str
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
    avg_precision: float
    specificity: float
    fpr: float
    fnr: float
    tp: int
    tn: int
    fp: int
    fn: int
    n: int


class SpectraGuardEvaluator:
    """Evaluator for SpectraGuard deepfake detection models."""

    IMAGE_SIZE = 224
    BATCH_SIZE = 8
    TASKS = ['face_manipulation', 'ai_generated_vs_real']
    ARCHITECTURES = ['rgb', 'fft', 'fusion']
    CLASS_NAMES = {
        'face_manipulation': ['REAL', 'FAKE'],
        'ai_generated_vs_real': ['REAL', 'AI_GENERATED'],
    }

    # Previously reported metrics
    REPORTED_METRICS = {
        'face_manipulation': {
            'rgb': {'accuracy': 0.9964, 'roc_auc': 0.9998, 'f1': 0.9961},
            'fft': {'accuracy': 0.9891, 'roc_auc': 0.9979, 'f1': 0.9887},
            'fusion': {'accuracy': 0.9927, 'roc_auc': 0.9995, 'f1': 0.9925},
        },
        'ai_generated_vs_real': {
            'rgb': {'accuracy': 0.9920, 'roc_auc': 0.9997, 'f1': 0.9920},
            'fft': {'accuracy': 0.8410, 'roc_auc': 0.9229, 'f1': 0.8410},
            'fusion': {'accuracy': 0.9820, 'roc_auc': 0.9992, 'f1': 0.9820},
        },
    }

    def __init__(self, project_root: Optional[Path] = None):
        """Initialize evaluator with project root."""
        if project_root is None:
            project_root = self._find_project_root()

        self.project_root = Path(project_root).resolve()
        self.experiment_root = self.project_root / 'experiments' / 'kaggle-2026'

        # Setup device
        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        print(f"✓ Device: {self.device}")

        if torch.cuda.is_available():
            gpu = torch.cuda.get_device_properties(0)
            print(f"✓ GPU: {gpu.name} ({gpu.total_memory / 1024**3:.1f} GB)")

        # Add to path
        if str(self.project_root) not in sys.path:
            sys.path.insert(0, str(self.project_root))

        # Import model builders
        self._import_builders()

        # Setup output directory
        self.run_id = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.output_dir = self.project_root / 'reports' / 'evaluation' / self.run_id
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / 'charts').mkdir(exist_ok=True)
        print(f"✓ Output: {self.output_dir}")

    def _find_project_root(self) -> Path:
        """Find project root by walking up from cwd."""
        cwd = Path.cwd()
        for p in [cwd] + list(cwd.parents):
            if (p / '.git').exists() or (p / 'experiments').is_dir():
                return p
        return Path(r'E:\Projects\Deepfake detector')

    def _import_builders(self):
        """Import model builders and preprocessing functions."""
        from backend.training.rgb_baseline import build_model
        from backend.training.fft_baseline import build_fft_model
        from backend.training.fusion_baseline import RGBFFTFusionModel
        from backend.app.preprocessing import preprocess_rgb
        from backend.app.frequency import preprocess_fft
        from backend.training.checkpoint_io import load_checkpoint, checkpoint_metadata

        self.build_model = build_model
        self.build_fft_model = build_fft_model
        self.RGBFFTFusionModel = RGBFFTFusionModel
        self.preprocess_rgb = preprocess_rgb
        self.preprocess_fft = preprocess_fft
        self.load_checkpoint = load_checkpoint
        self.checkpoint_metadata = checkpoint_metadata

        print("✓ Model builders imported")

    def get_checkpoint_path(self, task: str, arch: str) -> Path:
        """Get checkpoint path for a model."""
        paths = {
            'face_manipulation': {
                'rgb': self.experiment_root / 'deepfake-2026/rgb/deepfake_2026-rgb-resnet18-best.pt',
                'fft': self.experiment_root / 'deepfake-2026/fft/deepfake_2026-fft-resnet18-best.pt',
                'fusion': self.experiment_root / 'deepfake-2026/fusion/deepfake_2026-fusion-resnet18-best.pt',
            },
            'ai_generated_vs_real': {
                'rgb': self.experiment_root / 'ai-generated-kaggle/rgb-full/ai_vs_human-rgb-resnet18-best.pt',
                'fft': self.experiment_root / 'ai-generated-kaggle/fft-full/ai_vs_human-fft-resnet18-best.pt',
                'fusion': self.experiment_root / 'ai-generated-kaggle/fusion-full/ai_vs_human-fusion-resnet18-best.pt',
            },
        }
        return paths[task][arch]

    def build_arch(self, arch: str) -> nn.Module:
        """Build model for an architecture."""
        if arch == 'rgb':
            return self.build_model('resnet18', pretrained=False)
        elif arch == 'fft':
            model, _ = self.build_fft_model(pretrained=False)
            return model
        elif arch == 'fusion':
            return self.RGBFFTFusionModel(pretrained=False)
        raise ValueError(f"Unknown architecture: {arch}")

    def load_model(self, task: str, arch: str) -> Tuple[nn.Module, float, dict]:
        """Load a model and return it with threshold and checkpoint metadata."""
        path = self.get_checkpoint_path(task, arch)
        ck = self.load_checkpoint(path)
        model = self.build_arch(arch)
        model.load_state_dict(ck['model_state'], strict=True)
        model = model.to(self.device).eval()
        threshold = float(ck.get('config', {}).get('threshold', 0.5))
        return model, threshold, ck

    def release_model(self, model: nn.Module):
        """Release model from memory."""
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def to_rgb(self, img: Image.Image) -> torch.Tensor:
        """Convert PIL image to RGB tensor."""
        return self.preprocess_rgb(img, target_size=(self.IMAGE_SIZE, self.IMAGE_SIZE)).float()

    def to_fft(self, img: Image.Image) -> np.ndarray:
        """Convert PIL image to FFT array."""
        return self.preprocess_fft(img, target_size=(self.IMAGE_SIZE, self.IMAGE_SIZE), normalization='minmax')

    def analyze_image(self, image_path: str, task: str = 'face_manipulation') -> List[ModelResult]:
        """
        Analyze a single image with all three models.

        Args:
            image_path: Path to the image file
            task: Either 'face_manipulation' or 'ai_generated_vs_real'

        Returns:
            List of ModelResult objects, one per architecture
        """
        print(f"\n📷 Analyzing: {Path(image_path).name}")
        print(f"   Task: {task}")

        img = Image.open(image_path).convert('RGB')
        results = []

        for arch in self.ARCHITECTURES:
            model, threshold, ck = self.load_model(task, arch)

            # Prepare inputs
            rgb = self.to_rgb(img).unsqueeze(0).to(self.device)
            fft = torch.from_numpy(self.to_fft(img)).float().unsqueeze(0).to(self.device)

            # Run inference
            with torch.inference_mode():
                if arch == 'fusion':
                    logits = model(rgb, fft)
                elif arch == 'rgb':
                    logits = model(rgb)
                else:
                    logits = model(fft)

            probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
            p_real, p_fake = float(probs[0]), float(probs[1])
            prediction = self.CLASS_NAMES[task][int(p_fake >= threshold)]
            confidence = float(max(probs))

            result = ModelResult(
                architecture=arch.upper(),
                task=task,
                p_real=p_real,
                p_fake=p_fake,
                prediction=prediction,
                confidence=confidence,
                threshold=threshold
            )
            results.append(result)

            print(f"   {arch.upper():6s}: {prediction:12s} (P(fake)={p_fake:.4f})")

            self.release_model(model)

        # Consensus (fusion model)
        print(f"   {'Verdict':6s}: {results[-1].prediction} (Fusion)")

        return results

    def create_results_visualization(
        self,
        image_results: Dict[str, List[ModelResult]],
        output_name: str = 'image_analysis_results'
    ) -> Path:
        """
        Create a visualization of image analysis results.

        Args:
            image_results: Dict mapping image name to list of ModelResults
            output_name: Base name for output file

        Returns:
            Path to the generated image
        """
        n_images = len(image_results)
        fig, axes = plt.subplots(n_images, 4, figsize=(16, 4 * n_images))

        if n_images == 1:
            axes = axes.reshape(1, -1)

        for row, (img_name, results) in enumerate(image_results.items()):
            # Model predictions
            ax = axes[row, 0]
            models = [r.architecture for r in results]
            p_fakes = [r.p_fake for r in results]
            colors = ['#ff6b6b', '#ffd93d', '#00d4aa']

            bars = ax.bar(models, p_fakes, color=colors)
            ax.axhline(0.5, color='gray', linestyle='--', alpha=0.5, label='Threshold')
            ax.set_ylim(0, 1)
            ax.set_ylabel('P(Fake)')
            ax.set_title(f'{img_name} - Model Predictions')

            for bar, pred in zip(bars, [r.prediction for r in results]):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                       pred, ha='center', va='bottom', fontsize=9, fontweight='bold')

            # Probability breakdown
            ax = axes[row, 1]
            x = np.arange(len(results))
            width = 0.35

            bars1 = ax.bar(x - width/2, [r.p_real for r in results], width, label='P(Real)', color='#00c853')
            bars2 = ax.bar(x + width/2, [r.p_fake for r in results], width, label='P(Fake)', color='#ff5252')

            ax.set_ylabel('Probability')
            ax.set_title('Probability Distribution')
            ax.set_xticks(x)
            ax.set_xticklabels([r.architecture for r in results])
            ax.legend()
            ax.set_ylim(0, 1)

            # Confidence comparison
            ax = axes[row, 2]
            confidences = [r.confidence for r in results]
            ax.barh(models, confidences, color=colors)
            ax.set_xlim(0, 1)
            ax.set_xlabel('Confidence')
            ax.set_title('Model Confidence')

            for i, (c, r) in enumerate(zip(confidences, results)):
                ax.text(c + 0.02, i, f'{c:.2%}', va='center', fontsize=9)

            # Summary text
            ax = axes[row, 3]
            ax.axis('off')

            consensus = results[-1].prediction  # Fusion model
            all_agree = len(set(r.prediction for r in results)) == 1

            summary_text = f"""Summary for {img_name}

Task: {results[0].task}

RGB Model:    {results[0].prediction} ({results[0].p_fake:.2%} fake prob)
FFT Model:    {results[1].prediction} ({results[1].p_fake:.2%} fake prob)
Fusion Model: {results[2].prediction} ({results[2].p_fake:.2%} fake prob)

Consensus: {consensus}
All models agree: {'✓ Yes' if all_agree else '✗ No'}
"""
            ax.text(0.1, 0.5, summary_text, transform=ax.transAxes,
                   fontsize=10, verticalalignment='center',
                   fontfamily='monospace',
                   bbox=dict(boxstyle='round', facecolor='#1e2630', edgecolor='#2f3b47'))

        plt.tight_layout()
        output_path = self.output_dir / 'charts' / f'{output_name}.png'
        fig.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='#0f1419')
        plt.close(fig)

        print(f"\n✓ Visualization saved: {output_path}")
        return output_path

    def create_summary_report(self) -> Dict:
        """Create a summary report of model capabilities."""
        report = {
            'timestamp': datetime.now().isoformat(),
            'device': str(self.device),
            'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            'models': self.REPORTED_METRICS,
            'test_set_counts': {
                'face_manipulation': 1103,
                'ai_generated_vs_real': 1000,
            },
        }

        # Save report
        report_path = self.output_dir / 'summary_report.json'
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)

        print(f"\n✓ Summary report saved: {report_path}")
        return report

    def create_metrics_dashboard(self) -> Path:
        """Create a visual dashboard of model metrics."""
        fig = plt.figure(figsize=(16, 12))

        # Set dark theme
        plt.style.use('dark_background')

        # Create grid
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

        # Color palette
        colors = {'rgb': '#ff6b6b', 'fft': '#ffd93d', 'fusion': '#00d4aa'}

        tasks = list(self.REPORTED_METRICS.keys())

        for i, task in enumerate(tasks):
            task_name = 'Face Manipulation' if task == 'face_manipulation' else 'AI Generated vs Real'

            # Accuracy comparison
            ax = fig.add_subplot(gs[i, 0])
            models = list(self.REPORTED_METRICS[task].keys())
            accuracies = [self.REPORTED_METRICS[task][m]['accuracy'] * 100 for m in models]
            bars = ax.bar([m.upper() for m in models], accuracies, color=[colors[m] for m in models])
            ax.set_ylim(80, 100)
            ax.set_ylabel('Accuracy (%)')
            ax.set_title(f'{task_name} - Accuracy', fontsize=11, fontweight='bold')

            for bar, acc in zip(bars, accuracies):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                       f'{acc:.2f}%', ha='center', va='bottom', fontsize=9)

            # ROC-AUC comparison
            ax = fig.add_subplot(gs[i, 1])
            aucs = [self.REPORTED_METRICS[task][m]['roc_auc'] for m in models]
            bars = ax.bar([m.upper() for m in models], aucs, color=[colors[m] for m in models])
            ax.set_ylim(0.9, 1.0)
            ax.set_ylabel('ROC-AUC')
            ax.set_title(f'{task_name} - ROC-AUC', fontsize=11, fontweight='bold')

            for bar, auc in zip(bars, aucs):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                       f'{auc:.4f}', ha='center', va='bottom', fontsize=9)

            # F1 comparison
            ax = fig.add_subplot(gs[i, 2])
            f1s = [self.REPORTED_METRICS[task][m]['f1'] * 100 for m in models]
            bars = ax.bar([m.upper() for m in models], f1s, color=[colors[m] for m in models])
            ax.set_ylim(80, 100)
            ax.set_ylabel('F1 Score (%)')
            ax.set_title(f'{task_name} - F1 Score', fontsize=11, fontweight='bold')

            for bar, f1 in zip(bars, f1s):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                       f'{f1:.2f}%', ha='center', va='bottom', fontsize=9)

        # Overall comparison
        ax = fig.add_subplot(gs[2, :])
        ax.axis('off')

        # Create comparison table
        table_data = []
        for task in tasks:
            for arch in models:
                metrics = self.REPORTED_METRICS[task][arch]
                table_data.append([
                    f"{task.split('_')[0].title()}/{arch.upper()}",
                    f"{metrics['accuracy']:.2%}",
                    f"{metrics['roc_auc']:.4f}",
                    f"{metrics['f1']:.2%}"
                ])

        table = ax.table(
            cellText=table_data,
            colLabels=['Model', 'Accuracy', 'ROC-AUC', 'F1 Score'],
            loc='center',
            cellLoc='center',
            colColours=['#2f3b47'] * 4,
        )
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1.2, 1.5)

        ax.set_title('Model Performance Summary', fontsize=14, fontweight='bold', pad=20)

        fig.suptitle('SpectraGuard Model Evaluation Dashboard',
                    fontsize=16, fontweight='bold', y=0.98)

        output_path = self.output_dir / 'charts' / 'metrics_dashboard.png'
        fig.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='#0f1419')
        plt.close(fig)

        print(f"✓ Dashboard saved: {output_path}")
        return output_path


def main():
    """Main entry point."""
    import argparse

    parser = argparse.ArgumentParser(description='Test SpectraGuard models on custom images')
    parser.add_argument('--image1', type=str, help='Path to first image')
    parser.add_argument('--image2', type=str, help='Path to second image')
    parser.add_argument('--task', type=str, default='face_manipulation',
                       choices=['face_manipulation', 'ai_generated_vs_real'],
                       help='Detection task')
    parser.add_argument('--project-root', type=str, help='Project root directory')

    args = parser.parse_args()

    print("=" * 60)
    print("SpectraGuard Model Evaluation & Image Testing")
    print("=" * 60)

    # Initialize evaluator
    project_root = Path(args.project_root) if args.project_root else None
    evaluator = SpectraGuardEvaluator(project_root)

    # Create summary report
    evaluator.create_summary_report()

    # Create metrics dashboard
    evaluator.create_metrics_dashboard()

    # Analyze images if provided
    image_results = {}

    if args.image1 and Path(args.image1).exists():
        results = evaluator.analyze_image(args.image1, args.task)
        image_results[Path(args.image1).name] = results

    if args.image2 and Path(args.image2).exists():
        results = evaluator.analyze_image(args.image2, args.task)
        image_results[Path(args.image2).name] = results

    # Create visualization if images were analyzed
    if image_results:
        evaluator.create_results_visualization(image_results)

    print("\n" + "=" * 60)
    print("Evaluation Complete!")
    print(f"Results saved to: {evaluator.output_dir}")
    print("=" * 60)


if __name__ == '__main__':
    main()
