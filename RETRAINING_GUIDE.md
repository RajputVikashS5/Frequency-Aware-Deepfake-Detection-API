# Model Retraining Guide - FaceForensics++

**Date:** 2026-11-27  
**Status:** Ready for retraining after cleanup

## Summary

✅ **Old trained models removed** (freed ~514MB)  
✅ **FaceForensics++ dataset ready** (1,140 frames extracted)  
✅ **Manifests validated** (train: 804, val: 164, test: 172)  
✅ **Three training pipelines available** (RGB, FFT, Fusion)

---

## Dataset Information

**Source:** FaceForensics++ C23 (compression level 23)  
**Version:** r2-c23-standard-methods-v1  
**Task:** Face manipulation detection (manipulated vs. real)  
**Dataset location:** `data/raw/faceforensicspp-c23-r2-v1-limited/`  
**Manifest location:** `data/metadata/faceforensicspp-c23-r2-v1-limited/`

### Split Distribution
| Split | Real | Fake | Total | Groups |
|-------|------|------|-------|--------|
| Train | 336  | 468  | 804   | 168    |
| Val   | 72   | 92   | 164   | 36     |
| Test  | 72   | 100  | 172   | 36     |

### Manipulation Types Included
- Deepfakes (face swap)
- Face2Face (expression transfer)
- Original (unmanipulated)

### Known Limitations
⚠️ **Small dataset size** - Only 1,140 frames from limited videos  
⚠️ **C23 compression only** - Results won't generalize to raw/other compressions  
⚠️ **Missing methods** - DeepFakeDetection excluded (mapping unavailable)  
⚠️ **Previous poor performance** - Prior models achieved <50% accuracy (see audit report)

---

## Training Commands

### Prerequisites
```powershell
# Activate virtual environment
.\.venv\Scripts\activate

# Verify dataset integrity
.\.venv\Scripts\python.exe -m backend.training.rgb_baseline `
  --task faceforensicspp `
  --manifest-dir data\metadata\faceforensicspp-c23-r2-v1-limited `
  --source-frame-manifest data\raw\faceforensicspp-c23-r2-v1-limited\frame-manifest.csv `
  --preflight-only
```

---

## Model 1: RGB ResNet-18 (Recommended)

**Description:** Standard image-based classifier  
**Checkpoint size:** ~43MB  
**Training time:** ~15-30 minutes (depends on hardware)

### Basic Training (5 epochs)
```powershell
.\.venv\Scripts\python.exe -m backend.training.rgb_baseline `
  --task faceforensicspp `
  --manifest-dir data\metadata\faceforensicspp-c23-r2-v1-limited `
  --source-frame-manifest data\raw\faceforensicspp-c23-r2-v1-limited\frame-manifest.csv `
  --output-dir experiments\rgb-baseline\faceforensicspp-retrain `
  --epochs 5 `
  --batch-size 16 `
  --learning-rate 1e-4 `
  --weight-decay 1e-4 `
  --seed 42
```

### Extended Training (10 epochs, with augmentation)
```powershell
.\.venv\Scripts\python.exe -m backend.training.rgb_baseline `
  --task faceforensicspp `
  --manifest-dir data\metadata\faceforensicspp-c23-r2-v1-limited `
  --source-frame-manifest data\raw\faceforensicspp-c23-r2-v1-limited\frame-manifest.csv `
  --output-dir experiments\rgb-baseline\faceforensicspp-retrain-augmented `
  --epochs 10 `
  --batch-size 16 `
  --learning-rate 1e-4 `
  --weight-decay 1e-4 `
  --seed 42 `
  --augment-degradation
```

**Output files:**
- `experiments/rgb-baseline/faceforensicspp-retrain/faceforensicspp-rgb-resnet18-best.pt`
- `experiments/rgb-baseline/faceforensicspp-retrain/faceforensicspp-rgb-resnet18-report.json`
- `experiments/rgb-baseline/faceforensicspp-retrain/faceforensicspp-rgb-resnet18-history.json`

---

## Model 2: FFT ResNet-18 (Frequency Analysis)

**Description:** Frequency-domain classifier (good for detecting compression artifacts)  
**Checkpoint size:** ~43MB  
**Training time:** ~15-30 minutes

### Basic Training
```powershell
.\.venv\Scripts\python.exe -m backend.training.fft_baseline `
  --task faceforensicspp `
  --manifest-dir data\metadata\faceforensicspp-c23-r2-v1-limited `
  --source-frame-manifest data\raw\faceforensicspp-c23-r2-v1-limited\frame-manifest.csv `
  --output-dir experiments\fft-baseline\faceforensicspp-retrain `
  --epochs 5 `
  --batch-size 16 `
  --learning-rate 1e-4 `
  --weight-decay 1e-4 `
  --seed 42 `
  --fft-norm minmax
```

**Output files:**
- `experiments/fft-baseline/faceforensicspp-retrain/faceforensicspp-fft-resnet18-best.pt`
- `experiments/fft-baseline/faceforensicspp-retrain/faceforensicspp-fft-resnet18-report.json`

---

## Model 3: Fusion (RGB + FFT Combined)

**Description:** Dual-branch model combining spatial and frequency features  
**Checkpoint size:** ~86MB  
**Training time:** ~30-60 minutes

### Basic Training
```powershell
.\.venv\Scripts\python.exe -m backend.training.fusion_baseline `
  --task faceforensicspp `
  --manifest-dir data\metadata\faceforensicspp-c23-r2-v1-limited `
  --source-frame-manifest data\raw\faceforensicspp-c23-r2-v1-limited\frame-manifest.csv `
  --output-dir experiments\fusion-baseline\faceforensicspp-retrain `
  --epochs 5 `
  --batch-size 16 `
  --learning-rate 1e-4 `
  --weight-decay 1e-4 `
  --seed 42 `
  --fft-norm minmax
```

**Output files:**
- `experiments/fusion-baseline/faceforensicspp-retrain/faceforensicspp-fusion-resnet18-best.pt`
- `experiments/fusion-baseline/faceforensicspp-retrain/faceforensicspp-fusion-resnet18-report.json`

---

## Recommended Training Strategy

Given the **small dataset size** (1,140 frames) and **previous poor performance**, I recommend:

### Option A: Quick Test (Best for initial assessment)
1. Train RGB model with 5 epochs (~15 min)
2. Check test accuracy in report
3. If accuracy > 70%, proceed with FFT and Fusion
4. If accuracy < 70%, the dataset may be too small/limited

### Option B: Full Retraining (Thorough approach)
1. Train RGB with augmentation (10 epochs)
2. Train FFT (5 epochs)
3. Train Fusion (5 epochs)
4. Compare all three models' performance
5. Select best performing model

### Option C: Extended Training (If you have time/compute)
1. Train RGB with 20 epochs + augmentation
2. Monitor validation accuracy for overfitting
3. Use early stopping if val accuracy plateaus

---

## After Training: Update Configuration

Once training completes successfully, update `.env` with new checkpoint paths:

```ini
# For deepfake detection (face manipulation)
DEEPFAKE_RGB_MODEL_CHECKPOINT_PATH=experiments/rgb-baseline/faceforensicspp-retrain/faceforensicspp-rgb-resnet18-best.pt
DEEPFAKE_FFT_MODEL_CHECKPOINT_PATH=experiments/fft-baseline/faceforensicspp-retrain/faceforensicspp-fft-resnet18-best.pt
DEEPFAKE_FUSION_MODEL_CHECKPOINT_PATH=experiments/fusion-baseline/faceforensicspp-retrain/faceforensicspp-fusion-resnet18-best.pt

# Keep existing AI-generated detection models (CIFAKE) empty or use different checkpoints
# AI_RGB_MODEL_CHECKPOINT_PATH=
# AI_FFT_MODEL_CHECKPOINT_PATH=
# AI_FUSION_MODEL_CHECKPOINT_PATH=
```

---

## Evaluation

After training, evaluate model performance:

```powershell
.\.venv\Scripts\python.exe -m backend.training.evaluate `
  --eval-only `
  --model rgb `
  --checkpoint experiments\rgb-baseline\faceforensicspp-retrain\faceforensicspp-rgb-resnet18-best.pt `
  --manifest-dir data\metadata\faceforensicspp-c23-r2-v1-limited
```

---

## Expected Results & Warnings

### Previous Training Results (for reference)
- **faceforensicspp-c23-r2-v1-limited-clean:** 46.5% test accuracy, 0.344 ROC-AUC ⚠️
- **faceforensicspp-c23-r2-v1-limited-retrained:** 28.5% test accuracy, 0.058 ROC-AUC ⚠️

**These results are WORSE than random guessing!** 

### Possible Causes of Poor Performance
1. **Dataset too small** - Only 1,140 frames may not be enough
2. **Label mapping issues** - Check if real=0, fake=1 is correct
3. **Data quality issues** - Videos might be low quality or mislabeled
4. **Imbalanced classes** - More fake (660) than real (480) samples
5. **Overfitting** - Small dataset leads to memorization

### Success Criteria
- ✅ **Minimum acceptable:** >60% test accuracy, ROC-AUC >0.6
- ✅ **Good performance:** >75% test accuracy, ROC-AUC >0.8
- ✅ **Excellent performance:** >85% test accuracy, ROC-AUC >0.9

---

## Troubleshooting

### GPU Out of Memory
- Reduce batch size: `--batch-size 8` or `--batch-size 4`
- Use CPU training (slower): Set `CUDA_VISIBLE_DEVICES=-1`

### Training Accuracy Not Improving
- Increase epochs: `--epochs 15` or `--epochs 20`
- Try different learning rate: `--learning-rate 5e-5` or `--learning-rate 2e-4`
- Enable augmentation: `--augment-degradation`

### Checkpoint Loading Errors
- Ensure paths are correct in `.env`
- Check checkpoint exists: `ls experiments/rgb-baseline/faceforensicspp-retrain/*.pt`

### Poor Test Performance Despite Good Training Accuracy
- **Overfitting detected** - Dataset too small
- **Solution:** Add more data or use stronger augmentation

---

## Important Notes from Audit Report

⚠️ **Critical Issues to Be Aware Of:**

1. **Resolution mismatch:** Frames are 640×480 but resized to 224×224 (detail loss)
2. **Small external test set:** No external validation available
3. **Task confusion:** Don't mix AI-generated detection with face manipulation detection
4. **Label validation:** Ensure `real=0, fake=1` mapping is consistent

**Recommendation:** Consider this a **proof-of-concept** retraining exercise. For production use, acquire a larger, more diverse dataset.

---

## Next Steps After Successful Retraining

1. ✅ Verify test accuracy >60% in report JSON
2. ✅ Update `.env` with new checkpoint path
3. ✅ Restart backend API
4. ✅ Test with real images via frontend
5. ✅ Monitor inference quality on diverse inputs
6. ⚠️ Document limitations in production deployment

---

## Questions or Issues?

If training fails or produces poor results:
1. Check the output `*-report.json` for metrics
2. Review `*-history.json` for training curves
3. Verify manifest files have correct paths
4. Ensure virtual environment is activated
5. Check GPU availability with `nvidia-smi` (if using GPU)

**Good luck with retraining!** 🚀
