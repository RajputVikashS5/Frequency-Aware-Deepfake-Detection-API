# Model and Codebase Audit

**Audit date:** 2026-11-26
**Scope:** Python model training, dataset preparation, inference/API integration, evaluation artifacts, and the repository test suite. The tagged `.env` file was not opened. This is a code and artifact review, not a new training run or an independent scientific validation.

## Executive summary

The CIFAKE inputs are genuinely **32×32 source images**, although the current RGB/FFT/fusion pipelines resize them to 224×224 before the network. Upsampling changes tensor dimensions; it cannot recreate image detail that was never present. Generalizing to high-resolution uploads therefore requires new, appropriately licensed high-resolution training and evaluation data, plus a corrected, consistent training/inference pipeline.

Several existing paths intended to support resolution-aware training are currently broken. The default resolution-augmentation helper requests an adaptive model that fails to build; the augmentation path also mis-scales already-normalized tensors. Independently, manifest validation accepts contradictory label names and numeric labels. These defects need correction before using the helper or trusting new training results.

The full test run completed with **61 passed and 4 failed**. Three failures are caused by a configured checkpoint that the safe PyTorch loader cannot deserialize; the fourth is a stale/mismatched resolution-message assertion. Existing CIFAKE reports look promising on their internal split but the listed external test has only 20 images. The FaceForensics++ reports show poor results, including ROC-AUC below 0.5, and should not be used as evidence of a reliable detector.

## Confirmed findings

### High priority: resolution-aware training and inference are not reliable yet

1. **CIFAKE source resolution remains 32×32.** The dataset card records `image_dimensions: 32x32` and says source/identity grouping metadata is unavailable; see [`prepare_cifake_images.py`](../backend/app/prepare_cifake_images.py). RGB training resizes images to 224×224 in [`rgb_baseline.py`](../backend/training/rgb_baseline.py), and the shared inference preprocessor also defaults to 224×224 in [`preprocessing.py`](../backend/app/preprocessing.py). This gives the network a 224×224 tensor but not 224×224 source detail.
2. **The old adaptive RGB option was broken and is now rejected.** With `use_adaptive_pool=True`, the former [`build_model`](../backend/training/rgb_baseline.py) accessed `model.layer4[-1].proj.conv1`; TorchVision ResNet-18's final `BasicBlock` has no `proj` attribute. The factory now supports only ResNet-18 with fixed-size input and raises clear errors for removed or unsupported options.
3. **Inference no longer uses a `global_pool` attribute as a native-size signal.** The former branch did not wire that attribute into TorchVision's forward pass; inference now always resizes using checkpoint `model_input_size`.
4. **The custom `AdaptiveResNet18` implementation remains intentionally unused and incomplete.** Instantiation calls undefined `_initialize_weights()`, and its residual blocks change channels/strides without projection shortcuts. The class is retained with that status documented; its factory route is disabled.
5. **The former resolution-augmentation normalization mismatch is corrected.** [`apply_resolution_augmentation`](../backend/app/resolution_augmentation.py) now returns an augmented PIL image only; RGB training, validation, and inference use the same final transform in [`preprocessing.py`](../backend/app/preprocessing.py), so pixel scaling and ImageNet normalization happen once.
6. **The former upload-domain mismatch is corrected with a checkpoint-bound input contract.** Training now records `source_resolution` from the dataset card or an explicit argument, and stores the resized tensor dimensions as `model_input_size`. RGB, FFT, fusion, inference, and evaluation preprocessing share this contract. The domain factor remains provisional and must be selected using validation data; checkpoints missing source metadata require an explicit, trusted migration rather than a guessed value.

**Implication:** Do not try to solve the problem by feeding arbitrary native-size uploads to the current model. Select and train a supported fixed input contract using actual high-resolution data; use the same aspect-ratio policy and normalization in training, validation, and inference.

### Former training-wrapper issues (corrected)

[`train_with_resolution_augmentation.py`](../scripts/train_with_resolution_augmentation.py) now anchors the repository root at `Path(__file__).resolve().parents[1]`, invokes child stages with `sys.executable`, and uses the repository root as each subprocess working directory. Resolution augmentation is optional and disabled by default; `--no-resolution-augmentation` is supported, and the adaptive-pool option is removed. Each stage returns its subprocess code, with `main()` stopping on the first failure and otherwise running RGB, FFT, then fusion. RGB model type is passed through to the supported ResNet-18 CLI, while unsupported width multipliers are rejected. `--dry-run` prints every command and working directory without creating output directories or starting subprocesses.

Use the maintained individual `backend.training.*` commands only after the model and manifest issues below have been fixed and tested. Do not use this wrapper as a retraining command in its current state.

### High priority: manifest validation can train on contradictory labels

[`read_manifest()`](../backend/training/rgb_baseline.py) separately checks that `label` is either `0` or `1` and `label_name` is either `"real"` or `"fake"`, but does not check that `real` means `0` and `fake` means `1`. A runtime probe confirmed that a `fake, label=0` row is accepted. This can silently invert or corrupt a dataset's labels while reports count classes by `label_name`. Validate the exact mapping and reject inconsistent rows before training.

### High priority: current checkpoint loading breaks API tests

The complete pytest run reported:

```text
61 passed, 4 failed
```

Three failures (`test_phase_9_api_integration` and two `tests/test_health.py` cases) occur while `torch.load(..., weights_only=True)` reads a configured checkpoint containing `numpy._core.multiarray.scalar`, which the weights-only unpickler rejects. This blocks model availability and causes health/analyze requests to fail in this workspace. Keep safe loading enabled; update the checkpoint writer/export step to serialize only tensors and plain built-in metadata, and validate produced checkpoints with the same safe loader before wiring them into the API. Do **not** work around this by disabling `weights_only`.

The original `test_cifake_checkpoint_is_inconclusive_for_high_resolution_upload` failure expected `32x32` while the old implementation said `224px`. The shared input contract now emits the source and model-input dimensions, and the API exposes `in_domain` and `warning`. The configured checkpoint was not changed; its source metadata must be supplied when migrating it before it can load under the new contract.

Additionally, [`model_inference.py`](../backend/app/model_inference.py) logs from its exception handler using `logger` without defining/importing it. Pylance reports this as an undefined name; if inference takes that exception path, the logging line can mask the original error with `NameError`.

### Evaluation and existing artifacts need careful interpretation

- The saved CIFAKE RGB report records 93.5% test accuracy on 1,354 images; the FFT report records 85.5% accuracy and 0.933 ROC-AUC; the fusion report records 93.2% accuracy and 0.982 ROC-AUC. These are local saved reports, not a new run performed for this audit.
- Those CIFAKE reports show only **20 external-test images** (10 per class). Their reported 95–100% accuracy is too imprecise to establish real-world generalization.
- The saved FaceForensics++ `limited-clean` report records 46.5% test accuracy and 0.344 ROC-AUC; the `limited-retrained` report records 28.5% and 0.058 ROC-AUC. AUC below 0.5 warrants checking label mapping, score direction, data provenance, and split construction before drawing conclusions. These models are not suitable for deployment based on these results.
- [`evaluate.py`](../backend/training/evaluate.py) now fits its “trivial baseline” LogisticRegression on the training split and evaluates it on the held-out test split. Its threshold is supplied by the CLI after selection on validation data; evaluation itself does not select a threshold. Reports retain the existing metric keys and add balanced accuracy, PR-AUC, Brier score, expected calibration error, optional per-group metrics, and an inverted-score warning.
- Training still selects the best checkpoint by validation accuracy. Evaluation reports bootstrap intervals for accuracy and ROC-AUC (as well as the legacy intervals) using a fixed default seed and 1,000 resamples. Small test sets remain statistically uncertain; the extra metrics do not replace the need for a sufficiently large, representative external benchmark.
- [`external_evaluation_summary.json`](../evaluation_results/external_evaluation_summary.json) is empty. The repository does not currently provide a completed, sufficiently large external benchmark that demonstrates robust high-resolution detection.

### Dataset/task boundary

The repository models two different problems: **AI-generated image vs. real image** (currently CIFAKE) and **manipulated face vs. authentic face** (FaceForensics++/ForgeryNet). They should not be pooled into one binary task without a deliberate label taxonomy. Train and report them separately, or explicitly design a multi-class model and matching API contract.

Potential additions, subject to availability, provenance, and license/access-term review:

- For manipulated-face detection: authorized high-resolution still images prepared from FaceForensics++, Celeb-DF, DFDC, WildDeepfake, or ForgeryNet. Preserve subject/source-video/manipulation metadata and keep related samples in one split.
- For general AI-generated-image detection: a dataset such as GenImage or Synthbuster, paired with diverse, rights-cleared authentic photographs. Preserve generator/model, prompt/source, image dimensions, and compression provenance where available.

These are candidates to evaluate, not an endorsement of their terms or a guarantee of higher accuracy. Check each dataset's current terms and permitted use before download, storage, training, or redistribution.

## Recommended implementation sequence

### 1. Repair correctness before retraining

- Enforce numeric-label/name consistency and validate class counts using numeric labels.
- Keep the RGB factory limited to the supported fixed-size ResNet-18 contract; adaptive/custom architecture support is intentionally not implemented.
- Keep RGB training, validation, and inference on the shared final preprocessing transform; normalization is applied exactly once.
- The training-wrapper root, optional flags, subprocess handling, and dry-run behavior are corrected and covered by mocked subprocess tests.
- Save checkpoint metadata with built-in scalar types and validate `weights_only=True` loading for every architecture.
- Add `logging.getLogger(__name__)` (or the repository's chosen logger) to the inference module and test that inference exceptions preserve their original cause.
- Fix the evaluation baseline so it is fit on training data, never on the test set.

### 2. Build clean, provenance-rich manifests

For each task, record dataset/version/source, access terms, acquisition date, label mapping, original dimensions, compression, generator/manipulation method, and source/identity grouping key. Detect corrupt images and exact/perceptual duplicates. Split by subject, source video, original image, prompt/generation lineage, or other available source group—not by individual crops/frames. Keep validation, internal test, and external test sets separate. The external test set must not be used for training, augmentation, calibration, threshold selection, or checkpoint selection.

Do not treat CIFAKE's 32×32 images as high-resolution training data. Add original high-resolution samples and ensure each task has diverse real and fake sources so the model cannot succeed by learning dataset-specific compression, image size, or collection artifacts.

### 3. Compare a stable input contract

Start with fixed-size inputs (for example 224 versus 384 or 448) and choose the size by held-out validation and resource measurements. Use aspect-ratio-preserving resize/crop or padding consistently; avoid arbitrary full-resolution tensors and avoid stretching all source images to a square. Apply realistic, class-independent JPEG/resizing/blur/noise augmentation to the original high-resolution images, then apply the same final model transform in validation and inference. High-resolution inference helps only if training includes genuine high-resolution source detail.

### 4. Train and evaluate each task separately

Use pretrained weights where supported, record the exact architecture/preprocessing/label mapping/dataset versions/seed, and save reproducible histories and checkpoints. Select checkpoints and calibrate thresholds on validation data. Evaluate once on internal and genuinely independent external test sets; report confidence intervals and break results down by source dataset, generator/manipulation method, resolution, and compression. Include a simple baseline fitted only on training data.

### 5. Integrate and release only a verified checkpoint

Load architecture and preprocessing from explicit checkpoint metadata, keep the same input transforms for training and serving, and reject or mark out-of-domain images honestly. Add registry/API tests for each task, architecture, input shape, label order, and safe checkpoint load. Run the full suite and the independent external evaluation before changing the configured production checkpoint.

## Cleanup outcome and safe boundaries

The repository already had pending modifications, untracked source/scripts, and deleted documentation before this audit. Those changes were preserved. Do not infer that a file is disposable from its name, age, or duplicate-looking contents.

Preserve the following unless a separate dependency/provenance review proves otherwise:

- `.venv` and `jupyter-project/.venv` (environments, not project source);
- `data/`, `external_datasets/`, dataset manifests, and metadata;
- `experiments/` checkpoints, reports, and visualizations used as current evidence or rollback artifacts;
- tests, notebooks, root training/test scripts, and pending source changes.

Removed only the confirmed root `.pytest_cache/` and `__pycache__/` directories. No dataset, model, experiment, notebook, configuration, or source file was classified as safe to delete by this audit.

## Validation record

- Original audit baseline: **61 passed, 4 failed**; three checkpoint safe-loading failures and one CIFAKE resolution-message assertion mismatch (details above).
- After the checkpoint, manifest, inference-error, and input-contract tasks: **79 passed**. The resolution warning now uses checkpoint source/model dimensions; the configured checkpoint remains untouched and requires explicit source-resolution metadata in a migrated copy.
- The original model-factory probe confirmed `build_model(pretrained=False, use_adaptive_pool=True)` raised `AttributeError` on `.proj`; Task 5 replaces this with explicit unsupported-option errors and adds factory/import tests.
- After Task 5: **84 passed**. The CPU forward probe returned `(1, 2)` for 32, 224, and 448 inputs; peak process working set was 589.6, 609.9, and 631.3 MiB respectively.
- After Task 6: **86 passed**. Synthetic RGB samples confirm the augmented no-op matches the standard transform and white pixels are ImageNet-normalized exactly once on both paths.
- The earlier undefined inference logger was fixed in Task 3. The workspace has other type-completeness and diagnostics that should be triaged separately from the verified runtime failures.
- No model was retrained and no accuracy claim was independently reproduced during this audit.
- After Task 7: **92 passed**. The wrapper was invoked only with `--dry-run`; it printed RGB, FFT, and fusion commands in order, all using the repository root and current interpreter.
