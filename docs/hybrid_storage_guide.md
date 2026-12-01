Implementation Prompts: Audit Fixes and Storage Layer
Nov 27, 2026 · @Vikas rajput
How to use these prompts
The audit you pasted is the same one analyzed earlier, and its findings have not changed. These prompts turn it into small, checkable steps for a coding assistant (for example Claude Code) working in your repository, in an order where each step makes the next one safe to test. They reuse the fixes already designed in the earlier storage guide (checkpoint_io.py, validate_row, InputContract, the logger fix) so the two documents stay consistent.
What the audit means for the order of work
The findings fall into three groups, and the group decides the order.
1.  Things that stop the system running. The checkpoint fails safe loading (three test failures) and logger is undefined in the inference error path. Prompts 1 to 4.
2.  Things that silently corrupt results. Contradictory labels are accepted, augmentation normalizes pixels twice, the baseline is fitted on the test set, and the broken adaptive model and training wrapper cannot run the advertised workflow. Prompts 5 to 8.
3.  Things that limit what you can claim. The data is 32x32, the external test set has 20 images, and the FaceForensics++ AUC is below 0.5. Prompts 9 to 13.
Be clear about what this achieves. Prompts 1 to 8 make the pipeline correct and honest. They do not make the model more accurate. Better real-world detection needs new, legally obtained high-resolution data, which no prompt here downloads for you. Prompt 11 assumes you have it.
How each prompt is laid out
Every prompt has the same parts: the goal, the audit evidence behind it, the steps explained in plain words, the prompt itself in a copy-ready block, how to check the result, and what to watch for. Only the block marked as the prompt goes to the assistant.
Working method
• One branch and one fresh session per prompt. A clean session avoids the assistant carrying wrong assumptions between tasks, and a branch gives you a one-command rollback.
• Paste the standing rules first, then the prompt.
• Record the baseline. The assistant runs the test suite before changing anything, so you can tell what it broke from what was already broken.
• Review the diff yourself before committing. Ask the assistant not to commit.
Standing rules: paste this at the start of every session
STANDING RULES (apply to everything in this session)

Project: a detector for AI-generated images and manipulated faces. Python, PyTorch, FastAPI.
Backend code is in backend/app and backend/training, tests are in tests/, scripts are in scripts/.

Safety boundaries
- Do not open, print or edit .env or any secrets file.
- Do not delete, move or modify: data/, external_datasets/, experiments/, evaluation_results/
  (except a file a prompt names explicitly), .venv, jupyter-project/.venv, notebooks, dataset manifests.
- Do not retrain any model and do not download any dataset unless the prompt says so.
- Never set weights_only=False in torch.load, and never add a fallback that loads unsafely.
- Do not install packages. If one is missing, tell me which and continue with what is installed.

Working method
1. Before changing code, run `pytest -q` and record the result. The audit baseline was
   61 passed and 4 failed.
2. Read the files named in the prompt first and summarize what you found before editing.
   If the code differs from my description, stop and tell me.
3. Make the smallest change that solves the problem. No refactors, renames or formatting
   changes outside the lines you need to touch.
4. Add or update a test for every behavior you change. Each new test must fail on the old
   code and pass on the new code.
5. Run `pytest -q` again. Report the passed and failed counts, and any existing test you
   changed and why.
6. Finish with: files changed, tests added, anything you chose not to do, and open
   questions. Do not commit; I will review the diff.

If anything is ambiguous, or a request would break a rule above, stop and ask.
Order map
#
Prompt
Audit finding
Depends on
Done when
1
Safe checkpoint saving and loading
Checkpoint fails weights_only=True
None
The three checkpoint failures pass
2
Manifest label validation
fake with label 0 accepted
None
New test rejects the bad row
3
Inference logger and error cause
logger undefined in handler
None
New test sees the original cause
4
One input-domain contract
224px versus 32x32 messaging
1
The fourth failing test passes
5
RGB model factory
Adaptive model cannot be built
1
Every supported model builds and runs forward
6
Resolution augmentation scaling
Pixels normalized twice
4
Augmented and standard inputs match in range
7
Training wrapper
Wrong root, stuck flags, early exit
5, 6
Wrapper dry run reaches every stage
8
Evaluation leakage and metrics
Baseline fitted on test labels
2
Baseline uses training data only
9
Diagnose FaceForensics++ AUC
AUC below 0.5
2, 8
Written diagnosis with evidence
10
Provenance manifests and grouped splits
Data and split hygiene
2
Manifests carry provenance and group keys
11
Input-size comparison
Stable input contract
4 to 8, 10, real high-resolution data
Chosen size with validation evidence
12
Separate the two tasks
Task boundary
4, 10
Each task has its own contract
13
Release gate
Integrate only a verified checkpoint
All above
Checkpoint passes every gate
14 to 19
Storage layer
Earlier guide
1 to 4 at minimum
Per-phase exit criteria
Prompts 1, 2 and 3 do not depend on each other, so they can run in parallel on separate branches. Merge in numeric order and run the full suite after each merge.
Part A: correctness blockers (prompts 1 to 4)
These four fix what stops the system running or makes its messages untruthful. Do them first; everything else is tested against them.
Prompt 1: make checkpoint saving and loading safe
Goal. Every checkpoint loads with weights_only=True, and the writer can never again put a NumPy scalar into the file.
Audit evidence. Three tests fail (test_phase_9_api_integration and two in tests/test_health.py) because the configured checkpoint contains numpy._core.multiarray.scalar. That blocks model availability, so /health and /analyze fail. The audit says to keep safe loading on and fix the writer.
Steps, explained.
1.  Find every torch.save and torch.load. You need the full list so no path keeps writing or reading checkpoints the old way.
2.  Reproduce the error. The rejected global names in the message tell you exactly what the writer leaked.
3.  Create one checkpoint module. A single place that converts metadata to plain Python types and re-loads the file safely right after saving means a bad checkpoint is caught at training time, not at serving time.
4.  Switch all writers and the API loader to it. RGB, FFT and fusion training all write checkpoints.
5.  Handle the existing checkpoint without touching it. The configured file lives in a preserved area. The assistant writes a migration script but does not run it; you run it deliberately.
6.  Test the behavior. Include a test that a file with a NumPy scalar is rejected, so the safety stays enforced.
The prompt.
TASK 1: Make checkpoint saving and loading safe

Context
The configured checkpoint contains a NumPy scalar (numpy._core.multiarray.scalar) inside its
metadata. torch.load(..., weights_only=True) rejects it, so three tests fail:
test_phase_9_api_integration and two tests in tests/test_health.py. Safe loading must stay on.

Do this in order
1. Search the repo (excluding .venv, data/, external_datasets/, experiments/) for every call to
   torch.save and torch.load. List them with file and line number before editing anything.
2. Run the three failing tests and show the exact error, including the global names the
   unpickler rejected.
3. Create backend/training/checkpoint_io.py with:
   - to_builtin(obj): recursively converts numpy scalars (np.generic), 0-d torch tensors,
     dicts, lists and tuples to plain Python types; dict keys become str.
   - save_checkpoint(path, model, meta): saves {"model_state": model.state_dict(),
     "meta": to_builtin(meta)}, then immediately reloads the file with
     torch.load(path, map_location="cpu", weights_only=True) and raises if that fails.
   - load_checkpoint(path): loads with weights_only=True and map_location="cpu"; on failure
     raises an error naming the file and the underlying cause. No unsafe fallback.
4. Replace direct torch.save calls in the RGB, FFT and fusion training code with
   save_checkpoint. Keep the on-disk keys the existing loaders expect; if they differ from the
   above, adapt save_checkpoint to match instead of changing the loaders.
5. Make the API and inference model loading use load_checkpoint.
6. Do NOT modify or overwrite the currently configured checkpoint. Tell me its path (from code
   or config, not from .env). Write scripts/migrate_checkpoint.py that converts a trusted
   checkpoint into a NEW file under a new top-level directory migrated_checkpoints/, using
   torch.serialization.safe_globals to allow only the exact globals named in the error. The
   script must refuse to run unless I pass --i-created-this-file. Do not run it.
7. Tests: unit tests for to_builtin (numpy float32, numpy int64, a 0-d tensor, nested
   dict/list), a round trip of save_checkpoint then load_checkpoint on a tiny nn.Linear, and a
   test that a file containing a numpy scalar is rejected by load_checkpoint.

Definition of done
- The three previously failing tests pass, or fail only because the configured checkpoint has
  not been migrated yet. Say which.
- No code path can load a checkpoint with weights_only=False.
Check. Search for weights_only across the repository and confirm every hit is True. Read the migration script, then run it yourself on the checkpoint you trained, pointing the app's configuration at the new file. Re-run the suite.
Watch for. An assistant that adds weights_only=False "just for tests", or that overwrites files under experiments/. The exact global name depends on your NumPy version (numpy._core or numpy.core), so the script must use the name from your own error.
Prompt 2: reject contradictory labels
Goal. A manifest row can never say fake with label 0, or real with label 1.
Audit evidence. read_manifest() checks label and label_name separately; a runtime probe showed fake, label=0 is accepted. This can invert labels silently and may be related to the FaceForensics++ AUC below 0.5.
Steps, explained.
1.  Find every manifest reader. The audit names read_manifest() in rgb_baseline.py, but the FFT, fusion and evaluation code may have their own copies. A fix in one place leaves the others open.
2.  Put the rule in one function. One mapping (real is 0, fake is 1) and one validator that every reader calls.
3.  Count classes by the numeric label so reports cannot disagree with the training labels.
4.  Add a read-only scanner. It tells you whether any existing manifest already contains contradictory rows, which would invalidate reports built from it.
5.  Test it. One test per bad case.
The prompt.
TASK 2: Enforce the label mapping in every manifest reader

Context
read_manifest() in backend/training/rgb_baseline.py checks label in {0,1} and label_name in
{"real","fake"} separately, so a row with label_name=fake and label=0 is accepted.

Do this in order
1. Find every function in the repo that reads a dataset manifest (RGB, FFT, fusion, evaluate,
   any scripts). List them with file and line before editing.
2. Create backend/training/manifest.py with LABEL_MAP = {"real": 0, "fake": 1} and
   validate_row(row, line_no) that:
   - normalizes label_name with strip().lower() and rejects anything not in LABEL_MAP;
   - converts label with int() and rejects anything not 0 or 1;
   - rejects any row where LABEL_MAP[label_name] != label, with an error naming the file, the
     line number, and both values.
3. Call validate_row from every reader you found. Do not duplicate the logic.
4. Make any class-count or class-balance code use the numeric label, not label_name.
5. Write scripts/check_manifests.py: READ-ONLY. It takes manifest paths (or scans data/ and
   external_datasets/ for manifest files), prints per-file totals, per-label counts, and every
   contradictory row (file, line, values). It must never write to any manifest.
6. Tests: fake/0 rejected, real/1 rejected, unknown label_name rejected, label 2 rejected,
   valid rows accepted, and a test of the scanner on a temporary manifest.

Do not edit, repair or regenerate any existing manifest. Report findings only.
Check. Run scripts/check_manifests.py on every manifest. If it reports contradictory rows in the FaceForensics++ manifests, the saved reports from them are invalid, not merely weak.
Watch for. An assistant that "fixes" bad rows in your manifests, or that flips the mapping direction to make a test pass.
Prompt 3: define the logger and keep the original error
Goal. An inference failure surfaces its real cause instead of a NameError.
Audit evidence. model_inference.py logs inside its exception handler with logger but never defines or imports it. If inference fails, the handler itself raises NameError and hides the real problem.
Steps, explained.
1.  Read the handler. Note what it catches and what it returns or raises today, so the API's error behavior does not change.
2.  Define the logger the standard way, once per module.
3.  Log with the traceback and chain the exception. raise ... from exc preserves the original as __cause__.
4.  Sweep for the same mistake elsewhere. The audit found one instance; there may be more.
5.  Test with a forced failure.
The prompt.
TASK 3: Define logger and preserve the original cause in inference errors

Context
backend/app/model_inference.py calls logger in an exception handler but never defines or
imports it. A failure there raises NameError and hides the real error.

Do this in order
1. Read the exception handler and describe, before editing, what it catches and what the
   caller currently receives (exception type or return value).
2. Add `import logging` and `logger = logging.getLogger(__name__)` at module level, unless the
   repository already has a shared logging helper; if it does, use that and tell me.
3. In the handler, log with logger.exception(...) and re-raise using `raise <existing or new
   error type> from exc`. Do NOT change the error type or message the API returns to clients.
   If no suitable error type exists, define InferenceError(RuntimeError) in the same module.
4. Search every Python file under backend/ and scripts/ for modules that call `logger.` but do
   not define it. Fix each with the same pattern and list them.
5. Tests: monkeypatch the model call to raise ValueError("boom"); assert the raised error's
   __cause__ is that ValueError, and use caplog to assert one error record was logged.

Do not change inference behavior on the success path.
Check. The new test must fail if you delete the logger definition. Confirm the API's error response shape did not change.
Watch for. Swallowing the exception, or changing what clients receive.
Prompt 4: one input-domain contract
Goal. One truthful description of what a model was trained on, used everywhere a message about resolution is produced.
Audit evidence. The dataset card says 32x32, checkpoint metadata defaults to training_resolution=224, and the user warning says 224px. A test expecting 32x32 fails because the implementation says 224px. Note which side is wrong: the test is right and the implementation is misleading, because upsampling to 224 does not create detail.
Steps, explained.
1.  Read all four places that state a resolution: the dataset card in prepare_cifake_images.py, the preprocessor default in preprocessing.py, the checkpoint metadata, and the warning code.
2.  Separate two ideas. source_resolution is the native size of the training images (32 for CIFAKE). model_input_size is the tensor size after resizing (224). The old training_resolution blurred them together.
3.  Create one contract object built from checkpoint metadata, and let it generate both the in-domain decision and the message.
4.  Store the fields in new checkpoints through the safe writer from prompt 1, and let the migration script add them to old ones.
5.  Fix the implementation, not the test.
6.  Expose in_domain and warning in the API response as additive fields so existing clients keep working.
The prompt.
TASK 4: One input-domain contract for resolution

Context
Three places disagree: the CIFAKE dataset card says image_dimensions 32x32; checkpoint metadata
defaults training_resolution=224; the inference warning checks the upload short side against
224 and says "224px". The test
test_cifake_checkpoint_is_inconclusive_for_high_resolution_upload expects a message mentioning
32x32 and currently fails. The TEST is correct; fix the implementation.

Do this in order
1. Read prepare_cifake_images.py, backend/app/preprocessing.py, backend/app/model_inference.py,
   the checkpoint metadata keys, and the failing test. Summarize where each resolution value
   comes from before editing.
2. Create backend/app/input_contract.py with a frozen dataclass InputContract(source_resolution,
   model_input_size, task) and:
   - from_meta(meta): builds it from checkpoint metadata and raises a clear error if
     source_resolution is missing (do not guess it);
   - in_domain(width, height): True when the upload's short side is at most
     source_resolution * DOMAIN_SIDE_FACTOR. Put DOMAIN_SIDE_FACTOR in one named constant with a
     comment saying it is provisional and must be chosen from validation data. Do not tune it;
   - warning(width, height): None when in domain; otherwise a message that states the upload
     size, the source resolution (for example 32x32) and the model input size (for example
     224x224), and says the result is inconclusive.
3. Make inference, the API response and the preprocessor read these values from the contract,
   not from separate constants. Rename the old training_resolution key to model_input_size and
   add source_resolution wherever checkpoint metadata is written (use save_checkpoint from
   Task 1). Training scripts must receive source_resolution from the dataset card or an
   argument. Do not hardcode 32 globally: the value belongs to each dataset and checkpoint.
4. Extend scripts/migrate_checkpoint.py with --set-meta key=value (integers only) so an
   existing checkpoint can gain source_resolution. Do not run it.
5. Add `in_domain` and `warning` to the analyze response. Do not remove or rename existing
   response fields.
6. Tests: unit tests for in_domain and the message text; update the API test so it asserts the
   32x32 wording. Do not weaken any assertion. Finally search for any remaining "224px" text and
   report it.
Check. The fourth failing test passes without being edited. Read the exact warning text and make sure a non-expert would understand it.
Watch for. A weakened test, a global 32 constant, or a contract that silently assumes a value when metadata is missing.
Part B: training and evaluation pipeline fixes (prompts 5 to 8)
These make the training code do what it claims and make evaluation honest. None of them retrains a model, and each one tells the assistant explicitly not to.
Prompt 5: make the RGB model factory honest
Goal. The factory builds only architectures that really work, rejects options it cannot honor, and inference stops choosing between "native size" and "resized" based on a stray attribute.
Audit evidence.
• build_model(use_adaptive_pool=True) reads model.layer4[-1].proj.conv1, which does not exist: AttributeError: 'BasicBlock' object has no attribute 'proj'.
• Adding a global_pool attribute would not change ResNet-18's forward path, yet inference treats the mere presence of global_pool as permission to pass source-size images.
• AdaptiveResNet18 calls an undefined _initialize_weights() and changes channels and strides without projection shortcuts, so it cannot work as written.
• model_type and width_multiplier are accepted but ignored.
The decision this prompt makes for you. The audit's own guidance is to remove or fully implement unsupported architectures, and to avoid feeding arbitrary native-size uploads to the current model. Implementing an adaptive network would invite exactly that. So this prompt removes the adaptive path from use and keeps one supported, tested architecture.
Steps, explained.
1.  Map every use of use_adaptive_pool, model_type, width_multiplier, global_pool and AdaptiveResNet18, including configs and scripts.
2.  Define the supported set (standard ResNet-18 for now) in one place.
3.  Reject, do not ignore. An unsupported model_type, or a width_multiplier other than 1, raises a clear error. Silent ignoring is how a report ends up describing a model that was never trained.
4.  Remove the native-size branch from inference. Inference always applies the same transform used in training, at the model's input size.
5.  Measure instead of assuming. The assistant runs the stock model at a few input sizes and reports what really happens to memory and output shape. That informs prompt 11.
6.  Leave the adaptive class file in place but unused and clearly marked, because you keep pending source changes and the audit tells you not to delete by guesswork.
The prompt.
TASK 5: Make the RGB model factory honest

Context
- build_model(use_adaptive_pool=True) in backend/training/rgb_baseline.py accesses
  model.layer4[-1].proj.conv1, which does not exist in TorchVision ResNet-18.
- Inference treats the presence of a global_pool attribute as a signal to pass source-size
  images, but nothing wires that attribute into the forward pass.
- AdaptiveResNet18 calls an undefined _initialize_weights() and has no projection shortcuts.
- model_type and width_multiplier are accepted but ignored.
We are NOT implementing an adaptive model. We keep one supported architecture and fixed-size
inputs.

Do this in order
1. Search for every use of use_adaptive_pool, model_type, width_multiplier, global_pool and
   AdaptiveResNet18 (code, scripts, configs, tests). List them before editing.
2. In rgb_baseline.py define SUPPORTED_ARCHITECTURES = ("resnet18",) and make build_model:
   - raise ValueError for any model_type not in that tuple;
   - raise ValueError if width_multiplier is anything other than 1 (or None);
   - remove the use_adaptive_pool parameter. If callers still pass it, raise a clear error
     that names the removed option instead of ignoring it;
   - keep pretrained as a parameter; tests must use pretrained=False (no network).
3. Remove the global_pool / native-size branch from the inference path. Inference must always
   resize to the input size from the checkpoint contract (Task 4) with the same transform as
   training and validation.
4. Do not delete the AdaptiveResNet18 file. Add a module docstring line saying it is unused and
   known to be incomplete, and make sure nothing imports it.
5. Write a throwaway script under /tmp (not in the repo) that builds the model with
   pretrained=False and runs one forward pass at 32, 224 and 448 pixel inputs with batch size 1,
   printing output shape and peak process memory. Report the numbers to me. Do not commit it.
6. Tests: build_model("resnet18") works and a forward pass at the contract input size returns the
   expected output shape; unsupported model_type, width_multiplier=2 and use_adaptive_pool each
   raise a clear error; no module in backend/ imports AdaptiveResNet18.

Do not retrain anything. Do not change the output head or the number of classes.
Check. Search for .proj and global_pool across the code; neither should remain on a live path. Read the memory numbers the assistant reports.
Watch for. Scope creep into building a new adaptive network, or an error message that only says "unsupported" without naming the option.
Prompt 6: normalize pixels exactly once
Goal. Augmented and standard training inputs have identical scale, and that scale matches validation and inference.
Audit evidence. apply_resolution_augmentation returns an already-normalized tensor. RGBManifestDataset then converts it to an array and divides by 255 again, so augmented samples are on a different scale from the ImageNet-normalized validation and inference path.
Steps, explained.
1.  Trace both paths end to end inside the dataset, from file to tensor.
2.  Fix the contract. Augmentation is image in, image out (no scaling or normalization). One shared final transform does resize, conversion to a 0 to 1 tensor, and normalization, and is used by training, validation and inference alike.
3.  Change the helper's return type and update every caller.
4.  Test equivalence. With augmentation neutral, the augmented path must produce exactly the same tensor as the standard path. That one test catches the whole class of bug.
The prompt.
TASK 6: Normalize pixels exactly once in the augmentation path

Context
apply_resolution_augmentation (backend/app/resolution_augmentation.py) returns an
already-normalized tensor. RGBManifestDataset (backend/training/rgb_baseline.py) then converts it
to an array and divides by 255 again, so augmented inputs are on a different scale from the
standard ImageNet-normalized path used for validation and inference.

Do this in order
1. Trace and describe, before editing, the full path from image file to model input for (a) the
   standard path and (b) the augmented path.
2. Define one shared final transform in backend/app/preprocessing.py (reuse the existing one if
   there is one): resize to the model input size from the contract, convert to a float32
   tensor in [0,1], then normalize with the ImageNet mean and std. Training, validation and
   inference must all call this same function.
3. Change apply_resolution_augmentation so it takes and returns a PIL image: it only augments.
   It must not scale, normalize or convert to a tensor. Update every caller.
4. In RGBManifestDataset remove any division by 255 or second normalization.
5. Tests (synthetic images only, no dataset files):
   - with augmentation configured as a no-op, the augmented path output equals the standard
     path output (torch.allclose);
   - an all-white image yields (1 - mean) / std per channel on both paths;
   - output dtype is float32 and shape is (3, S, S) where S is the contract input size.
6. Do not change augmentation strength, probabilities or any hyperparameter.
Check. The equivalence test must fail on the original code. Also confirm validation and inference call the same transform function.
Watch for. An assistant that "fixes" the dataset by removing normalization from the standard path instead, which would break inference.
Prompt 7: repair the training wrapper without running it
Goal. scripts/train_with_resolution_augmentation.py finds the repository correctly, accepts real on and off switches, and runs every stage it advertises.
Audit evidence.
• Root is computed as Path(__file__).parent.parent.parent, one level above the repository for a script in scripts/.
• --use-adaptive-pool and --resolution-augmentation use store_true with default True, so they cannot be turned off.
• The default requests adaptive pooling, which hits the model-builder error.
• train_rgb_baseline() calls sys.exit(), so FFT and fusion training never run.
• model_type and width_multiplier are accepted but ignored.
Steps, explained.
1.  Fix the root to the repository directory, and use the interpreter that is already running instead of guessing a virtual-environment path.
2.  Use real boolean switches with explicit defaults, and drop the adaptive-pool option entirely (prompt 5 removed it).
3.  Make stage functions return exit codes and let only main() decide to stop. A helper that calls sys.exit() cannot be composed.
4.  Add --dry-run. You are not allowed to retrain, so the proof that all stages are reachable is printing the commands.
5.  Test with a mocked subprocess.
The prompt.
TASK 7: Repair scripts/train_with_resolution_augmentation.py (do NOT run any training)

Context
- Project root is computed with Path(__file__).parent.parent.parent, one directory above the
  repository for a script in scripts/. The venv path and subprocess working directory are wrong.
- --use-adaptive-pool and --resolution-augmentation are store_true with default True, so they
  cannot be disabled.
- train_rgb_baseline() calls sys.exit() after its subprocess returns, so the FFT and fusion
  stages in main() are never reached.
- model_type and width_multiplier are accepted but ignored.

Do this in order
1. Read the script and list each stage it runs and the exact subprocess command each builds.
2. Compute the repository root as Path(__file__).resolve().parents[1]. Run subprocesses with
   sys.executable (not a guessed .venv path) and cwd=repository root.
3. Remove --use-adaptive-pool. Replace --resolution-augmentation with
   argparse.BooleanOptionalAction (so --no-resolution-augmentation works) and make the default
   False until I say otherwise.
4. Pass --model-type through to the training command only if backend.training.rgb_baseline
   accepts it; reject width_multiplier values other than 1 with a clear message, matching
   Task 5.
5. Make every stage function return its subprocess return code and never call sys.exit().
   Only main() decides: stop at the first non-zero code and exit with it; otherwise continue
   through RGB, FFT and fusion in order.
6. Add --dry-run: print every command that would run, in order, with the working directory, and
   run nothing.
7. Tests with subprocess.run mocked: dry run prints three stages in order; a failing RGB stage
   stops the run and returns its code; a passing RGB stage proceeds to FFT and fusion; the
   repository root equals the folder that contains scripts/.
8. Run the script ONLY with --dry-run and show me the output. Never start training.
Check. Read the dry-run output yourself and confirm three stages and correct paths.
Watch for. The assistant running the real training "to verify", which the rules forbid and which could overwrite experiment artifacts.
Prompt 8: remove evaluation leakage and report honest metrics
Goal. No baseline or threshold is ever fitted on test data, and reports carry the metrics needed to judge shifted or imbalanced data.
Audit evidence.
• evaluate.py fits its "trivial baseline" LogisticRegression on the test labels and then scores the same examples.
• Checkpoints are chosen by validation accuracy and reported at a fixed 0.5 threshold.
• The audit asks for balanced accuracy, precision, recall, F1, ROC-AUC, PR-AUC, per-domain results and calibration, with any threshold chosen on validation data only.
• external_evaluation_summary.json is empty, and the 20-image external set is too small to support its 95 to 100 percent claims.
Steps, explained.
1.  Fix the baseline first, because every comparison depends on it.
2.  Create one metrics module so every report computes the same numbers the same way.
3.  Separate choosing a threshold from using it. A function picks the threshold from validation scores; evaluation only receives it.
4.  Make score direction explicit. Define the score as the probability of fake, and raise a visible warning when AUC is far below 0.5, which usually means labels or direction are inverted rather than that the model is merely weak.
5.  Add confidence intervals so a 20-image result visibly looks uncertain.
6.  Never overwrite saved reports. New output goes to a new path.
The prompt.
TASK 8: Remove test-set leakage and report honest metrics (do NOT retrain or overwrite reports)

Context
backend/training/evaluate.py fits its trivial-baseline LogisticRegression on the TEST labels and
then scores the same test examples. Thresholds are fixed at 0.5. Reports lack balanced accuracy,
precision/recall/F1, PR-AUC, calibration, per-group results and confidence intervals.

Do this in order
1. Read evaluate.py and the JSON report layout it writes. List every metric key currently
   written. Keep those keys so existing consumers do not break; add new keys beside them.
2. Fix the baseline: it must be fitted on the training split only and evaluated once on the
   held-out split. If the function currently receives only test data, change its signature to
   receive train and test data and update callers.
3. Create backend/training/metrics.py using scikit-learn (already installed; do not install
   anything) with functions for: confusion matrix, accuracy, balanced accuracy, precision,
   recall, F1, ROC-AUC, PR-AUC, Brier score, expected calibration error (10 bins), and a
   bootstrap confidence interval (1000 resamples, fixed seed) for accuracy and ROC-AUC.
4. Add select_threshold(val_labels, val_scores, rule="balanced_accuracy") that uses VALIDATION
   data only. Evaluation functions take the threshold as an argument and must never choose one.
5. Make score direction explicit: scores are P(label_name == "fake") and label 1 means fake.
   If ROC-AUC on a split is below 0.4, add a field score_direction_warning to that report that
   says labels or score direction may be inverted.
6. Add optional per-group metrics: accept a list of manifest columns (for example dataset,
   generator, resolution, compression) and compute metrics per value; skip columns that do not
   exist and say so.
7. Add --output so a report is written to a path I choose. Refuse to overwrite an existing file
   unless --force is passed. Do not touch evaluation_results/external_evaluation_summary.json.
8. Tests with synthetic scores: perfectly separable data gives AUC 1.0; random scores give
   about 0.5 with a wide interval on 20 samples; inverted scores give AUC near 0 and the
   warning; a mock proves the baseline fit receives only training data; the threshold is chosen
   on validation and merely applied to test.

Do not retrain any model. Do not regenerate or overwrite any existing report.
Check. On a tiny synthetic set the confidence interval should be wide, which is the point. Confirm the baseline code path never touches test labels before scoring.
Watch for. An assistant that re-runs evaluation over saved checkpoints and overwrites old reports, or a threshold chosen on the test split because that was the only split in scope.
Part C: before you retrain (prompts 9 and 10)
Retraining on data you do not understand just reproduces the problem. These two prompts find out why the FaceForensics++ models score below chance, and build manifests that make a fair split possible.
Prompt 9: diagnose the ROC-AUC below 0.5 (read-only)
Goal. A written diagnosis, with evidence, of why the FaceForensics++ results are worse than guessing.
Audit evidence. limited-clean records 46.5% accuracy and 0.344 ROC-AUC; limited-retrained records 28.5% and 0.058. The audit says AUC below 0.5 warrants checking label mapping, score direction, data provenance and split construction before drawing conclusions.
Why this matters. An AUC of 0.058 is not a weak model; it is a model that ranks almost perfectly in the wrong direction. That points to a bug in labels or score direction far more often than to a bad network. An AUC of 0.344 on a small test set, on the other hand, may be inside the noise.
Hypotheses the prompt tells the assistant to test, in this order.
1.  Label mapping. Any contradictory rows in the manifests (use the scanner from prompt 2).
2.  Score direction. Whether evaluation treats the probability of class 0 as the probability of fake, or uses a different class order from the model head.
3.  Sample size. Whether the confidence interval around 0.344 includes 0.5.
4.  Split construction. Whether frames from the same video or subject appear in both training and test.
5.  Provenance shortcut. Whether real and fake images differ in size or compression, so the model learned a dataset artifact that flips on the test set.
6.  Report mismatch. Whether the report was produced by the checkpoint and script version it claims.
Steps, explained. The assistant gathers facts first, then re-scores saved checkpoints on the saved test lists without changing anything, computes AUC in both directions, checks hash overlap between splits, and writes up evidence for and against each hypothesis. One hard limit: if a checkpoint fails the safe loader, the assistant must stop and say so, not bypass it. You migrate it with the script from prompt 1.
The prompt.
TASK 9: Diagnose why the FaceForensics++ reports show ROC-AUC below 0.5 (READ-ONLY investigation)

Context
Saved reports: limited-clean = 46.5% accuracy, ROC-AUC 0.344; limited-retrained = 28.5%
accuracy, ROC-AUC 0.058. An AUC this far below 0.5 usually means inverted labels or score
direction, not just a weak model. Find the cause with evidence. Change no existing file.

Rules for this task
- Output goes ONLY to a new file diagnostics/ff_auc_diagnosis.md and, if needed, a new
  read-only script scripts/diagnose_auc.py.
- Load checkpoints only with the safe loader from Task 1. If a checkpoint cannot be loaded
  safely, stop and tell me which one and why. Do not bypass the loader.
- Do not retrain, do not modify manifests, reports or checkpoints.

Investigate in this order and record evidence for and against each point
1. Locate the manifests, checkpoints and saved reports for limited-clean and
   limited-retrained. List their paths, split sizes and label counts.
2. Label mapping: run the validation from Task 2 on these manifests. Report any row where
   label_name and label disagree, and count them per split.
3. Score direction: read evaluate.py and the report writer. State exactly which model output
   index or probability is used as the score for the positive class, and what the model
   head's class order is. Then re-score the saved test list with the saved checkpoint and
   compute ROC-AUC twice: using P(class 1) and using P(class 0). Report both.
4. Sample size: report the number of test images per class and a bootstrap 95% confidence
   interval for accuracy and ROC-AUC (use backend/training/metrics.py from Task 8).
5. Split construction: compute SHA-256 of every file in train and test lists, report exact
   duplicate overlap between them, and report whether the manifests contain any subject,
   video or source group column and whether any group appears in more than one split.
6. Provenance shortcut: for each class and split report image width, height, file format and
   mean bytes per pixel. Flag any large difference between real and fake.
7. Report mismatch: compare the numbers you re-computed with the saved report. State whether
   they agree and, if not, by how much.

Write diagnostics/ff_auc_diagnosis.md with: a table of the six hypotheses (supported,
refuted, or unclear), the evidence for each, a single most likely cause with a confidence
level (low, medium or high), and what I should do next. Do not apply any fix.
Check. If AUC in one direction is far above 0.5 and far below in the other, the cause is direction or labels, and the saved reports describe a bug rather than a model. Do not quote those reports again until the cause is fixed and re-evaluated.
Watch for. The assistant concluding "the model is bad" without testing direction, or fixing the bug inside this task. A diagnosis and a repair should be separate reviewed changes.
Prompt 10: provenance-rich manifests and grouped splits
Goal. Manifests that record where each image came from, catch duplicates and corrupt files, and make it impossible to split related images across train and test.
Audit evidence. CIFAKE has no source or identity grouping. The audit asks every task to record dataset, version, source, access terms, acquisition date, label mapping, original dimensions, compression, generator or manipulation method and a grouping key, to detect corrupt images and exact and perceptual duplicates, and to split by subject, source video, original image or generation lineage, never by individual crops or frames. The external test set must never be used for training, augmentation, calibration, threshold or checkpoint selection.
Steps, explained.
1.  Define a manifest version 2 schema in code, with required and optional columns, rather than in a document nobody enforces.
2.  Build manifests with a script that computes what it can (hash, size, format, decodability) and takes the rest (source, access terms, group key) from metadata you supply. The assistant must not invent licence or access information.
3.  Find duplicates. Exact duplicates by hash; near duplicates by a simple perceptual hash, reported as candidate pairs for you to review, never deleted automatically.
4.  Split by group. A split function guarantees no group appears in two splits, and records honestly when group information is unavailable.
5.  Guard the external set. Training code refuses manifests whose role is external.
6.  Validate read-only. A validator fails loudly on schema errors, label contradictions, hash overlap between splits, group overlap, and missing access terms.
The prompt.
TASK 10: Manifest schema v2, duplicate detection and grouped splits (no data changes)

Context
The audit requires per-task manifests that record provenance, detect corrupt and duplicate
images, and split by source group (subject, source video, original image, generation lineage)
rather than by individual image or frame. External test data must never be used for training,
augmentation, calibration, threshold selection or checkpoint selection. CIFAKE has no grouping
metadata.

Rules for this task
- Write new manifests only under a NEW top-level directory manifests_v2/. Never edit or
  regenerate existing manifests. Do not download or move any images.
- Never invent access terms, licences, versions or group keys. Those come from a metadata file
  I provide; if a required value is missing, the validator must fail, not fill a default.

Do this in order
1. Read the existing manifest columns and every place they are consumed. Summarize them.
2. Create backend/training/manifest_schema.py defining required columns: path, label,
   label_name, task (ai_generated_vs_real or face_manipulation), dataset, dataset_version,
   source, access_terms, acquired_on, role (train, val, test or external), group_key,
   group_key_quality (real or unavailable). Optional: width, height, format, sha256,
   generator_or_method, compression_note. Keep the existing columns working.
3. Write scripts/build_manifest.py: input is an image folder plus a metadata CSV that maps
   files or folders to the values above; it computes sha256, width, height, format and
   decodability itself, and writes the manifest to manifests_v2/. Corrupt or unreadable files
   are listed in a separate report file and excluded from the manifest.
4. Write scripts/find_duplicates.py (read-only): exact duplicates by sha256; near duplicates by
   a 64-bit difference hash computed with Pillow only (no new package), grouped into buckets
   to avoid comparing every pair, flagged when the Hamming distance is 4 or less. Output a
   report of candidate pairs. Never delete or modify images.
5. Write backend/training/splits.py with grouped_split(manifest, group_col, ratios, seed,
   stratify_col=None) built on scikit-learn group splitters. It must guarantee that no group
   appears in more than one split. If group_key_quality is unavailable for any row, it must
   still run but add a split_warning field to its output and print that leakage between
   related images cannot be ruled out.
6. In the manifest reader used for training, raise an error if any row has role=external.
7. Write scripts/validate_manifest.py (read-only) that checks: required columns present; label
   mapping (reuse Task 2); non-empty access_terms and source; no sha256 shared between
   different roles; no group_key shared between different roles; every role present as
   expected. Exit code non-zero on any violation and print each one.
8. Tests with tiny synthetic images created in a temporary directory: grouped split never
   puts a group in two splits; a duplicate pair across train and test is flagged by the
   validator; a corrupt file is excluded and reported; an external row is rejected by the
   training reader; missing access_terms fails validation.
Check. Run the validator on a small manifest you build by hand, once clean and once with a deliberately planted duplicate across splits; the second must fail.
Watch for. Default values quietly filling in access terms, an automatic deletion of "duplicates", or a split function that falls back to a random per-image split without saying so.
Part D: new training and release (prompts 11 to 13)
These prompts only make sense once prompts 1 to 10 are merged and you hold real high-resolution data that you are allowed to use. They are where the model can actually improve, and where the rules about training change, so each states its own exceptions.
Prompt 11: compare fixed input sizes
Goal. Choose a fixed input size (for example 224, 384 or 448) from validation evidence and measured cost, not from habit.
Audit evidence. The audit recommends starting with fixed sizes, choosing by held-out validation and resource measurements, preserving aspect ratio consistently, applying realistic class-independent JPEG, resize, blur and noise augmentation to the original high-resolution images, and then using the same final transform in validation and inference. High-resolution inference helps only if training includes genuine high-resolution detail.
Important limits.
• This prompt needs manifests from prompt 10 containing real high-resolution images. With CIFAKE alone, a bigger input size adds cost and no information.
• The assistant writes the experiment runner and proves it with a dry run. You launch the long training run yourself, so you control compute and can stop it.
• The external set stays untouched. Selection uses validation data only; the internal test set is read once at the end.
Steps, explained.
1.  Fix the aspect-ratio policy once. For example resize the shorter side then take a deterministic centre crop for evaluation. The same policy runs in training, validation and inference.
2.  Make augmentation class-independent. The same distribution of compression, resizing, blur and noise is applied to real and fake images. If only fakes are compressed, the model learns compression, not forgery.
3.  Run identical settings per size with several seeds, so a difference between sizes is larger than the difference between seeds.
4.  Record cost. Time per epoch, peak memory and inference latency per image, because the right answer depends on what you can afford to serve.
5.  Choose by validation, then confirm once. Report the internal test result a single time for the chosen size.
The prompt.
TASK 11: Fixed input-size comparison runner (write and dry-run only; I will launch training)

Context
We will compare model input sizes 224, 384 and 448 using manifests from manifests_v2/ that
contain genuine high-resolution images. This task AUTHORIZES writing training code but NOT
starting a real training run. All earlier standing rules still apply.

Rules for this task
- Use only manifests that pass scripts/validate_manifest.py. Training code must refuse
  role=external (Task 10). External data is never used for anything in this task.
- Select the size using VALIDATION metrics and measured cost only. Read the internal test split
  once, at the very end, for the chosen size.
- Use the preprocessing function from Task 6 and the checkpoint writer from Task 1. Save the
  input contract fields in checkpoint metadata.

Do this in order
1. Read the current training entry points and summarize how an experiment is configured.
2. Create experiments_config/size_comparison.yaml (or the repository's existing config format)
   with: sizes [224, 384, 448]; seeds [1, 2, 3]; manifest paths; architecture resnet18;
   pretrained true; one aspect-ratio policy (resize the shorter side to S, then centre crop
   S x S for validation and inference; random crop for training); batch size per size chosen
   to fit memory, noted in the file; early stopping on validation balanced accuracy.
3. Implement class-independent augmentation (JPEG quality range, downscale-then-upscale,
   Gaussian blur, Gaussian noise) in backend/app/resolution_augmentation.py. The probabilities
   and ranges must be identical for both classes and must be read from the config. Apply it to
   the ORIGINAL image before the shared final transform.
4. Write scripts/run_size_comparison.py that, for each size and seed, trains, selects the best
   epoch by validation balanced accuracy, picks a threshold on validation data using
   select_threshold (Task 8), and writes a result row: size, seed, validation metrics with
   confidence intervals, seconds per epoch, peak GPU or process memory, and inference latency
   per image. Results go to a new directory size_comparison_runs/ (never into experiments/).
5. Add --dry-run that prints the planned runs, resolved paths and settings and runs nothing.
   Add a unit test that the augmentation parameters applied to real and fake images come from
   the same config values.
6. Add scripts/summarize_size_comparison.py that reads the result rows and prints mean and
   standard deviation per size and a recommendation line that states the trade-off. It must
   not read the internal test split.
7. Open question to ask me before coding: the input contract has source_resolution, which was
   a single number for CIFAKE. For variable-resolution training data propose how to represent
   it (for example minimum and median source side) and wait for my answer.
8. Run the script ONLY with --dry-run and show me the output.
Check. The dry run should list nine runs (three sizes by three seeds) with the paths you expect. Confirm the summary script does not open the test split.
Watch for. Different augmentation for real and fake, a threshold picked on the test split, results written into experiments/, or the assistant starting training on its own.
Prompt 12: separate the two tasks
Goal. AI-generated versus real and manipulated face versus authentic face are never trained, stored or served as one binary problem unless you design it that way.
Audit evidence. The repository models two different problems, and pooling them into one binary task needs a deliberate label taxonomy. Train and report them separately, or design a multi-class model with a matching API contract.
This prompt chooses the first option because it is the smaller change and keeps each result interpretable.
Steps, explained.
1.  Make the task a required property of manifests (from prompt 10) and of checkpoints (through the contract).
2.  Refuse mixed manifests. Training takes a --task and rejects a manifest containing more than one.
3.  Add a small registry that maps each task to its checkpoint, contract, label map and threshold.
4.  Let the API name the task with a default that preserves today's behavior, so existing clients do not break, and return the task in the response.
5.  Test the mismatches, because they are the realistic failure: a face-manipulation checkpoint loaded for the AI-generated task.
The prompt.
TASK 12: Keep the two detection tasks separate

Context
The repository handles two different problems: ai_generated_vs_real (currently CIFAKE) and
face_manipulation (FaceForensics++ and ForgeryNet). They must not be pooled into one binary
model without a deliberate label taxonomy. We are keeping them as separate single-task models.

Do this in order
1. Find every place that assumes a single task: training entry points, evaluation, the model
   registry or loader, the API analyze endpoint and its response schema. Summarize them.
2. Make `task` a required field in checkpoint metadata and in the InputContract (Task 4).
   Loading a checkpoint without it must fail with a clear message.
3. Add a --task argument to the training and evaluation entry points. If a manifest contains
   more than one task value, refuse to run and print the counts.
4. Create backend/app/model_registry.py mapping each supported task to: checkpoint path (read
   from configuration, not hardcoded), InputContract, label map and decision threshold. Loading
   a checkpoint whose meta task differs from the requested task must raise an error.
5. In the analyze endpoint accept an optional `task` parameter. If omitted, use the task of the
   currently configured default checkpoint, so existing clients keep working. Add `task` to the
   response as a new field; do not remove or rename existing fields.
6. Tests: mixed-task manifest rejected; checkpoint without task rejected; task mismatch
   rejected; omitted task uses the default; unknown task returns a clear 4xx error; response
   includes task.

Do not change any model weights or training hyperparameters.
Check. An existing API client that sends no task must behave exactly as before.
Watch for. A hidden default that quietly serves the wrong task, or a registry that hardcodes checkpoint paths.
Prompt 13: the release gate
Goal. A candidate checkpoint reaches production only if it passes a written, automated checklist, and the checklist's result is stored beside it.
Audit evidence. The audit says to integrate and release only a verified checkpoint: load architecture and preprocessing from explicit metadata, keep training and serving transforms identical, mark out-of-domain images honestly, add registry and API tests for each task, architecture, input shape, label order and safe load, and run the full suite plus an independent external evaluation before changing the configured production checkpoint.
Steps, explained.
1.  Turn each audit requirement into a pass or fail check in one script, so the decision is not a mood.
2.  Make the thresholds your decision, not the assistant's. Minimum external set size and minimum performance are arguments you must supply. As a guide, an accuracy near 90% measured on 200 images per class has a 95% interval of roughly plus or minus 4 points, so 20 images per class cannot support strong claims.
3.  Write a release report next to the checkpoint, with the exact versions, hashes and results that justified it.
4.  Never switch production automatically. The script reports; a person edits the configuration.
The prompt.
TASK 13: Release gate script for candidate checkpoints (report only; never switch production)

Context
A checkpoint may become the configured production checkpoint only if every gate below passes.
The script reports; it must never edit configuration or change which checkpoint the API uses.

Do this in order
1. Create scripts/release_check.py taking: --checkpoint PATH, --task TASK,
   --internal-report PATH, --external-report PATH, --min-external-per-class N (required, no
   default), --min-balanced-accuracy X (required, no default) and --output PATH.
2. Implement these gates, each producing PASS or FAIL with a reason:
   a. Safe load: load_checkpoint (Task 1) succeeds.
   b. Metadata complete: architecture, preprocessing, label_map, dataset versions, seed,
      decision threshold, and the InputContract fields including task.
   c. Label map equals real=0, fake=1.
   d. Threshold provenance: the metadata states the threshold was chosen on validation data.
   e. Manifests: the training manifests passed validate_manifest.py and contain no external rows.
   f. Internal report exists and includes balanced accuracy, precision, recall, F1, ROC-AUC,
      PR-AUC, calibration and bootstrap confidence intervals, with no score_direction_warning.
   g. External report exists, comes from a different file than the internal report, has at
      least N images per class, and its balanced accuracy lower confidence bound is at least X.
   h. Per-group breakdown present (dataset, generator or method, resolution, compression) in
      at least the columns that exist in the manifests; list any missing column.
   i. Baseline present and fitted on training data only.
   j. Serving transform equals the training and validation transform (compare the shared
      function and its parameters from metadata).
   k. Full test suite passes (run pytest -q and capture the counts).
3. Write the full result to the --output Markdown file including the checkpoint SHA-256, task,
   contract, metrics, dates and the commit hash. Exit with a non-zero code if any gate fails.
4. Add API and registry tests for each task, architecture, input shape, label order and safe
   checkpoint load, if they do not already exist.
5. Tests for the script itself using tiny synthetic checkpoints and reports: each gate fails
   when its condition is broken and passes otherwise.

Do not edit .env, configuration files or the registry to point at any checkpoint.
Check. Break one condition deliberately (for example an external report with 10 images per class) and confirm the script fails with a clear reason.
Watch for. Default thresholds that make the gate pass easily, or a script that quietly rewrites the configured checkpoint path.
Part E: storage layer (prompts 14 to 19)
These wrap the earlier guide, "Hybrid Storage Implementation Guide: Deepfake Detector Backend", so its code is not repeated here. Each prompt tells the assistant to implement specific phases of that guide, with the changes that your audit work has made to the plan.
Do not start Part E until prompts 1 to 4 are merged. The storage layer records which checkpoint and input contract produced each result. If the checkpoint cannot be loaded safely or the contract is not defined, you would be recording unreliable data.
How to use a Part E prompt
1.  Open a fresh session and paste the standing rules from the start of this document.
2.  Paste the prompt below.
3.  Save the storage guide in your repository as docs/hybrid_storage_guide.md (download it from its document as Markdown). Wherever a prompt says the guide is pasted below it, read it from that file instead, and add one line under the prompt: Read phases N from docs/hybrid_storage_guide.md and treat it as the source of truth. A file is more reliable than pasting thousands of lines, and the assistant can re-read it.
4.  When the assistant finishes, run the exit criteria listed for those phases yourself.
Changes since the storage guide was written
Every prompt in this part includes these, because they supersede parts of the guide.
• Reuse, do not duplicate. The guide defines InputContract and checkpoint saving inside Gate 0. They now exist from prompts 1 and 4, so the assistant must import them and not create second copies.
• Task. model_versions.task takes its value from the checkpoint's task field (prompt 12), not a hardcoded string.
• No installs. The assistant lists the packages it needs; you install them, run the vulnerability audit, and give back pinned versions.
• No containers. The assistant writes the compose file and tells you the commands; you start the services.
• Fixes already found in review. Artifacts are loaded with selectinload (async code cannot lazy-load), Alembic runs from backend/ with prepend_sys_path = .., the compose migrate service uses working_dir: /srv/backend, and the engine has explicit connection and command timeouts.
Existing storage code in your repository
When the assistant ran prompt 14 it found code this document did not know about: backend/app/database.py with six tables (predictions, model_results, task_detections, model_performance_logs, system_metrics, audit_logs), a synchronous db_session.py, a config.py with a Settings dataclass, and the two original outline files (HYBRID_ARCHITECTURE_IMPLEMENTATION.md and IMPLEMENTATION_STEPS.md). Those outline files are the original plan, not the guide. These decisions keep the new work safe next to the old:
• The guide's four tables are model_versions, analyses, artifacts and audit_log. Tell the assistant this explicitly if it has not read the file.
• Do not replace, rename or drop any existing table. Build the new package beside the old one in backend/app/db/, leave database.py and db_session.py untouched, and move callers over in a separate later task.
• Keep config.py. Add settings.py next to it. Once the new settings are proven, config.py can re-export from them.
• Limit what Alembic manages. The existing tables were probably created without Alembic, so autogenerate would propose dropping them because they are missing from the new metadata. In env.py, add an include_object filter so Alembic sees only the four new tables.
• Decide about the old data later. Check whether the existing tables hold data worth keeping, and whether predictions should be copied into analyses, before any consolidation. Do not make that call inside prompt 14.
• Compose file. The development file starts PostgreSQL and MinIO only; Redis arrives with prompt 18. Check for port clashes with the existing docker-compose.yml, and use a different host port if PostgreSQL already runs on 5432.
Prompt 14: foundation (guide phases 1 to 3)
Covers. Settings and secrets, the four tables, async sessions and migrations, including the append-only audit log trigger and the two database roles.
TASK 14: Storage foundation (settings, schema, async session, migrations)

Source of truth
Implement phases 1, 2 and 3 of the "Hybrid Storage Implementation Guide", pasted below this
prompt. Where the guide and the repository disagree, tell me before choosing.

Overrides to the guide
- Do not install packages. List every package you need with its purpose; I will install them,
  run pip-audit and send you pinned versions for requirements.txt.
- Do not start Docker or any service. Write docker-compose.dev.yml and give me the commands.
- Do not create a second InputContract or checkpoint writer; import the ones from backend/app/
  input_contract.py and backend/training/checkpoint_io.py.
- model_versions.task must come from checkpoint metadata (it is an allowed value in the CHECK
  constraint: ai_generated_vs_real or face_manipulation).
- Settings must refuse default credentials when APP_ENV is not dev (guide section 1.4).
- Never open .env. Create .env.example with placeholders only and make sure .gitignore lists .env.
- Engine: include pool_pre_ping, pool_recycle, pool_timeout=10 and connect_args timeout=5,
  command_timeout=10 from the start.
- Alembic: use the async template, run from backend/, set prepend_sys_path = .. and read the
  database URL from Settings with % escaped as %%. Add the audit_log append-only triggers by
  hand in the first migration, with matching downgrade steps.

Do this in order
1. Read the repository layout and confirm where backend/app/db/ and backend/app/settings.py
   should live. Summarize before creating files.
2. Implement the guide's phase 1 files, then phase 2 models and response schemas, then phase 3
   session and Alembic setup. Stop after generating the first migration and let me review it
   before you write anything that depends on it.
3. Write tests that need no database: Settings validation (missing S3 credentials, default
   credentials rejected outside dev), and a metadata test that the four tables and their CHECK
   constraints exist.
4. List the commands I must run to apply and verify migrations (upgrade, downgrade, upgrade,
   attempted UPDATE on audit_log).

Definition of done: the guide's exit criteria for phases 1 to 3, with the commands I need to
run myself listed in order.
Check. Read the generated migration before applying it. Confirm CHECK constraints, the partial index and the triggers are all there.
Prompt 15: object storage (guide phase 4)
Covers. The storage interface, S3 and local implementations, upload validation, and bucket hardening notes.
TASK 15: Object storage layer

Source of truth
Implement phase 4 of the "Hybrid Storage Implementation Guide", pasted below this prompt.

Overrides and clarifications
- No installs and no containers (see Task 14 rules). If boto3 or Pillow is missing, tell me.
- There is NO silent fallback from S3 to local disk in staging or production. Local storage is
  selected only by configuration, for development and tests.
- Reuse the image validation already used by inference if it exists; do not create two
  different definitions of an acceptable image. Tell me which one you kept.
- The LocalStore must reject keys that resolve outside its root; add the test.
- Do not log presigned URLs anywhere.

Do this in order
1. Read the existing upload handling and describe it.
2. Implement base interface, S3 store, local store, build_store, image_info and settings
   additions.
3. Tests: LocalStore round trip and traversal rejection; inspect_image with a valid PNG, a
   text file renamed .png, an oversized file and a decompression-bomb-sized image header; key
   helper outputs. Write an S3Store test that uses a fake boto3 client (no network).
4. Write scripts/storage_roundtrip.py that does put, get, compare and delete against whichever
   backend the configuration selects. Do not run it against S3.

Definition of done: the guide's exit criteria for phase 4 that can be verified without services,
plus the commands I must run for the rest.
Check. Run the round-trip script against local storage and then against MinIO. Fetch a presigned URL from your own machine.
Prompt 16: persist predictions (guide phase 5)
Covers. Model-version registration at startup, the persistence service, and the /analyze change.
TASK 16: Persist analyses with provenance

Source of truth
Implement phase 5 of the "Hybrid Storage Implementation Guide", pasted below this prompt.

Prerequisites to verify first (stop and report if any is false)
- Checkpoints load only through load_checkpoint (Task 1).
- InputContract exists and is built from checkpoint metadata (Task 4).
- The analyze endpoint already returns in_domain and warning.

Overrides and clarifications
- The guide's run_inference and InferenceResult are placeholders. Use the repository's real
  inference function and result type; show me how you mapped them.
- Add a persistence_enabled setting, default false, that wraps the background task. With it
  off, behavior must be byte-for-byte what it was before.
- Persistence must never change the response status or body except for the added id field.
- model_versions is populated at startup from the checkpoint hash and contract. If the
  checkpoint fails the safe-load check, the app must refuse to start.
- Images are not retained by default (retain_uploads_default false). Do not add any code that
  stores or logs image bytes outside the storage interface.
- The background task opens its own session. Never pass the request session to it.

Do this in order
1. Read main.py, the analyze endpoint and the lifespan setup; summarize.
2. Implement repository functions, the persistence service and the endpoint change.
3. Tests as in guide section 9.4 using a fake inference function: provenance recorded,
   storage outage still returns 200, database outage still returns 200, invalid file returns
   422 and stores nothing, persistence_enabled=false stores nothing.
4. Tell me which tests need a running PostgreSQL and the exact commands to run them.

Definition of done: guide phase 5 exit criteria, and an unchanged response for existing
clients apart from the added id field.
Check. Switch persistence_enabled off and confirm existing clients see no difference. Then stop MinIO and Postgres in turn and confirm /analyze still answers.
Prompt 17: history, ownership, deletion and retention (guide phases 7 and 8)
Covers. Ownership-checked history endpoints, deletion on request, the retention job, and admin-read auditing.
TASK 17: History endpoints, ownership, deletion and retention

Source of truth
Implement phases 7 and 8 of the "Hybrid Storage Implementation Guide", pasted below this
prompt, including the selectinload correction in phase 7.

Overrides and clarifications
- Authentication: do NOT invent a real authentication system. Find how the repository
  authenticates today. If there is none, implement only the get_optional_user and
  get_current_user interface from the guide with the development-only stub, and say clearly
  that real authentication is still required before launch.
- Every query on analyses goes through the scoped() helper. Add a test that fails if a route
  reads analyses without it (for example by checking each route with two users).
- A record that belongs to someone else returns 404, never 403.
- Deletion removes files before the row; if file deletion fails the row stays and the call
  returns 502.
- Add metadata_retention_days to Settings and the admin-read audit entry in get_analysis.
- The retention job lives in scripts/retention_job.py, must be safe to run twice, and must
  write a retention.run_complete audit entry at the end. Do not schedule it.
- Do not write any privacy notice text as if it were legal advice; leave a clearly marked
  placeholder for counsel.

Do this in order
1. Read the existing routers and any auth code; summarize.
2. Implement queries, routes, deletion, the retention job and settings.
3. Tests: owner isolation, pagination with insertion between pages, invalid cursor returns
   400, delete removes row and files, delete with failing storage returns 502, retention job
   purges once and is idempotent, admin read is audited, audit_log update is rejected.
4. List the commands I must run for tests that need PostgreSQL.

Definition of done: guide phase 7 and 8 exit criteria that can be verified in tests, plus a
list of the manual ones (privacy notice review, logs checked for presigned URLs).
Check. Ask for a second user's record ID and confirm 404. Run the retention job twice against a test record and confirm the second run changes nothing.
Prompt 18: Redis (guide phase 6), only if measured
Covers. Rate limiting with a local fallback and an optional result cache.
Run this only after the duplicate-rate query from the guide shows a reason, or you run more than one API instance. Otherwise skip it.
TASK 18: Redis rate limiting and optional result cache

Source of truth
Implement phase 6 of the "Hybrid Storage Implementation Guide", pasted below this prompt.

Overrides and clarifications
- Redis is optional: if REDIS_URL is unset, the application must behave correctly with the
  local fallback limiter and no cache.
- Short timeouts (0.2 seconds) so a slow Redis never slows the API.
- Every key must have a time to live. Add a test that scans keys created in a test run and
  fails if any has none.
- No image bytes and no personal data in Redis, only counters and cached scores keyed by
  model_version_id and content hash.
- After adding the cache, update the /analyze code so it uses the score, visualizations and
  latency variables from the cache snippet, and keep persistence working on a cache hit.

Do this in order
1. Read the analyze endpoint as it is now and summarize how persistence is wired.
2. Implement the client, limiter, cache and endpoint integration.
3. Tests with a fake Redis client: 101st request returns 429 with Retry-After; Redis raising
   ConnectionError falls back to the local limiter; cache hit skips inference; cache keys
   include the model version.

Definition of done: guide phase 6 exit criteria.
Check. Stop Redis while sending requests; the API must keep answering.
Prompt 19: tests, containers, health and monitoring (guide phases 9 and 10)
Covers. The integration test environment, failure injection, the latency check, Dockerfile, health endpoints, metrics, backups and the orphan sweeper.
TASK 19: Test environment, containers, health checks and metrics

Source of truth
Implement phases 9 and 10 of the "Hybrid Storage Implementation Guide", pasted below this
prompt, including its corrections (working_dir for the migrate service, engine timeouts).

Overrides and clarifications
- Do not start containers or run load tests. Write everything and give me the commands.
- Health: /health/live and /health/ready as in the guide. Readiness fails ONLY when the model
  is missing; database, object store and Redis problems report "degraded" with HTTP 200.
  Keep the existing /health endpoint unchanged.
- Metrics: add prometheus-client counters from the guide and increment them at the points
  the guide lists. /metrics must not be exposed on a public route; document that it belongs on
  an internal network.
- Request IDs: add the middleware and read the ID from request.state in /analyze.
- The orphan sweeper must have a report-only mode that is the default.
- Backups: write the scripts and a restore-test procedure; do not run pg_dump against any
  real database.

Do this in order
1. Read the existing health route, test configuration and Dockerfile if any.
2. Implement tests and fixtures, health, metrics, request ID middleware, Dockerfile, compose,
   sweeper and backup scripts.
3. Write scripts/latency_check.py as in the guide and the exact commands for before-and-after
   measurements.
4. Summarize which tests need services and give the commands.

Definition of done: guide phase 9 and 10 exit criteria, with each one marked as verified by
test or as a manual step for me.
Check. Pause the database container and confirm /analyze still answers and /health/ready reports degraded, not unavailable.
Review, recovery and final re-audit
A coding assistant is fast and sometimes wrong in ways that look fine. This section is the safety net: what to do before you start, how to review each change independently, what to do when something goes wrong, and how to confirm at the end that the audit is actually closed.
Before the first prompt
The audit notes that your repository already has pending modifications and untracked files, and that data/, external_datasets/ and experiments/ hold evidence you must preserve. Those folders are likely untracked, which means git cannot restore them if a tool changes them.
[ ] Save your pending changes first, as a work-in-progress commit on a separate branch or as a full folder copy
[ ] Copy or snapshot data/, external_datasets/, experiments/ and evaluation_results/ somewhere outside the repository
[ ] Create a working branch for the audit fixes
[ ] Run pytest -q and save the output (the audit baseline was 61 passed and 4 failed)
[ ] Save the output of pip freeze, so you can detect an unwanted install later
[ ] Confirm the assistant has no access to your .env, or that its contents are not in the session
Rough effort
These are my estimates, including your own review time, and exclude data acquisition and long training runs.
Part
Prompts
Estimated working days
A: correctness blockers
1 to 4
1 to 2
B: pipeline fixes
5 to 8
2 to 3
C: diagnosis and manifests
9 to 10
2 to 4
D: new training and release
11 to 13
3 to 5, plus training time
E: storage layer
14 to 19
11 to 14, as estimated in the storage guide
Review prompt: run it in a fresh session after every task
An independent session has no stake in the earlier work, so it reviews more critically than the session that wrote the code.
REVIEW TASK (read-only: change no file)

Review the uncommitted changes for the task we just completed.
1. Run `git status` and `git diff`. List every changed file and flag any that the task did
   not name.
2. Check each standing rule: no edits to .env, data/, external_datasets/, experiments/ or
   evaluation_results/; no weights_only=False anywhere; no new dependencies; no deleted files.
3. For every behavior change, name the test that fails on the old code and passes on the new.
   If there is none, say so.
4. Look specifically for: silent fallbacks, swallowed exceptions, hardcoded paths or numbers,
   weakened or deleted assertions, and default values that hide missing data.
5. Run `pytest -q` and compare the counts with the baseline: [paste your baseline here].
6. End with a list of risks and anything you would not merge yet, ranked by severity.
When the assistant goes wrong
What you see
What it usually means
What to do
A test was weakened or an assertion removed
The assistant changed the test to match broken behavior
Revert that hunk and re-prompt: restore the assertion and fix the implementation
Files changed under a preserved folder
A rule was ignored
Restore from your copy, then re-run with the rule repeated at the top of the prompt
Training or evaluation ran
The assistant "verified" by running the real thing
Compare file modification times under experiments/ and evaluation_results/ against your snapshot, restore anything changed, and add "use only --dry-run" to the prompt
pip freeze differs from your saved output
A package was installed
Recreate the environment from your saved list and repeat the task with the no-install rule
The summary says "done" without test counts
Tests were not run, or results were summarized from memory
Ask for the pasted output of pytest -q
File or function names that do not exist in your repo
The assistant guessed
Ask it to show the search that found each name; the prompts require listing them first
Odd behavior late in a long session
Context has drifted
Start a fresh session with the standing rules and a short summary of what is merged
The assistant asks a question you did not expect
A prompt left a real decision open
Answer it, then add the answer to the prompt for next time
Final re-audit prompt
Run this after prompts 1 to 13 are merged. It turns the original audit into a checklist with evidence, so "fixed" means something you can read, not something you were told.
FINAL AUDIT (read-only except the new report file audit/final_audit.md)

Re-verify each finding of the original model and codebase audit against the CURRENT code.
For each, report FIXED, PARTIAL or OPEN with file and line evidence and the name of the test
that proves it. Do not take earlier summaries on trust; read the code.

Findings to verify
1. The adaptive RGB model can no longer fail on a missing .proj attribute, and no live code path
   builds it.
2. No code decides to pass native-size images because a global_pool attribute exists.
3. AdaptiveResNet18 is not imported or used anywhere.
4. Augmented and standard inputs are normalized exactly once and match.
5. Resolution warnings come from one input contract and mention the source resolution.
6. The training wrapper finds the repository root, has real on and off flags, and does not call
   sys.exit() from a stage helper. Verify with --dry-run only.
7. model_type and width_multiplier are either honored or rejected, never ignored.
8. Manifest validation rejects contradictory label names and numeric labels in every reader.
9. Checkpoints are written with built-in types and loaded only with weights_only=True.
10. The inference error path defines a logger and preserves the original cause.
11. The evaluation baseline is fitted on training data only.
12. Thresholds are selected on validation data only; reports include balanced accuracy,
    precision, recall, F1, ROC-AUC, PR-AUC, calibration and confidence intervals.
13. Training refuses external manifests; external data is not used for selection.
14. The two tasks are kept separate in manifests, checkpoints, registry and API.

Then run `pytest -q` and report the counts. Finish with a section called "Still unverified"
listing what no test can prove: real-world accuracy, behavior on high-resolution uploads,
performance on an independent external benchmark, and anything that depends on data we do not
have. Do not claim any accuracy figure.
What remains after every prompt is done
The prompts make the pipeline correct and its claims honest. They do not, by themselves, give you a detector you can trust on real uploads.
• Data. You still need legally obtained high-resolution real and fake images with provenance, and an independent external benchmark large enough to support a claim.
• Evidence. Until a candidate passes the release gate with a large external set, treat every accuracy number as unverified, including the CIFAKE ones.
• Compliance. Dataset licences and access terms, privacy notice, consent and retention need review by someone qualified.
• Authentication. The storage layer assumes an authentication mechanism you must supply.
• Operations. Monitoring, backups and incident handling work only once you have run them in your own environment.