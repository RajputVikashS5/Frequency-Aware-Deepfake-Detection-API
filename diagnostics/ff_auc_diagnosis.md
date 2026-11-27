# FaceForensics++ Low ROC-AUC Diagnosis

## Investigation status

This investigation stopped before checkpoint loading and re-scoring. The checkpoints required to reproduce the two named reports are absent from this workspace. No unsafe loading path or substitute checkpoint was used.

## Located artifacts and validation

| Item | Location / result |
|---|---|
| `limited-clean` checkpoint location documented by the repository | `experiments/rgb-baseline/faceforensicspp-c23-r2-v1-limited-clean/faceforensicspp-rgb-resnet18-best.pt` — absent |
| `limited-retrained` checkpoint | No checkpoint or documented path found. The expected `experiments/` directory is absent. |
| Saved `limited-clean` and `limited-retrained` report files | Not found. `reports/` contains inventory artifacts, not these model reports. The evaluation summary JSON is empty and the evaluation metrics CSV is empty. |
| Available candidate manifest set | `data/metadata/faceforensicspp-c23-r2-v1-limited/{train,val,test}.csv`; the files identify a `limited` set, not either named report variant. |
| Candidate split counts | Train: 804 (336 real, 468 fake); validation: 164 (72 real, 92 fake); test: 172 (72 real, 100 fake). |
| Task 2 label validation | Ran `scripts/check_manifests.py` on all three candidate manifests. It reported zero unknown or contradictory rows: train 804, validation 164, test 172. |
| Report values provided in the request | `limited-clean`: 46.5% accuracy, ROC-AUC 0.344; `limited-retrained`: 28.5% accuracy, ROC-AUC 0.058. These values could not be tied to a present report artifact. |

## Score and checkpoint evidence

The current evaluator obtains the positive score as `softmax(logits, dim=1)[0, 1]` in `backend/training/evaluate.py`; the RGB training metric code also collects output index 1. `backend/training/rgb_baseline.py` creates a two-logit head (`nn.Linear(..., 2)`). The validated label mapping is real=0 and fake=1, so the current training/evaluation convention treats index 1 as fake. This establishes the current code convention, but cannot establish that either missing checkpoint was trained or reported with that convention.

Checkpoint loading was not attempted: the documented `limited-clean` checkpoint does not exist at its expected path, and no `limited-retrained` checkpoint was found. Consequently no checkpoint-specific class order, test scores, P(class 1)/P(class 0) AUC pair, confidence intervals, image hashes, split overlap, image provenance profile, or recomputed-vs-saved report comparison can be verified.

## Hypotheses

| Hypothesis | Status | Evidence for | Evidence against / limitation |
|---|---|---|---|
| Label mapping is inverted or contradictory | Unclear | The supplied AUC values are below 0.5, which can occur with polarity errors. | The available candidate manifests pass Task 2 validation with zero contradictions. They are not identified as the exact manifests for either named report. |
| Score direction or class order is inverted | Unclear | Both supplied AUCs are far below 0.5. Current evaluation explicitly uses output index 1 as the fake score. | No saved checkpoint is available to compare P(class 1) with P(class 0), and no report artifact confirms its score convention. |
| Test sample size explains the reported metrics | Unclear | The available candidate test manifest has 172 rows: 72 real and 100 fake. | Its association with either named report is unverified; bootstrap intervals require the missing per-image scores. |
| Split construction leaks or separates related images incorrectly | Unclear | The candidate manifests have a `group_id` column. | No train/test image hashes or cross-split group overlap were computed because the investigation stopped before checkpoint re-scoring; the candidate manifests may not be the report inputs. |
| A provenance shortcut drives the result | Unclear | A low AUC is compatible with domain or acquisition differences. | No per-class/split image profile was produced for the named report inputs. |
| Saved report numbers disagree with recomputed metrics | Unclear | The values in the request are not present in the workspace’s saved report artifacts. | Recomputed metrics cannot be produced without the corresponding checkpoint and confirmed test manifest. |

## Most likely cause and confidence

**Tentative leading hypothesis: a score/label polarity mismatch in the report or checkpoint pipeline; confidence: low.** The reported AUCs motivate this hypothesis, but it is not confirmed. The current source code's index-1-as-fake convention and the passing validation of the available, differently identified manifest set are evidence against treating inversion as established fact.

## Recommended next step

Provide the exact `limited-clean` and `limited-retrained` checkpoint files, their report JSON files, and the exact train/validation/test manifests used for each run. Once those files are available, re-run the investigation with `load_checkpoint()` only, compare both score directions, and compute the requested intervals, duplicate/group overlap, and provenance summaries. No fix has been applied.
