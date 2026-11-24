# Classification protocols

The primary question is whether thermal clips distinguish **normal, backpack,
and fast walking on people unseen during training**. Person re-identification
is a separate secondary question. The historical E-series runs evaluate re-identification. They must not be relabelled as classification
results. The [experiment explorer](../tools/experiment_explorer/index.html) shows the mixed pilot and indoor classification results.

## Tasks and confounding

| Suite | IDs | Targets | Included conditions |
|---|---|---|---|
| `suite_conditions.yaml` (also default `suite.yaml`) | C | normal=0, bag=1, fast=2 | normal, bag, fast |
| `suite_bag.yaml` | B | no_bag=0, bag=1 | normal, bag only |
| `suite_reid.yaml` | E | training person IDs; test gallery retrieval | original Re-ID protocol |

Each suite contains the same 15 model/control configurations. Separate IDs and
explicit task settings prevent classification and retrieval results from being
combined. The optional and ablation E-configs remain Re-ID experiments.

The dataset documentation defines bag as carrying a backpack; it does
not explicitly verify that bag recordings use normal walking speed. It also
does not provide a crossed design with fast walking both with and without bags.
Mapping every fast recording to no_bag during training would allow speed to
predict bag absence. Therefore **B presets exclude fast from train, validation
and test**, using the same person assignments as C. They estimate normal-versus-
bag discrimination under the observed acquisition conditions, not unrestricted
bag detection or speed-independent performance. Even this restricted comparison
may be confounded if normal and bag recordings differ systematically in speed,
clothing, background or segmentation quality.

A future fast-only test would measure false bag alarms on that condition. It
cannot measure sensitivity for fast walkers carrying a bag because that cell is
missing. Establishing speed-independent detection requires verified examples
with and without a backpack across comparable walking speeds. Equal class
counts or person-disjoint splits alone cannot supply the missing combination.

## Data and training

`data_conditions.yaml` uses [v3 preprocessing](preprocessing_v3.md): full-scene
thermal frames are retained independently of mask detection, while silhouette/
context inputs require valid masks. Genuine source windows remain contiguous.
It removes the requirement that every person
have all three conditions. It retains environment-stratified, person-disjoint
splits. Every target class and at least two people must remain in each split.
Identity, original recording and content leakage checks still run before training.
No random frame split is introduced. Original MP4 files are not training inputs.

The default protocol adopts dataset folder labels and applies the three typo
merges specified in the label policy. `configs/dataset_labels_v1.json` contains
only pseudonymous alias IDs and policy provenance, so these corrections travel
with Git without publishing original names. Other labels remain inferred, not
visually verified. The frame-only subject without a matching original video stays separate;
original videos, including the three multi-person videos, remain auxiliary assets.
Uncertainty about video-to-frame assignment is retained as a limitation, not
silently resolved by inventing a mapping. No claim of exhaustive visual inspection
of derived frames is made.

Unknown paths, decode/duplicate errors,
missing archives, and identity/source/content split leakage still block training.
`RECORDING_METADATA` is optional for explicit reviewed overrides. Setting
`REQUIRE_RECORDING_METADATA=1` opts into the stricter all-recording review protocol.
The audit records the policy, corrections and unreviewed status; changed policy
requires a new manifest/cache and does not alter old runs.

The neural classifiers use cross-entropy with the configured label smoothing;
no identity triplet loss is used. Training samples classes uniformly in
expectation, then recordings uniformly within each selected class. Batches need
not contain equal class counts or pairs of the same person. Existing encoders, freezing policies, clip lengths and pretrained weight
requirements are retained. Thermal input changes from masked person crops to
full-scene intensity in v3; silhouette/context availability is assessed separately. Existing classifier outputs are resized to three or
two classes. GaitPart has no original classifier in this adapter, so it receives
a documented linear head over its 2,048-dimensional normalized part embedding.
The fixed mean-silhouette, static-frame and background controls fit Euclidean
class centroids using **training recordings only**; they are no longer gallery
identity retrieval when run under C/B IDs. Their distance-derived probabilities
are scores, not calibrated confidence estimates.

## Evaluation

The best neural checkpoint is chosen by **validation macro-F1**. The test set is
evaluated after training. A clip produces a class probability vector; for
part-based classifiers, part probabilities are averaged first. Evaluation clip
probabilities are then averaged per recording. Each recording contributes one
prediction, regardless of clip count or recording length. Exact ties use the
first class in the stored label order. Most presets use four 16-frame clips;
C15/B15 use one frame. This is an offline input budget, not a measured latency
or a guarantee of correct classification after a particular number of frames.

Outputs include accuracy, balanced accuracy, macro-F1, per-class precision,
recall and F1, and a confusion matrix (true rows, predicted columns). Environment
and condition breakdowns are also saved. Balanced accuracy averages recalls of
classes present in the subset; macro-F1 always averages all task classes,
assigning zero F1 when a class is neither present nor predicted. Missing-class
recall is null. Thus single-condition subgroup macro-F1 is not directly
comparable with the overall score; inspect its confusion counts and recalls.
Seed mean ± SD measures training-seed variation, not a population confidence
interval. Classification does not currently implement person-bootstrap intervals.

Per-run files under `$RUNS_ROOT/<ID>_seed<seed>/full/` include `metrics.json`,
`classification_by_class.csv`, `test_probabilities.npz`, `test_predictions.json`,
`test_recordings.json`, and provenance/config snapshots. Neural runs also save
`best.pt`, `latest.pt`, and history with `val_macro_f1`. Fixed-feature controls
save `class_centroids.npz`. `classification_summary.csv` separates C/B results
from Re-ID `results_summary.csv`. Saved probabilities can be reevaluated with
`scripts/evaluate.py --run-dir ...` without retraining.

## Running the suites

Use the existing virtual environment and a **new** workspace such as the paths
in `.env.example`. Keep old E-runs and caches intact. `RECORDING_METADATA` is
not required for the default dataset-label protocol. Run from the repository root:

```bash
source .venv/bin/activate
bash scripts/run_full_chain.sh --task conditions --smoke-only
bash scripts/run_full_chain.sh --task conditions --resume --seeds 42 43 44
bash scripts/run_full_chain.sh --task bag --smoke-only
bash scripts/run_full_chain.sh --task bag --resume --seeds 42 43 44
```

To smoke-test all three suites before starting any full training, use the
combined mode in the same script:

```bash
bash scripts/run_full_chain.sh --task all --resume --seeds 42 43 44
```

This audits the archives once, smoke-tests C, B and E, and starts the three
training suites sequentially only if every smoke succeeds. A failed or blocked
smoke stops the chain. Add `--smoke-only` for just the first stage. `--resume`
reuses successful smoke tests and completed training only when provenance agrees.
E uses `${CACHE_ROOT}_reid` (override with `REID_CACHE_ROOT`), while all run IDs
remain distinct under `RUNS_ROOT`. The scalar motion measurement/classifier is
still run separately using the commands below; it is not a neural smoke test.

C and B share preparation and person assignments; B filters fast afterward.
Classification starts from the configured pretrained backbones, never from old
E experiment checkpoints. Resume checks task/configuration, source code and data;
changed code cannot resume old runs. Training remains sequential on the training host.
For a standalone `--task reid` call, use **separate cache/run paths in a separate environment
configuration**: its legacy complete-condition cohort recipe differs. The full
entrypoint sources `.env`, so edit that file or use a separate checkout/config
when changing paths rather than relying on overwritten shell exports.

## Classical motion diagnostic

First run the measurement instructions in [classical_speed.md](classical_speed.md)
against this same prepared cohort. Then classify using the resulting numeric
measurements; the output directory must not already exist:

```bash
set -a; source .env; set +a
python scripts/measure_speed.py \
  --data-root "$DATA_ROOT" \
  --inventory "$MANIFEST_ROOT/inventory.json" \
  --cache-root "$CACHE_ROOT" \
  --out "$WORK_ROOT/speed_classification_v1"
python scripts/classify_speed.py \
  --measurements "$WORK_ROOT/speed_classification_v1/measurements.json" \
  --manifest "$CACHE_ROOT/split_manifest.json" \
  --task bag_classification \
  --out "$WORK_ROOT/bag_speed_classifier_v1"
```

Replace the measurements path with the actual new E17 output. The default
feature is projected body heights/frame; pixels/frame and camera-corrected
relative motion are prespecified alternatives. No measured image-motion value
is supplied as an extra input to the neural classifiers. The scalar control
fits training-only normalization and class centroids, then reports validation
and test metrics. Matching cohort and split provenance are required; missing
measurements cause a failure instead of silent sample removal. Select feature
variants without inspecting test scores. No physical m/s is inferred.

If this speed-only control separates normal and bag well, that is evidence of a
potential shortcut in the cohort. Poor speed-only performance does not prove
that neural classifiers are free of speed or other confounding.
