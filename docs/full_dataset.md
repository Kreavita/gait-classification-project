# Full-release import after reading the dataset README

The default task is now normal/bag/fast classification (C-series). Binary bag
classification excludes fast (B-series); person Re-ID remains available through
`--task reid`. See [classification.md](classification.md) for targets, limitations
and commands. Historical E-series metrics are not condition-classification results.

The old pilot reports describe only the three audited ZIPs. They are historical
results, not a validation of the full release.

The README reports 137 subjects (53 indoor, 84 outdoor), FLIR ONE acquisition
at 160×120 and 8.7 Hz. That sensor rate is stored as `reported_sensor_fps`;
`fps` remains null because the extracted-frame timing has not been verified.
Speed remains pixels/frame or projected body heights/frame, not m/s. Original
videos can support a later timing audit; camera-to-person distance is not a
spatial calibration of the walking trajectory.

## Supported inputs and limits

Full uncropped grayscale and RGB frame directories for squash and tennis are
recognized, case-insensitively. Alternative indoor RGB frames remain a separate
`rgb_alt` representation. Main training still selects only `gray`. Original
MP4/MOV files, MediaPipe CSVs, provided train/test crops and pose-overlay frames
are inventoried as auxiliary assets, not silently treated as independent samples.
No video decoder or pose-model experiment has been added by this change.

Names ending in `_normal`, `-normal`, ` speed`, etc. are recognized. A trailing
collection tag such as `-4th` before the condition distinguishes recordings but
not the provisional person label. Unrecognized structures block training.
No fuzzy name matching is used. Gray/RGB derivatives must share the same
source recording key; independent recordings must have different keys.

The README is not an authoritative identity mapping. The default exploratory
protocol uses dataset folder labels plus the three documented typo merges in
`configs/dataset_labels_v1.json` (pseudonymous IDs only). This is explicitly not
visual verification of every subject. The policy is stored in the inventory;
identity/source/content leakage checks still apply. Missing original videos do
not prevent frame-based training, and original multi-person videos are not used
as training inputs. A mandatory review of every recording is available as an
optional stricter protocol, not a default prerequisite.

## Full-dataset workflow

Use the updated code in the existing virtual environment. In `.env`, select
**new** WORK_ROOT, CACHE_ROOT, MANIFEST_ROOT and RUNS_ROOT paths, for example
`~/gait-work-full-v2` and its `cache`, `manifests`, `runs` subdirectories. Shell
values in `.env` should use `${HOME}`, not a quoted tilde.

```bash
source .venv/bin/activate
bash scripts/run_full_chain.sh --audit-only
```

This checks the exact 57 filenames, hashes all archive entries with bounded
memory, decodes supported frames, and writes an initial audit to
`$WORK_ROOT/audit_labels_v1/`. No model is run. Inspect `audit.json`, including
`unknown_files`, `decode_errors`, `assets`, environment counts and blockers.
For optional explicit corrections, copy `recording_mapping.template.json` to a
separate file outside Git. Each key
is `representation_directory/recording_folder`; each entry has `subject`,
`recording`, `condition`, `environment`, and `reviewed` fields.

The standard chain can already run with the committed label policy and no
`RECORDING_METADATA`. For optional manual overrides, include only checked
entries in the override file (omit unreviewed template entries):

- Assign the same `subject` string to verified aliases of one person, across
  conditions and representations. Cross-environment matches need evidence.
- Assign the same `recording` string only to derivatives of the same recording.
  Separate takes get separate strings, even for one subject and condition.
- Correct condition labels; the environment must agree with the frame directory.
- Set `reviewed: true` only after checking the entry. Unparseable recording names
  can be added manually using the exact directory/folder key from `unknown_files`.

Example entry (synthetic names):

```json
{
  "all_tennis_data_gray_frames/Example-4th-normal": {
    "subject": "subject-001",
    "recording": "subject-001-outdoor-take4-normal",
    "condition": "normal",
    "environment": "outdoor",
    "reviewed": true
  }
}
```

Only when supplying such overrides, set `RECORDING_METADATA` in `.env` to the
JSON file's absolute path. `REQUIRE_RECORDING_METADATA=1` additionally requires
all recordings to have reviewed overrides; it is not enabled by default.
The final audit writes to MANIFEST_ROOT, separate from the initial audit.
Changed inventories or mappings require another new manifest/cache/run path.

```bash
bash scripts/run_full_chain.sh --smoke-only
bash scripts/run_full_chain.sh --resume --seeds 42 43 44
```

The chain stops on unknown files, decoding failures and missing archives.
Inferred identities remain labelled as such and are permitted by the explicit
dataset-label policy; they only block when strict identity review is requested. Even calling preparation directly rejects inventories
with audit blockers. Existing caches/runs are never converted to this protocol.
The original `run_chain.sh` now also uses a strict audit; the full entrypoint adds
archive completeness, the declared alias policy and the environment-aware split config.

## Experimental protocol

The full config stratifies identities by their environment membership, keeping
all records of each identity together. With at least six eligible identities in
every stratum, the original stratified assignments are retained. With smaller
strata, deterministic best-effort allocation preserves all selected people and
the global split sizes (at least two people per split). Rare environments need
not appear in every split; no people are duplicated to fill missing cells.
Ratios are approximately 70/15/15 with seed 42; the split stays fixed across
training seeds. Gender stratification is not inferred from names. Environment and condition
counts are reported per split; Re-ID also reports genuine gallery/probe coverage. Indoor/outdoor
re-identification remains unavailable without shared verified identities;
training on one environment and testing on different people in another is a
separate domain-generalization experiment, not same-person cross-environment retrieval.

The full-release default now uses [retention-oriented v3 preprocessing](preprocessing_v3.md).
Thermal frames no longer depend on a segmentation success; masks are assessed
separately for silhouette/context inputs. These are explicit experimental
choices, not attributed to the paper. Classification uses `data_conditions.yaml`: incomplete condition
coverage per person is allowed, but every target class must exist in each split.
The original complete-normal/bag/fast cohort rule remains only in `data_full.yaml`
for the separate Re-ID workflow. These recipes require separate caches. Source frame gaps
no longer reject an entire recording: only genuinely contiguous windows may be
sampled; a recording without a valid 16-frame window is still rejected. Inspect
outdoor QC sheets because the indoor-tested segmentation may not transfer.

The paper describes 12-frame grayscale 128×128 clips and 106/31 train/test
subjects. Our 16-frame model comparison, validation split, foreground cropping,
task-specific classification/retrieval and 30×50 training batches are a different protocol. We do not
change pretrained video models to 12 frames without a separate experiment, and
we do not present this pipeline as reproduction of the reported paper scores.
Training duration does not automatically scale with subject count.

`preparation_diagnostics.json` in the cache is written before split assignment,
including source, quality-accepted and cohort-selected counts by environment,
recording rejection reasons and frame-filter counts. It survives a split error;
on success it also records split coverage. A very small outdoor cohort remains
a preprocessing/coverage concern even when splitting succeeds. Such a run does
not establish general outdoor performance. Inspect the diagnostics and QC.
Existing valid recording caches are reused after a failed split; completed
manifests are never replaced with different assignments in the same cache.

Validate the import, alias policy and segmentation quality against the full release before training.
