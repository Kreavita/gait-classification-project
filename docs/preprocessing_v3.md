# Retention-oriented preprocessing (v3)

Historical protocol: the full-release entrypoint now uses [background-v4](preprocessing_v4.md).
`thermal-retain-v3` remains available through `mode: retain_v3`. The old v2 routine
remains available for historical configurations. This is a different input
protocol and needs new caches and runs; it is not a compatible resume of v2.

## Why the change was necessary

The full grayscale inventory contains 179 recordings and 64,050 frames. All
179 raw recordings have a contiguous 48-frame segment. The reported v2 condition
manifest retained only 76 recordings: normal 26/62, bag 25/60, fast 25/57. Thus
103 recordings (57.5%) were lost before the train/validation/test allocation.
These are observed v2 counts, not measured v3 retention results.

The previous pipeline required a bright, tall foreground component away from
image edges in every accepted frame. Rejected frames then broke the temporal
sequence. Even 180 accepted frames out of 200 cannot yield a 16-frame clip if
every tenth frame was rejected. Requiring that mask for all model families
unnecessarily discarded usable intensity images and could remove a cold bag
from the thermal input itself.

## Input-specific treatment

| Input | v3 processing | Frame eligibility |
|---|---|---|
| `thermal` | Entire grayscale scene, known overlay rectangles replaced by the scene median, aspect-preserving resize/padding | All decoded frames of an accepted recording, including frames without a mask |
| `silhouette` | Binary component mask, cropped to its bounding box and resized to 64×44 | Every sampled frame must have a detected mask |
| `context` | Full scene with detected foreground filled by the background median | Same mask requirement as silhouette |

Thermal input is **unmasked full-scene intensity**, normally 128×128, not the old
centered foreground crop. Cold clothes/bags, weak-contrast people and their
surroundings remain visible. This increases the potential contribution of
background cues and reduces the person's pixel size; it is an explicit input
adaptation, not a guarantee that all models improve. The static-image and
background controls remain relevant. The original JPEG intensity is not a
radiometric temperature. No frame interpolation, duplication or time compression
is introduced. Actual source-index gaps still cannot be crossed.

A decoded constant frame is retained inside a sequence to preserve timing, but
a clip consisting entirely of constant frames is not sampled for thermal input. A
recording with no within-frame visual variation anywhere is rejected as
`no_visual_signal`; recordings without a true contiguous window are also
rejected. Unknown files, corruption and audit integrity failures are not ignored.
The configured legacy complete-condition cohort remains an additional selection
for Re-ID; the C/B preparation requires no complete per-person condition set.

## Optional mask extraction

At a working width of 360 pixels, Otsu thresholding is evaluated for both bright
and dark foreground polarity relative to the frame median. The minimum contrast
is 3 display-intensity levels instead of 15. A 3×3 morphological closing is
followed by connected components. Defaults accept areas from 0.1% to 55% of the
working image and height/width ≥0.5, allowing wider bag shapes. Edge contact is
recorded rather than rejected. The largest eligible component wins; an exact
area tie prefers the bright polarity. Small enclosed holes are filled, while
excluded overlay regions remain excluded.

These rules are transparent heuristics, not a trained person segmenter or
verified masks. Warm background structures, camera overlays, multiple people
and background motion can still cause incorrect detections. The constants are
prespecified and have only been tested synthetically locally, not tuned to
validation/test labels. Inspect the preprocessing QC images before interpreting results.
Legacy `minimum_contrast`, `min_area`, `max_area` and `reject_edge` settings apply
to v2; v3 uses the separate `mask_*` settings in `data_full.yaml`.

When no component is found, the cache contains an explicitly invalid zero mask
for alignment. **Such placeholders never enter silhouette/context training or
evaluation clips.** `mask_valid_indices` records mask availability separately
from the unchanged source `frame_indices`. Missing masks do not remove the
corresponding thermal frame. Model-specific mask eligibility is applied after
assigning people to splits, so eligibility never reassigns a person.

## Coverage, comparisons and diagnostics

`preparation_diagnostics.json` reports counts before/after preparation, cohort
selection, split coverage, exclusions, per-frame diagnostic flags and recording
coverage for each input representation. `accepted_frame_rejections` is the
historical field name: in v3 its entries include retained-frame flags such as
`dark_mask`, `edge_bright_mask`, `no_mask` and `flat_frame`, not just rejections.
`qc/index.html` links contact sheets for each accepted recording (scene above,
mask below); missing detections are labelled `NO MASK`. IDs are pseudonymous.

The thermal and mask-dependent experiments can now evaluate different recording
sets. Each run saves its selected sequence IDs and a test-recording-set hash.
The classification summary displays test counts and that hash. Scores on
different sets are **not a controlled architecture comparison**. A common-
recording/window analysis is needed for that claim; the full-cohort thermal
runs separately measure performance with the newly retained data. No completed
v3 benchmark or improved accuracy is claimed yet.

E17 reuses exactly the v3 geometry implementation and checks it against cached
masks. For a sampled clip with missing masks, speed is unavailable, not zero.
Every recording remains listed in the measurement output. The scalar classifier
still refuses incomplete measurement coverage instead of silently selecting an
easier cohort. Numerical speed coverage is therefore distinct from availability
for thermal-model training. Pixel/frame and projected body heights/frame remain
image-motion proxies, not m/s.

## Execution

Retain `DATA_ROOT` and existing downloads. Choose new paths in `.env`; for example,
keep your current `WORK_ROOT` and use:

```bash
CACHE_ROOT="$WORK_ROOT/cache_retain_v3"
REID_CACHE_ROOT="$WORK_ROOT/cache_retain_v3_reid"
RUNS_ROOT="$WORK_ROOT/runs_retain_v3"
```

The inventory/manifest directory can stay the same if its audit and label policy
are unchanged; the split manifest belongs to the **new cache directory**. Old
caches/runs are never overwritten or converted. Then:

```bash
source .venv/bin/activate
bash scripts/run_full_chain.sh --task all --resume --smoke-only
```

Inspect `$CACHE_ROOT/preparation_diagnostics.json` and `$CACHE_ROOT/qc/index.html`
(and the corresponding Re-ID cache). To view QC remotely, serve the cache's `qc`
directory through an authenticated tunnel to its loopback port:

```bash
set -a; source .env; set +a
python -m http.server 8765 --bind 127.0.0.1 --directory "$CACHE_ROOT/qc"
```

After checking the actual retained data and successful GPU smokes:

```bash
bash scripts/run_full_chain.sh --task all --resume --seeds 42 43 44
```

The actual v3 retention counts require the original files on the training host. Retaining an
image does not itself establish that its label or depicted person is correct.
