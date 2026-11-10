# Recording-local background subtraction and tracking (v4)

The default full-release C/B/E chains now use `thermal-background-v4` through
`configs/data_full.yaml`. This is a new, classical preprocessing method, not a
trained segmenter. It addresses the observed v3 failure of selecting large static
background components. Quality on the dataset still needs visual and
quantitative verification; passing synthetic tests is not evidence of a real
mask accuracy rate.

## Algorithm and assumptions

The camera is assumed approximately stationary within each recording. The
algorithm processes extracted frames directly; original MP4 files are not
required. Every recording gets its own background model. No other recording,
identity label or normal/bag/fast label enters segmentation.

1. Resize to working width 360 with aspect ratio preserved. Exclude the same
   configured camera-overlay rectangles as before.
2. Read up to 48 uniformly spaced frames, including the first and last. Subtract
   each sample's median intensity over allowed pixels. Estimate the per-pixel
   temporal median and noise as 1.4826 times temporal median absolute deviation.
3. For a new frame, estimate a global additive intensity offset against that
   background. Take absolute differences, accepting both brighter and darker
   foreground. A pixel must exceed both 8 intensity levels and four times its
   estimated noise. JPEG intensity is not a radiometric temperature.
4. Apply 3×3 morphological closing, restore excluded regions, and find connected
   components. Defaults accept area fractions 0.001–0.20, height at least 8% of
   image height and height/width at least 0.75. These are prespecified heuristics,
   not evidence that a component is a person. Bags may widen the component;
   there is no label-dependent treatment.
5. Initialize with the largest plausible component only when its area is at
   least 1.5 times the next candidate's area (or it is the sole candidate).
   Subsequently rank candidates by displacement and relative area change.
   Gate displacement by max(8% image width, half previous component height),
   multiplied by elapsed frames since the last accepted mask; area may change
   by at most a factor of three. Reject near-ties (score margin below 0.15).
6. Missing/rejected masks stay missing; no interpolation creates a silhouette.
   Reset after four misses or any source-frame gap. Reinitialization is explicit
   in the per-frame reasons and can select a different object, so it needs QC.
   Reject frames with foreground change covering more than 30% of the allowed
   image. Fill enclosed component holes and check its final area again.

The temporal median works when each background pixel is visible in most sampled
frames. Long stationary occupancy, repeated overlap at the same location,
multiple people/reflections, camera motion, spatially varying thermal changes,
low contrast or clipping can still cause failures. Global brightness correction
handles additive shifts, not arbitrary contrast remapping. `widespread_change`
is a diagnostic, not a validated camera-motion detector. Cold bags disconnected
from the selected component may still be omitted. `mask_valid` means that the
heuristic accepted the tracked component, not that a human verified its boundary.

**Offline context:** the background uses the entire recording, including frames
outside sampled model clips and later than the prediction frame. Report this
explicitly. A 16-frame model still receives 16 images, but v4 mask-dependent
preprocessing is not a causal 16-frame/early-decision experiment. Changing to
online background adaptation would require a separate protocol. Backgrounds are
not pooled across people or train/validation/test splits.

## Inputs, filters and speed

- Thermal: full scene with overlay exclusion, same retention policy as v3;
  mask failures do not drop thermal frames.
- Silhouette: accepted tracked component, cropped and letterboxed to 64×44.
- Context: full scene with that component replaced by the estimated background,
  adjusted to the current brightness offset, rather than a uniform gray fill.
- Silhouette/context windows require a valid mask at every sampled frame.
  Zero placeholders never enter those models. True frame gaps are not bridged.
- Flat-only recordings/clips and audit failures remain subject to the v3 rules.
  Re-ID's separate complete-condition cohort rule remains in place.

The speed runner builds exactly the same per-recording background and replays
all preceding frames before each requested window. Recomputed silhouettes must
match the prepared NPZ byte-for-byte. Centroid and height are measured before
crop/resize in source-image coordinates; missing masks make speed unavailable,
not zero. This remains a non-deep-learning metric, in pixels/frame or projected
body heights/frame. Neither verified timing nor spatial calibration is supplied.

## QC and interactive inspection

`qc/index.html` includes all prepared recordings, with eight evenly spaced
frames per recording. Each v4 contact sheet has four rows:

1. Thermal input with selected mask's bounding box, if any.
2. Normalized silhouette, or an explicitly marked missing mask.
3. Estimated background at the frame's brightness offset.
4. Absolute difference, magnified ×4 only for display.

The per-recording JSON sidecar records `background_estimation` (sample indices,
future-frame usage and unstable-background fraction) and `mask_diagnostics`
(reason, candidate count, changed fraction and exposure offset per frame).
`preparation_diagnostics.json` reports input-specific coverage. The background
noise statistic is not a measured segmentation error rate.

The explorer adds a colored mask overlay and live background/difference views.
The same deterministic sequence processor is used everywhere. It reads a bounded
sample set and replays only as far as requested, with bounded state in memory.
No persistent raw-frame or ZIP-content cache is created. Existing prepared NPZ
inputs and preview caches retain their separate purposes.

## Run on the training host

Keep the existing `DATA_ROOT`, `EXTRACTED_ROOT`, `WORK_ROOT` and `MANIFEST_ROOT`.
In the existing `.env`, replace the cache/run values with new paths:

```bash
CACHE_ROOT="${WORK_ROOT}/cache_background_v4"
RUNS_ROOT="${WORK_ROOT}/runs_background_v4"
# If explicitly configured, also change REID_CACHE_ROOT:
# REID_CACHE_ROOT="${WORK_ROOT}/cache_background_v4_reid"
```

The full-chain scripts load `.env`. To inspect preprocessing before starting
models, activate the existing environment and load the same settings:

```bash
source .venv/bin/activate
set -a; source .env; set +a
python scripts/prepare_data.py --config configs/data_conditions.yaml
python scripts/render_review_videos.py --serve --port 8765
```

This assumes the existing audited inventory is present at
`$MANIFEST_ROOT/inventory.json`. In the explorer select grayscale sequences,
**Live: Maske + Box**, **geschätzter Hintergrund** and **Differenz ×4**. Verify
person selection and bag retention before interpreting any model results.
The server uses the selected cache's stored config, so pointing it at a v3
cache intentionally shows v3, not v4.

Then run all suites' smoke gates and subsequently training:

```bash
bash scripts/run_full_chain.sh --task all --smoke-only
bash scripts/run_full_chain.sh --task all --resume --seeds 42 43 44
```

The full chain audits source integrity and prepares its own Re-ID cohort. Resume
only applies to matching v4 runs; old v3 caches/runs must not be overwritten.
No full EJUST preparation, quality measurement or GPU run has been performed
locally for this change. Tune any future parameters on designated development
recordings, freeze the protocol, then assess it independently. Mask-based and
thermal cohorts may differ; report coverage alongside classification metrics.
