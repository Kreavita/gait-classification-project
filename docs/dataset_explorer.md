# Dataset gallery and on-demand inspection

The existing video tool now has a read-only Python web backend:

```bash
source .venv/bin/activate
set -a; source .env; set +a
python tools/dataset_explorer/serve.py --port 8765
```

The original `scripts/render_review_videos.py --serve` entry point also works.

The gallery uses `DATA_ROOT`, `MANIFEST_ROOT/inventory.json`, the adjacent `audit.json`
and optional `CACHE_ROOT`. The full-chain and indoor training scripts default to
`$WORK_ROOT/manifests_full_v2` when `MANIFEST_ROOT` is unset. The original chain
uses `$WORK_ROOT/manifests`, and the full-chain audit-only command writes to
`$WORK_ROOT/audit_labels_v1`. With `MANIFEST_ROOT` unset, the gallery checks these
three locations. If several exist, use `--inventory` to select the intended one.

For the indoor study, select the filtered inventory and its matching cache together.
Run this after loading the environment as above:

```bash
indoor="${INDOOR_ROOT:-$WORK_ROOT/indoor_cv_v1}"
python tools/dataset_explorer/serve.py --port 8765 \
  --inventory "$indoor/indoor_inventory.json" --cache-root "$indoor/background_v4/cache"
```

For the earlier detector, change `background_v4` to `retain_v3`. If only the
scores and model comparisons are needed, the [experiment explorer](../tools/experiment_explorer/index.html)
opens directly with its embedded results.

Explicit overrides are available: `--data-root`,
`--inventory`, `--audit`, `--cache-root`, `--data-config`, `--host`, `--port`.
No additional Python packages or frontend build step are needed in the project
venv. FFmpeg on PATH is needed only for transcoded original-video previews.

Open forwarded port 8765 in the remote workspace, with authenticated/private access. The
server binds to 127.0.0.1 by default and does not implement its own authentication.
Use `--host 0.0.0.0` only when required by the workspace's port forwarding setup.
The gallery exposes original folder/video labels to its viewers.

## Interface

- Two collections: frame sequences and original videos.
- Gallery filters: indoor/outdoor, normal/bag/fast, representation, person label,
  preparation status and text search. These are interface filters, not split changes.
- Person profiles: all representations/conditions, environment and assigned split.
  Original videos are deliberately not assigned to people by fuzzy filename matching.
- Sequence inspector: synchronized original and processing view, frame slider,
  adjustable preview FPS and 360/640/960-pixel presets. PNG/JPEG source sequences,
  including grayscale sequences, play as successive on-demand HTTP JPEG frames.
- Steps: original, live mask overlay and detection box, live thermal/silhouette/background, and
  actual saved thermal/silhouette/background cache. Missing cached frames are
  labelled rather than silently replaced by a different frame.
- Filter inspection: source frame index, cached retention, cached mask validity,
  recomputed box, contrast/area measurements, parameters, exclusion reason and
  number of eligible 16-frame windows per input type.
- Timeline: green = cached mask; orange = cached without valid mask; gray = not
  in cache. This is mask availability, not proof of human presence or image quality.

Bounding rectangles are recomputed from the configured foreground heuristic;
current caches do not store ground-truth person boxes. When a cache is supplied,
its stored preprocessing config is used. The live calculation uses current
source code; the cached panels show the actual saved arrays. Neither browsing
nor changing a view marks labels reviewed or modifies training inputs.

For `background_v4`, the additional **estimated background** and **difference ×4**
views explain what caused the foreground decision. The inspector reports
candidate count, changed image fraction, brightness offset, tracking rejection
reason and the indices used to estimate the background. It explicitly marks the
use of future frames. The initial request reads up to 48 spread-out source frames
for background statistics. A seek replays tracking through preceding frames;
backward seeks replay from the beginning. This can add latency, especially with
ZIP fallback, but requires no full extraction or completed preparation. Two
recording states are kept in memory, each containing background statistics and
only its latest geometry. See [the v4 protocol](preprocessing_v4.md).

Catalog and prepared metadata are snapshots at server start. Restart the server
after a new audit/preparation. Partial recording caches are inspectable before
a split manifest has been completed; they have no assigned split.

### Inspecting FLIR label exclusions

The default comparison shows the original image with orange exclusion rectangles
on the left and the selected mask on the **filtered working image** on the right.
Green denotes the accepted mask and its bounding box. The `detector_input` view
shows the exact working pixels without annotations; excluded pixels have already
been replaced by the frame median. `raw` deliberately retains all original labels.
The inspector reports the source/working dimensions, exclusion coordinates,
excluded pixel count and accepted-mask overlap with excluded regions (expected
zero). A bounding box can span an exclusion even when the mask itself has zero
overlap; the colored mask is the relevant evidence.

Under **Ausschlussrechtecke für diese Aufnahme prüfen / anpassen**, edit the
normalized `[left, top, right, bottom]` rectangles as JSON. Apply recomputes the
live preview and resets that recording's temporal background/tracker. Reset
restores the loaded configuration. Overrides affect only that recording in the
current server session and are shared by clients connected to that server.
They are visibly marked as preview settings. Saved NPZ views and the timeline
continue to describe the original cache, even while an override is active.

For outdoor/tennis recordings, inspect the upper-right and lower-right text in
particular: local QC thumbnails show that the historical top-left/bottom-right
rectangles do not cover every label. Precise replacement bounds must be checked
on full-resolution source images on the training host. There is no automatic text detector.
After reviewing coverage across recordings, transfer the approved rectangles to
the preprocessing configuration and prepare a new cache before training. Preview
edits do not update configuration files or training artifacts.

## Video and storage behavior

Frame previews load only requested files, verify audited frame fingerprints,
and do not extract complete archives. JPEG previews use a 24 MiB in-memory LRU;
prepared arrays use a 128 MiB shared cache. Active requests may additionally hold
arrays. At most four heavy frame/source requests and two FFmpeg previews run at
a time. Gallery images load lazily, 48 cards per page.

Original videos support HTTP Range and native browser playback. Codec support
depends on the browser. The optional FFmpeg fallback outputs multipart JPEG at
8 preview FPS, up to 120 seconds from a selected start time, without audio or
an intermediate video file. Processes terminate after completion/disconnect
or a bounded timeout. This is an inspection preview, not a training export.

Primary files support direct seeks. Fallback ZIP members are seekable through decompression, so a late MP4 metadata block or
far seek can still cost time. The fast preset reduces image size/encoding work;
it cannot eliminate ZIP seeking. Sensor FPS is not assumed for extracted frame
playback. The legacy batch renderer remains available with its original options.

## Primary extracted storage and ZIP fallback

The supplied full audit reports **52.6 GiB uncompressed, 286,283 files**, versus
51.4 GiB of ZIPs. During initial extraction allow about 53 GiB additional space plus
caches and normal filesystem overhead. On the training host, using the existing full-hash audit:

```bash
set -a; source .env; set +a
python scripts/extract_dataset.py \
  --data-root "$DATA_ROOT" \
  --audit "$MANIFEST_ROOT/audit.json" \
  --out "$HOME/gait-extracted"
```

Then add to `.env`:

```bash
EXTRACTED_ROOT="$HOME/gait-extracted"
```

Reload `.env` before restarting the browser or preparing data. `DATA_ROOT` stays
the ZIP fallback/download directory and may be empty or absent after verification.
Extraction layout is `EXTRACTED_ROOT/<archive-name>/<member>`:
this preserves exact provenance even when different ZIPs reuse a member path.
Original names stay in private data storage, not Git.

The extractor validates source ZIP SHA256 values against the full-hash audit,
checks member CRC while reading, records extracted SHA256 values and uses atomic
file creation. Reruns verify complete extracted parts without opening their ZIPs;
only missing files/incomplete parts require ZIPs. Changed existing files
cause an error rather than overwrite. Each archive has a resumable progress
manifest under `.extraction/`. A lock prevents simultaneous extraction into the
same root; after a hard kill inspect the recorded PID before manually removing
a stale `.extraction/running.lock`. Normal interruptions clean temporary files.

Audit, preparation, speed measurement, browser playback and the legacy batch
video renderer use extracted files first. Missing files fall back to ZIPs.
Readers never trigger persistent extraction; only the explicit extraction command
creates missing primary files. The batch video renderer alone may temporarily copy
a fallback ZIP video for FFmpeg and removes that copy afterwards. It processes
existing extracted videos directly. Frame fingerprints are still checked.
This does not change sequence IDs, frame indices, preprocessing recipes or
source recording assignments. Extraction does not rebuild caches or run training.

Run the extraction command again to verify all files, then the normal audit:

```bash
bash scripts/run_full_chain.sh --audit-only
```

Check `training_blockers: []` and `source_checks.zip_members: 0` in
`$WORK_ROOT/audit_labels_v1/audit.json`. All 57 parts must be present through
complete extraction catalogs. ZIP files can then be removed manually; keep the
`.extraction/*.zip.json` catalogs alongside the extracted files. These small
provenance inventories hold member paths, sizes and SHA256 values, not cached
file contents. Old complete catalogs remain supported; rerunning extraction
upgrades their archive metadata using the supplied audit, even without ZIPs.
Audit verifies each extracted file's SHA256; archive SHA256 records the original
verified extraction source, not a fresh check of an absent ZIP. Missing files
without a ZIP fallback fail; corrupt extracted files fail even if a ZIP exists.

There is no ZIP-content cache or retained ZIP-handle cache. The existing JPEG
preview and decoded NPZ caches remain useful for rendering/preprocessing reuse;
training NPZ files remain the prepared model inputs. Do not remove those when
cleaning up ZIPs. Normal full-chain and explorer commands work unchanged after
ZIP removal with `EXTRACTED_ROOT` exported. `DATA_ROOT` can also point directly
to an extraction root with `.extraction/` if `EXTRACTED_ROOT` is unset.
Existing runs retain their source-code validation: this code update can require
a new `RUNS_ROOT` instead of resuming a run created with older code.

Largest expected benefit: interactive video seeking, repeated browsing and
source-frame access during preparation. Segmentation still costs CPU time;
exact speedup depends on storage. Audit SHA256 passes read the primary files.
Model training already uses NPZ caches, so it generally gains little
from extracting raw archives. No performance benchmark is claimed.
