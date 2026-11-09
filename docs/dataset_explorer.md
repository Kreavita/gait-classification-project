# Dataset gallery and on-demand inspection

The existing video tool now has a read-only Python web backend:

```bash
source .venv/bin/activate
set -a; source .env; set +a
python scripts/render_review_videos.py --serve --port 8765
```

It uses `DATA_ROOT`, `MANIFEST_ROOT/inventory.json`, the adjacent `audit.json`
and optional `CACHE_ROOT`. Explicit overrides are available: `--data-root`,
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
- Steps: original, live detection box, live thermal/silhouette/background, and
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

Catalog and prepared metadata are snapshots at server start. Restart the server
after a new audit/preparation. Partial recording caches are inspectable before
a split manifest has been completed; they have no assigned split.

## Video and storage behavior

Frame previews load only requested members, verify audited frame fingerprints,
and do not extract complete archives. JPEG previews use a 24 MiB in-memory LRU;
prepared arrays use a 128 MiB shared cache. Active requests may additionally hold
arrays. At most four heavy frame/source requests and two FFmpeg previews run at
a time. Gallery images load lazily, 48 cards per page.

Original videos support HTTP Range and native browser playback. Codec support
depends on the browser. The optional FFmpeg fallback outputs multipart JPEG at
8 preview FPS, up to 120 seconds from a selected start time, without audio or
an intermediate video file. Processes terminate after completion/disconnect
or a bounded timeout. This is an inspection preview, not a training export.

ZIP members are seekable through decompression, so a late MP4 metadata block or
far seek can still cost time. The fast preset reduces image size/encoding work;
it cannot eliminate ZIP seeking. Sensor FPS is not assumed for extracted frame
playback. The legacy batch renderer remains available with its original options.

## Optional one-time extraction

The supplied full audit reports **52.6 GiB uncompressed, 286,283 files**, versus
51.4 GiB of ZIPs. Keep the archives; allow about 53 GiB additional space plus
caches and normal filesystem overhead. On the training host:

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
the ZIP directory. Extraction layout is `EXTRACTED_ROOT/<archive-name>/<member>`:
this preserves exact provenance even when different ZIPs reuse a member path.
Original names stay in private data storage, not Git.

The extractor validates source ZIP SHA256 values against the full-hash audit,
checks member CRC while reading, records extracted SHA256 values and uses atomic
file creation. Reruns verify existing files and continue; changed existing files
cause an error rather than overwrite. Each archive has a resumable progress
manifest under `.extraction/`. A lock prevents simultaneous extraction into the
same root; after a hard kill inspect the recorded PID before manually removing
a stale `.extraction/running.lock`. Normal interruptions clean temporary files.

`FrameReader` and the browser prefer corresponding extracted files when present,
falling back to ZIPs for missing files. Frame fingerprints are still checked.
This does not change sequence IDs, frame indices, preprocessing recipes or
source recording assignments. Extraction does not rebuild caches or run training.

Largest expected benefit: interactive video seeking, repeated browsing and
source-frame access during preparation. Segmentation still costs CPU time;
exact speedup depends on storage. Audit SHA256 passes still read the original
archives. Model training already uses NPZ caches, so it generally gains little
from extracting raw archives. No performance benchmark is claimed.
