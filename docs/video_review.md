# Review original videos on the training host

For a gallery with on-demand frame/video playback, person profiles and filter
inspection, use `python scripts/render_review_videos.py --serve`. See
[dataset_explorer.md](dataset_explorer.md). The batch workflow below is retained.

The release README (pages 5–8) describes `original_data` as the original thermal
video recordings and `derived_data` as their frame/keypoint derivatives. MP4/MOV
files are therefore expected dataset assets. Current training reads prepared NPZ
clips from the supported frame folders: original videos are inventoried but not
used as additional samples. A combined filename does not prove a combined video,
multiple people, or a wrong condition. Inspect the actual content first.

`scripts/render_review_videos.py` selects audited indoor video filenames with an
additional underscore before the condition suffix. In the supplied full audit
this selects the three questioned files, all in ZIP part 055. It extracts only
those members into temporary files, probes them, renders full-length H.264 MP4
previews with no audio and even dimensions up to 960 pixels wide, then creates
an HTML player. Original timing is not deliberately resampled to a guessed FPS.
The previews are inspection artifacts, not new training data. ZIP CRCs are checked
on extraction; source SHA256 and source/preview ffprobe metadata are recorded.

Requirements: Python 3.10+ and FFmpeg (`ffmpeg`, `ffprobe`) installed on the training host.
No GPU or additional Python packages are needed. Copy the updated script to the training host.
Use the actual paths of your archives and audit; choose a new output directory:

```bash
python scripts/render_review_videos.py \
  --data-root "$HOME/gait-zips" \
  --audit "$WORK_ROOT/audit_unreviewed_v2/audit.json" \
  --out "$WORK_ROOT/video_review_v1" \
  --indoor-multi-name

python -m http.server 8765 --bind 127.0.0.1 \
  --directory "$WORK_ROOT/video_review_v1"
```

Forward port 8765 through an authenticated port forwarder, then open its
URL. Keep the preview directory private: it contains original recording names
and participant videos. The HTTP server does not itself add authentication.
Alternatively download the preview directory and open `index.html` locally.
The renderer does not start a server automatically. It refuses existing output
directories; after a failed run use a new path. Source temporary files are cleaned
on ordinary errors; completed previews and a failed-status manifest are retained.

For another selection, pass `--selection /path/to/selection.json` instead of
`--indoor-multi-name`. The file is a JSON array of exact `archive` and `path`
objects from the audit. Selection and preview generation never mark identity
mappings as reviewed. Inspect whether a video contains one continuous recording,
a cut/transition, multiple people, a correct walking-condition label and whether
it corresponds to one of the separately named recordings. None of these
properties can be established from a compound filename alone.
