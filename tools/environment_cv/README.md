# Experiment tools

Run commands from the experiment checkout with its Python environment. Use the work directory for dataset inputs, caches, generated figures, logs, and run outputs. Keep credentials and dataset-derived private artifacts outside Git.

## Mixed-environment and outdoor-only cross-validation

Load the repository's environment configuration and set the paths to the existing indoor folds and temporal-mask cache. The planner checks the split, class coverage, and job count without fitting any models.

```bash
set -a
source .env
set +a
study_work="${GAIT_STUDY_ROOT:-$HOME/gait-work-classification-v1}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$study_work/.cache}"
export TORCH_HOME="${TORCH_HOME:-$XDG_CACHE_HOME/torch}"
export HF_HOME="${HF_HOME:-$XDG_CACHE_HOME/huggingface}"
.venv/bin/python -u tools/environment_cv/run_environment_cv.py \
  --study-root "$study_work/indoor_cv_v1" \
  --mixed-cache "$study_work/cache_background_v4_pilot1" \
  --speed-geometry "$study_work/indoor_cv_open_v1/mixed_geometry.json" \
  --out "$study_work/environment_cv_v1" --stage plan
```

Use `--stage smoke` to check model execution and `--stage full` to fit and evaluate the folds. The measured-speed baseline in a full run requires existing geometry measurements. `--models` and `--folds` select subsets. The runner verifies any existing manifests and resolved experiment configurations before resuming.

## Notifications for the indoor extension

```bash
bash tools/environment_cv/launch_open_cv_ntfy.sh
```

The launcher invokes `scripts/run_open_experiments.py`, writes the batch log and exit code to its output root, and sends a notification on experiment completion or error. Provide the private HTTPS topic via the exported `NTFY_URL` environment variable or `.ntfy-url` in the output root. The output root defaults to `$HOME/gait-work-classification-v1/indoor_cv_open_v1`; `GAIT_STUDY_ROOT`, `OPEN_CV_ROOT`, and `MIXED_CACHE_ROOT` can be exported before launch to override the defaults.

To monitor a different batch that writes the same status layout, pass its output directory followed by the command to run.

```bash
.venv/bin/python tools/environment_cv/notify_batch.py "$batch_output" command args
```

## Report evidence

The dataset explorer scripts `render_preprocessing_examples.py` and `render_detection_timelines.py` generate evidence from the dataset inventory and preprocessing caches. Use their `--help` output to choose inputs, recordings, and output paths. The collectors in `tools/report_support/` take the report or source path as an argument.

## Bright-foreground indoor follow-up

Run from the experiment checkout with its `.env` loaded. This follow-up
keeps the original indoor folds, limits fitting to the six silhouette
configurations, and uses a separate cache and output directory. For each task
it scores frame-wise and temporal reference predictions on the same outdoor-free
test subset retained by the bright-foreground detector.

```bash
set -a
source .env
set +a
work="$HOME/gait-work-classification-v1"
.venv/bin/python -u tools/environment_cv/run_bright_foreground_cv.py \
  --study-root "$work/indoor_cv_v1" \
  --extension-root "$work/indoor_cv_open_v1" \
  --out "$work/bright_foreground_cv_v1" --stage full
```

The results are in `pooled_metrics.json`. The uncropped mask and box metrics
are in `geometry.json`. `--stage smoke` verifies batch execution. Use
`--include-legacy` with the explorer's preprocessing and timeline renderers
to display the same bright-foreground decisions.

The speed baseline reuses the saved bright-foreground folds and cached
silhouettes. It measures centroid motion before cropping and scores the same
outdoor-free test subsets as the silhouette comparison.

```bash
.venv/bin/python tools/environment_cv/run_bright_foreground_speed.py \
  --study-root "$work/indoor_cv_v1" --bright-root "$work/bright_foreground_cv_v1"
```

The result is `pooled_speed.json`. Per-recording apparent displacement is
saved in `speed_measurements.json` in pixels per source frame and body heights
per source frame.
