import io
import json
import zipfile

import numpy as np
import pytest
from PIL import Image

from thermal_gait.data.audit import audit, parse_frame, FrameReader
from thermal_gait.data.dataset import IdentityBatchSampler
from thermal_gait.data.prepare import letterbox, preprocess_frame, valid_starts
from thermal_gait.data.splits import make_splits, validate_splits


def jpeg(value=80):
    stream = io.BytesIO()
    Image.new("L", (40, 30), value).save(stream, format="JPEG")
    return stream.getvalue()


def test_zip_shards_are_one_recording_in_numeric_order(tmp_path):
    prefix = "derived_data/all_squash_data_gray_frames_1/Example_speed"
    for shard, frames in enumerate([[0, 10, 2], [1, 2, 3]]):
        with zipfile.ZipFile(tmp_path / f"{shard}.zip", "w") as z:
            for frame in frames:
                z.writestr(f"{prefix}/{frame}.jpeg", jpeg(frame))
    result = audit(tmp_path, tmp_path / "audit", full_hash=True)
    rows = json.loads((tmp_path / "audit/inventory.json").read_text())["recordings"]
    assert len(rows) == 1
    assert [r["index"] for r in rows[0]["frames"]] == [0, 1, 2, 3, 10]
    assert rows[0]["condition"] == "fast"
    assert "spans_archives" in rows[0]["quality_flags"]
    assert "frame_index_gaps" in rows[0]["quality_flags"]
    assert result["duplicate_paths_deduplicated"] == 1


def test_conflicting_duplicate_is_rejected(tmp_path):
    path = "derived_data/all_squash_data_gray_frames_1/Example_normal/0.jpeg"
    for i in range(2):
        with zipfile.ZipFile(tmp_path / f"{i}.zip", "w") as z:
            z.writestr(path, jpeg(i * 100))
    with pytest.raises(ValueError, match="Conflicting"):
        audit(tmp_path, tmp_path / "audit")


def test_derivatives_share_source_and_name_normalization():
    gray = parse_frame("derived_data/all_squash_data_gray_frames_1/  Example  Person_speed/2.jpeg")
    rgb = parse_frame("derived_data/all_squash_data_RGB_frames/example person_fast/2.jpeg")
    assert gray["source_recording_id"] == rgb["source_recording_id"]
    assert gray["person_id"] == rgb["person_id"]
    with pytest.raises(ValueError):
        parse_frame("../unknown/person_normal/0.jpeg")


def rows_for_splits():
    return [{"person_id": str(i), "sequence_id": f"{i}_{j}", "source_recording_id": f"r{i}_{j}",
             "content_fingerprint": f"hash{i}_{j}", "condition": condition, "environment": "indoor"}
            for i in range(12) for j, condition in enumerate(["normal", "bag", "fast"])]


def test_splits_reproducible_disjoint_and_leakage_rejected():
    rows = rows_for_splits()
    split = make_splits(rows, 42)
    assert split == make_splits(list(reversed(rows)), 42)[::-1]
    assert {s: len({r["person_id"] for r in split if r["split"] == s}) for s in ["train", "val", "test"]} == {
        "train": 8, "val": 2, "test": 2,
    }
    leaked = [dict(r) for r in split]
    leaked[0]["split"] = "val" if leaked[0]["split"] == "train" else "train"
    with pytest.raises(ValueError, match="leakage"):
        validate_splits(leaked)
    copied = [dict(r) for r in split]
    copied[-1]["content_fingerprint"] = copied[0]["content_fingerprint"]
    with pytest.raises(ValueError, match="leakage"):
        validate_splits(copied)


def test_clips_do_not_jump_missing_frames():
    indices = [0, 1, 2, 3, 8, 9, 10, 11, 12]
    assert valid_starts(indices, 4).tolist() == [0, 4, 5]
    assert valid_starts(indices, 3, stride=2).tolist() == [4]
    assert valid_starts(indices, 10).tolist() == []


def test_preprocessing_removes_overlay_and_preserves_shape():
    frame = np.full((120, 160), 40, np.uint8)
    frame[30:100, 70:90] = 230  # tall synthetic foreground
    frame[:15, :20] = 255       # temperature overlay
    result, reason = preprocess_frame(Image.fromarray(frame), {
        "work_width": 160, "exclude_regions": [[0, 0, .15, .15]], "reject_edge": True,
        "thermal_size": [64, 64], "silhouette_size": [64, 44],
    })
    assert result is not None and reason is None
    assert result["silhouette"].shape == (64, 44)
    assert set(np.unique(result["silhouette"])) == {0, 255}
    ys, xs = np.where(result["silhouette"])
    assert (ys.max() - ys.min()) > 2 * (xs.max() - xs.min())
    blank, _ = preprocess_frame(Image.new("L", (160, 120), 40), {"work_width": 160})
    assert blank is None


def test_pk_sampler_resume_and_distinct_recordings():
    sampler = IdentityBatchSampler(rows_for_splits(), 3, 2, 4, seed=7)
    sampler.epoch = 3
    batches = list(sampler)
    assert batches == list(sampler)
    for batch in batches:
        indices = [i for i, _ in batch]
        assert len(set(indices)) == 6
        assert len({rows_for_splits()[i]["person_id"] for i in indices}) == 3


def test_changed_source_frame_is_rejected(tmp_path):
    path = tmp_path / "frame.jpeg"
    path.write_bytes(jpeg())
    with FrameReader(tmp_path) as reader:
        with pytest.raises(ValueError, match="differs from"):
            reader.read({"path": path.name, "archive": None, "fingerprint": "0" * 64})


def test_shared_frame_cannot_cross_identity_splits():
    rows = make_splits(rows_for_splits())
    a = next(r for r in rows if r["split"] == "train")
    b = next(r for r in rows if r["split"] == "test")
    a["frame_fingerprints"] = ["shared"]
    b["frame_fingerprints"] = ["shared"]
    with pytest.raises(ValueError, match="Duplicate frame leakage"):
        validate_splits(rows)
