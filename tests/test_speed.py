"""Known synthetic translations, no EJUST training or pretrained weights."""
import json
from itertools import permutations, product

import cv2
import numpy as np
from PIL import Image
import pytest

from thermal_gait.data.audit import audit
from thermal_gait.data.prepare import prepare, preprocess_frame
from thermal_gait.evaluation.speed import (
    evaluate_speed, expected_tie_scores, foreground_geometry, measure_clip, selected_windows, trajectory_speed,
)
from thermal_gait.evaluation import speed_runner
from thermal_gait.utils import file_hash, load_config


CAMERA = load_config("configs/classical_speed.yaml")["camera"]
PROTOCOL = load_config("configs/evaluation.yaml")


def test_robust_speed_known_units_direction_and_scale():
    t = np.arange(16)
    points = np.column_stack([30 + 2 * t, 70 + 0 * t]).astype(float)
    points[7, 0] += 1000
    result = trajectory_speed(t, points, np.full(16, 100.))
    assert result["image_px_per_frame"] == pytest.approx(2)
    assert result["body_heights_per_frame"] == pytest.approx(.02)
    scaled = trajectory_speed(t, points * 4, np.full(16, 400.))
    assert scaled["image_px_per_frame"] == pytest.approx(8)
    assert scaled["body_heights_per_frame"] == pytest.approx(.02)
    reverse = trajectory_speed(t, -points, np.full(16, 100.))
    assert reverse["image_px_per_frame"] == pytest.approx(2)
    assert reverse["velocity_xy_px_per_frame"][0] == pytest.approx(-2)
    stationary = trajectory_speed(t, np.full((16, 2), 50.), np.full(16, 100.))
    assert stationary["image_px_per_frame"] == 0


def test_windows_and_fits_do_not_bridge_gaps():
    indices = list(range(16)) + list(range(30, 46))
    assert selected_windows(indices) == [list(range(16)), list(range(30, 46))]
    with pytest.raises(ValueError, match="consecutive"):
        trajectory_speed([0, 1, 3], np.ones((3, 2)), [10, 10, 10])
    with pytest.raises(ValueError, match="contiguous"):
        selected_windows([0, 1, 3], 3)


def synthetic_clip(body_speed=1., camera_speed=2., textured=True):
    rng = np.random.default_rng(6)
    background = rng.integers(10, 50, (160, 256), dtype=np.uint8) if textured else np.full((160, 256), 25, np.uint8)
    frames = []
    for t in range(16):
        image = cv2.warpAffine(background, np.float32([[1, 0, camera_speed*t], [0, 1, 0]]),
                               (256, 160), borderMode=cv2.BORDER_REFLECT)
        x = round(65 + (body_speed + camera_speed) * t)
        image[40:125, x:x+18] = 220
        frame = Image.fromarray(image)
        cfg = {"work_width": 256, "reject_edge": True}
        geometry = foreground_geometry(frame, cfg)
        prepared, reason = preprocess_frame(frame, cfg)
        assert reason is None and np.array_equal(geometry["silhouette"], prepared["silhouette"])
        frames.append(geometry)
    return frames


@pytest.mark.parametrize("body_speed", [0., 1.])
def test_camera_pan_is_separated_from_body_motion(body_speed):
    result = measure_clip(list(range(16)), synthetic_clip(body_speed=body_speed), CAMERA)
    assert result["image_px_per_frame"] == pytest.approx(body_speed + 2, abs=.03)
    assert result["camera_correction_status"] == "ok"
    assert result["camera_corrected_image_px_per_frame"] == pytest.approx(body_speed, abs=.08)
    assert result["camera_corrected_body_heights_per_frame"] == pytest.approx(body_speed / 85, abs=.001)


def test_textureless_background_is_unavailable_not_zero_camera_motion():
    result = measure_clip(list(range(16)), synthetic_clip(textured=False), CAMERA)
    assert result["image_px_per_frame"] == pytest.approx(3)
    assert result["camera_correction_status"] == "unavailable"
    assert result["camera_corrected_body_heights_per_frame"] is None


def retrieval_rows():
    return [dict(sequence_id=f"{person}_{condition}", source_recording_id=f"{person}_{condition}",
                 person_id=person, condition=condition, environment="indoor", split="test",
                 body_heights_per_frame=value)
            for person, condition, value in [("a", "normal", 1.), ("b", "normal", 2.),
                                              ("a", "fast", 1.1), ("b", "fast", 1.9)]]


def test_scalar_speed_magnitude_is_preserved_and_same_source_excluded():
    results = evaluate_speed(retrieval_rows(), "body_heights_per_frame", PROTOCOL)["comparisons"]
    assert results["normal_to_fast"]["rank1"] == 1
    assert results["normal_to_fast"]["mAP"] == 1
    assert results["normal_to_normal"]["status"] == "unavailable"
    rows = retrieval_rows()
    rows[0]["content_fingerprint"] = rows[2]["content_fingerprint"] = "same content"
    duplicate = evaluate_speed(rows, "body_heights_per_frame", PROTOCOL)["comparisons"]["normal_to_fast"]
    assert duplicate["skipped_queries"] == 1 and duplicate["valid_queries"] == 1


def test_exact_speed_ties_do_not_depend_on_identity_order():
    rows = retrieval_rows()
    for row in rows:
        row["body_heights_per_frame"] = 0.
    for ordered in (rows, list(reversed(rows))):
        score = evaluate_speed(ordered, "body_heights_per_frame", PROTOCOL)["comparisons"]["normal_to_fast"]
        assert score["rank1"] == .5
        assert score["mAP"] == .75
        assert score["rank5"] == 1
        assert score["queries_with_score_ties"] == 2


def test_missing_measurement_does_not_silently_reduce_test_cohort():
    rows = retrieval_rows()
    rows[-1]["body_heights_per_frame"] = None
    score = evaluate_speed(rows, "body_heights_per_frame", PROTOCOL)["comparisons"]["normal_to_fast"]
    assert score["status"] == "unavailable"
    assert score["missing_measurements"] == ["b_fast"]
    assert score["queries"] == 2
    assert "rank1" not in score


def test_tie_average_matches_enumerating_all_admissible_rankings():
    scores = [3, 3, 3, 2, 1, 1]
    relevant = np.array([True, False, True, False, True, False])
    observed = []
    for first, last in product(permutations([0, 1, 2]), permutations([4, 5])):
        ranked = relevant[list(first) + [3] + list(last)]
        ranks = np.flatnonzero(ranked) + 1
        observed.append([ranked[0], ranked[:5].any(), np.mean(np.arange(1, len(ranks)+1) / ranks)])
    actual = expected_tie_scores(scores, relevant)
    assert [actual[k] for k in ("rank1", "rank5", "mAP")] == pytest.approx(np.mean(observed, axis=0))


@pytest.fixture
def prepared_synthetic(tmp_path):
    root = tmp_path / "originals"
    for person in range(6):
        for condition_index, condition in enumerate(["normal", "bag", "fast"]):
            folder = root / "all_squash_data_gray_frames_1" / f"Synthetic{person}_{condition}"
            folder.mkdir(parents=True)
            rng = np.random.default_rng(person * 10 + condition_index)
            background = rng.integers(10, 40, (96, 128), dtype=np.uint8)
            for t in range(20):
                array = background.copy()
                x = 25 + round((1 + person * .1 + (condition == "fast") * .4) * t)
                array[20:75, x:x+12] = 210 + person
                Image.fromarray(array).save(folder / f"{t}.jpeg", quality=98)
    audit_root, cache = tmp_path / "inventory", tmp_path / "cache"
    audit(root, audit_root, full_hash=True)
    prepare({"data_root": str(root), "inventory": str(audit_root / "inventory.json"), "cache_root": str(cache),
             "representation": "gray", "required_conditions": ["normal", "bag", "fast"],
             "preprocessing": {"work_width": 128, "reject_edge": True}, "minimum_clip_length": 16})
    return root, audit_root / "inventory.json", cache


def test_full_classical_measurement_preserves_artifacts_and_requires_new_output(prepared_synthetic, tmp_path, monkeypatch):
    root, inventory, cache = prepared_synthetic
    before = {p: file_hash(p) for p in cache.iterdir() if p.is_file()}
    monkeypatch.setattr(speed_runner, "plots", lambda *_: "Plotting skipped in synthetic unit test")
    cfg = load_config("configs/classical_speed.yaml")
    out = speed_runner.run_speed(root, inventory, cache, tmp_path / "speed", cfg, PROTOCOL)
    data = json.loads((out / "measurements.json").read_text())
    assert len(data) == 18
    assert all(row["content_fingerprint"] for row in data)
    assert all(row["clip_count"] == 4 and row["distinct_frames"] == 20 for row in data)
    assert all(row["physical_speed_m_s"] is None and row["fps"] is None for row in data)
    assert all(row["image_px_per_frame"] > 0 for row in data)
    scores = json.loads((out / "metrics.json").read_text())
    assert set(scores) == {"E17_pixel_speed", "E17_relative_speed", "E17_relative_speed_camera"}
    assert scores["E17_relative_speed"]["test"]["comparisons"]["normal_to_fast"]["status"] == "ok"
    assert json.loads((out / "status.json").read_text())["status"] == "completed"
    assert all(file_hash(p) == digest for p, digest in before.items())
    with pytest.raises(FileExistsError, match="NEW"):
        speed_runner.run_speed(root, inventory, cache, out, cfg, PROTOCOL)


def test_original_images_are_required_without_creating_fake_results(prepared_synthetic, tmp_path):
    _, inventory, cache = prepared_synthetic
    out = tmp_path / "missing-data-result"
    with pytest.raises(FileNotFoundError, match="Original frames required"):
        speed_runner.run_speed(tmp_path / "absent", inventory, cache, out, load_config("configs/classical_speed.yaml"), PROTOCOL)
    assert not out.exists()


def test_changed_source_frame_cannot_produce_metrics(prepared_synthetic, tmp_path):
    root, inventory, cache = prepared_synthetic
    row = json.loads(inventory.read_text())["recordings"][0]
    ref = min(row["frames"], key=lambda f:f["index"])
    (root / ref["path"]).write_bytes(b"changed source data")
    out = tmp_path / "changed-source-result"
    with pytest.raises(ValueError, match="audited inventory"):
        speed_runner.run_speed(root, inventory, cache, out, load_config("configs/classical_speed.yaml"), PROTOCOL)
    assert json.loads((out / "status.json").read_text())["status"] == "failed"
    assert not (out / "metrics.json").exists()
