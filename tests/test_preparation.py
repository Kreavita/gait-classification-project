import io
import json
import zipfile

import numpy as np
import pytest
from PIL import Image

from thermal_gait.data.audit import audit
from thermal_gait.data.dataset import ClipDataset
from thermal_gait.data.prepare import prepare, select_cohort
from thermal_gait.data.splits import validate_splits


def test_zip_to_cache_and_deterministic_clips(tmp_path):
    archive = tmp_path / "synthetic.zip"
    with zipfile.ZipFile(archive, "w") as z:
        for person in range(6):
            for condition in ["normal", "bag"]:
                for frame in range(8):
                    image = np.full((80, 100), 30 + person, dtype=np.uint8)
                    image[15:65, 40 + frame:50 + frame] = 180 + person + (10 if condition == "bag" else 0)
                    buffer = io.BytesIO()
                    Image.fromarray(image).save(buffer, format="JPEG")
                    z.writestr(f"derived_data/all_squash_data_gray_frames_1/Test{person}_{condition}/{frame}.jpeg", buffer.getvalue())
    audit(tmp_path, tmp_path / "manifests", full_hash=True)
    cfg = {
        "data_root": str(tmp_path), "inventory": str(tmp_path / "manifests/inventory.json"),
        "cache_root": str(tmp_path / "cache"), "representation": "gray",
        "minimum_clip_length": 4, "preprocessing": {"work_width": 100, "thermal_size": [32, 32]},
    }
    manifest = prepare(cfg)
    validate_splits(manifest["recordings"])
    assert len(manifest["recordings"]) == 12
    assert manifest == prepare(cfg)
    dataset = ClipDataset(manifest["recordings"], cfg["cache_root"], "thermal", 4, eval_clips=2)
    assert dataset[0]["frames"].shape == (4, 1, 32, 32)
    assert np.array_equal(dataset[0]["frames"], dataset[0]["frames"])
    cfg["split_seed"] = 123
    with pytest.raises(ValueError, match="Cache recipe changed"):
        prepare(cfg)


def test_cohort_selection_precedes_split_and_is_result_independent():
    rows = [{"person_id": str(p), "sequence_id": f"{p}_{c}", "condition": c}
            for p in range(8) for c in ["normal", "bag", "fast"]]
    rows = [r for r in rows if r["sequence_id"] != "0_bag"]
    selected, excluded = select_cohort(rows, ["normal", "bag", "fast"])
    assert len(selected) == 21 and len(excluded) == 2
    assert all(r["person_id"] != "0" for r in selected)
    assert all(r["missing_conditions"] == ["bag"] for r in excluded)
