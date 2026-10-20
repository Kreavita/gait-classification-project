import numpy as np
import pytest

from thermal_gait.evaluation.metrics import bootstrap_retrieval, retrieval, verification
from thermal_gait.evaluation.protocol import evaluate_embeddings


def test_known_ranking_and_average_precision():
    scores = [[.9, .8, .7, .6], [.1, .9, .3, .8]]
    result = retrieval(scores, ["a", "b"], ["a", "b", "a", "b"], np.ones((2, 4), bool))
    assert result["rank1"] == 1
    assert result["mAP"] == pytest.approx(((1 + 2 / 3) / 2 + 1) / 2)


@pytest.mark.parametrize("scores,auc,eer", [
    ([.9, .8, .2, .1], 1, 0),
    ([.1, .2, .8, .9], 0, 1),
    ([.5, .5, .5, .5], .5, .5),
])
def test_verification_ties_and_extremes(scores, auc, eer):
    result = verification(scores, [True, True, False, False])
    assert result["roc_auc"] == pytest.approx(auc)
    assert result["eer"] == pytest.approx(eer)


def test_no_self_recording_even_across_modalities():
    rows = [
        {"person_id": "a", "condition": "normal", "source_recording_id": "a1", "split": "test"},
        {"person_id": "a", "condition": "normal", "source_recording_id": "a1", "split": "test"},
        {"person_id": "b", "condition": "normal", "source_recording_id": "b1", "split": "test"},
        {"person_id": "a", "condition": "bag", "source_recording_id": "a2", "split": "test"},
        {"person_id": "b", "condition": "bag", "source_recording_id": "b2", "split": "test"},
    ]
    vectors = [[1, 0], [1, 0], [0, 1], [1, 0], [0, 1]]
    result = evaluate_embeddings(vectors, rows, {}, bootstrap=50)
    assert result["comparisons"]["normal_to_normal"]["status"] == "unavailable"
    bag = result["comparisons"]["normal_to_bag"]
    assert bag["rank1"] == 1
    assert bag["verification"]["eer"] == 0
    assert bag["confidence_interval"]["intervals"]["rank1"] == [1, 1]


def test_no_positive_is_not_reported_as_zero():
    result = retrieval([[1, .3]], ["c"], ["a", "b"], [[True, True]])
    assert result["status"] == "unavailable"
    assert "rank1" not in result
    assert verification([1, 2], [False, False])["status"] == "unavailable"


def test_bootstrap_is_by_identity_and_deterministic():
    rows = [{"person_id": "a", "rank1": 1, "rank5": 1, "mAP": 1}] * 10
    rows += [{"person_id": "b", "rank1": 0, "rank5": 0, "mAP": 0}]
    assert bootstrap_retrieval(rows, 42, 100) == bootstrap_retrieval(rows, 42, 100)
