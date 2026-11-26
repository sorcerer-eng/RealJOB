import math

from evals.metrics import dcg, mean, ndcg_at_k, p95, recall_at_k

LABELS = {1: 2, 2: 1, 3: 0, 4: 2}


def test_perfect_ranking_scores_1():
    assert ndcg_at_k([1, 4, 2, 3], LABELS) == 1.0


def test_worse_ranking_scores_lower():
    assert ndcg_at_k([3, 2, 1, 4], LABELS) < ndcg_at_k([1, 2, 3, 4], LABELS) < 1


def test_ndcg_value():
    # ranked: 3 (0), 1 (2) -> dcg = 3/log2(3); ideal: 2,2,1 -> 3 + 3/log2(3) + 1/2
    got = ndcg_at_k([3, 1], LABELS)
    assert math.isclose(got, (3 / math.log2(3)) / (3 + 3 / math.log2(3) + 0.5))


def test_unlabelled_jobs_count_as_zero():
    assert ndcg_at_k([99, 1], LABELS) < ndcg_at_k([1, 99], LABELS)


def test_no_relevant_jobs_gives_none():
    assert ndcg_at_k([1], {1: 0}) is None
    assert recall_at_k([1], {1: 0}) is None


def test_recall():
    assert recall_at_k([1, 2, 3], LABELS) == 2 / 3          # relevant: 1, 2, 4
    assert recall_at_k([1, 2, 3, 4], LABELS, k=2) == 2 / 3


def test_helpers():
    assert dcg([]) == 0
    assert mean([None, 1, 3]) == 2 and mean([None]) is None
    assert p95(list(range(1, 101))) == 95
