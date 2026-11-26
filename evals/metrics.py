"""Ranking metrics. Labels: 2 = great fit, 1 = okay, 0 = wrong (averages allowed)."""

import math

RELEVANT_AT = 1  # a job counts as relevant for recall if its label is >= 1


def dcg(gains: list[float]) -> float:
    return sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(gains))


def ndcg_at_k(ranked_ids: list[int], labels: dict[int, float], k: int = 10) -> float | None:
    """nDCG@k. Unlabelled jobs count as 0. None if the query has no relevant job."""
    ideal = dcg(sorted(labels.values(), reverse=True)[:k])
    if ideal == 0:
        return None
    return dcg([labels.get(i, 0) for i in ranked_ids[:k]]) / ideal


def recall_at_k(ranked_ids: list[int], labels: dict[int, float], k: int = 10) -> float | None:
    """Share of all relevant jobs that appear in the top k. None if none are relevant."""
    relevant = {i for i, g in labels.items() if g >= RELEVANT_AT}
    if not relevant:
        return None
    return len(relevant & set(ranked_ids[:k])) / len(relevant)


def p95(values: list[float]) -> float:
    s = sorted(values)
    return s[min(len(s) - 1, math.ceil(0.95 * len(s)) - 1)]


def mean(values: list[float | None]) -> float | None:
    vals = [v for v in values if v is not None]
    return sum(vals) / len(vals) if vals else None
