"""Ranking metrics shared by match/ (CV ranking for a JD) and rag/ (chunk retrieval for a question)."""
from __future__ import annotations

import math


def precision_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    return sum(x in relevant for x in ranked[:k]) / k if k else 0.0


def recall_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    return sum(x in relevant for x in ranked[:k]) / len(relevant) if relevant else 0.0


def mrr(ranked: list[str], relevant: set[str]) -> float:
    return next((1.0 / i for i, x in enumerate(ranked, 1) if x in relevant), 0.0)


def ndcg_at_k(ranked: list[str], gains: dict[str, float], k: int) -> float:
    """Graded relevance (gain 0/1/2...), DCG with log2 discount, normalised by the ideal ordering."""
    dcg = sum(gains.get(x, 0.0) / math.log2(i + 1) for i, x in enumerate(ranked[:k], 1))
    ideal = sorted(gains.values(), reverse=True)[:k]
    idcg = sum(g / math.log2(i + 1) for i, g in enumerate(ideal, 1))
    return dcg / idcg if idcg else 0.0


def _selfcheck() -> None:
    r = ["a", "b", "c", "d"]
    assert precision_at_k(r, {"a", "c"}, 2) == 0.5
    assert recall_at_k(r, {"a", "c", "z"}, 3) == 2 / 3
    assert mrr(r, {"c"}) == 1 / 3
    assert abs(ndcg_at_k(r, {"a": 2, "b": 1}, 2) - 1.0) < 1e-9
    assert ndcg_at_k(["b", "a"], {"a": 2, "b": 1}, 2) < 1.0
    print("metrics selfcheck OK")


if __name__ == "__main__":
    _selfcheck()
