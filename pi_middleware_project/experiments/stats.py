"""Statistics from Section 3.10: Wilson intervals, exact McNemar test, Holm correction."""
from __future__ import annotations

import math
from typing import Dict, List

from pi_middleware.metrics import wilson_interval  # noqa: F401  (re-exported)


def mcnemar_exact(base: List[bool], other: List[bool]) -> Dict[str, float]:
    """Exact two-sided McNemar test on paired binary outcomes (one per case)."""
    assert len(base) == len(other)
    b = sum(1 for x, y in zip(base, other) if x and not y)   # base succeeded, other did not
    c = sum(1 for x, y in zip(base, other) if y and not x)   # other succeeded, base did not
    n = b + c
    if n == 0:
        return {"b": b, "c": c, "p": 1.0}
    k = min(b, c)
    p = 2 * sum(math.comb(n, i) for i in range(k + 1)) * 0.5 ** n
    return {"b": b, "c": c, "p": min(1.0, p)}


def holm(pvalues: List[float]) -> List[float]:
    """Holm-Bonferroni adjusted p-values, returned in the original order."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adj = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adj[i] = running
    return adj
