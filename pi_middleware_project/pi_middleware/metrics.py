"""Small helpers for summarising the decision log (used for Chapter Four)."""
from __future__ import annotations

import math
from collections import Counter
from typing import Dict, List


def percentile(values: List[float], q: float) -> float:
    if not values:
        return 0.0
    v = sorted(values)
    k = max(0, math.ceil(q / 100 * len(v)) - 1)
    return v[k]


def summarise(records: List[dict]) -> Dict[str, object]:
    lat = [r["latency_ms"] for r in records]
    return {
        "decisions": len(records),
        "by_action": dict(Counter(r["action"] for r in records)),
        "by_component": dict(Counter(r["component"] for r in records)),
        "latency_ms_mean": sum(lat) / len(lat) if lat else 0.0,
        "latency_ms_p95": percentile(lat, 95),
    }


def wilson_interval(successes: int, n: int, z: float = 1.96):
    """Wilson score interval for a proportion (Section 3.10)."""
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, centre - half), min(1.0, centre + half))
