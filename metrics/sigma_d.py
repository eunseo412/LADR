"""
§5.0.4 / §5.3 Intra-query depth variance sigma_d.

한 query 내에서 문단별 depth의 표준편차. LADR-v2는 이질적 depth를 만들어야 하므로
sigma_d > 0 이어야 하고, global-level baseline은 정의상 상수 벡터라 sigma_d == 0 이어야 한다.
"""
from __future__ import annotations
import numpy as np


def sigma_d(depth_vector: np.ndarray) -> float:
    if depth_vector.size == 0:
        return float("nan")
    return float(np.std(depth_vector.astype(np.float64)))


def sigma_d_for_records(records: list) -> dict:
    """query_id -> sigma_d 매핑. records는 run_experiment 출력 스키마를 따른다."""
    out = {}
    for r in records:
        out[r["query_id"]] = sigma_d(np.array(r["depth_vector"]))
    return out
