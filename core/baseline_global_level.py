"""
SmartChunk류 "global single-level" baseline 시뮬레이션 (§5.0.5).

정의: 한 query에 대해 문서 전체에 단일한 level(문단 vs 문장)만 적용한다.
레벨 선택 규칙(단순화): query와 문서 전체 문단들의 평균 s_I가 특정 값 이상이면
"문장 단위가 전반적으로 더 유리하다"고 보고 전체를 drill-down, 아니면 전체를 문단 레벨 유지.
(SmartChunk 원 논문의 학습된 planner를 재현하는 것이 목적이 아니라, "문서 전체가 균일한
depth를 갖는다"는 정의적 특성 자체를 코드로 재현해 LADR과의 sigma_d 대비를 만드는 것이 목적.)

이 baseline의 depth_vector는 정의상 상수 벡터가 되므로 sigma_d == 0이 항상 성립해야 한다
-- 이는 §5.0.5에서 "이론적으로 sigma_d ≈ 0"을 코드 수준에서 자명하게 보장하는 역할을 한다.
"""
from __future__ import annotations
from typing import Dict, List

import numpy as np


def baseline_global_level_depth_vector(
    query_emb: np.ndarray,
    para_ids: List[str],
    para_emb: np.ndarray,
    global_level_threshold: float = 0.35,
) -> np.ndarray:
    """반환: para_ids와 같은 순서의 depth 배열 (전부 0 또는 전부 1인 상수 벡터)."""
    s_scores = para_emb @ query_emb
    mean_score = float(s_scores.mean())
    level = 1 if mean_score >= global_level_threshold else 0
    return np.full(shape=(len(para_ids),), fill_value=level, dtype=np.int32)
