"""
§5.0.4 Layer Selection Divergence (LSD) 계산.

두 depth_vector(같은 문서, 같은 para_order로 정렬된) 사이의 거리:
  - simple: 문단별 depth가 다른 비율
  - fine  : 문단별 depth 절대차의 평균 (§5.0에서는 depth가 {0,1}뿐이라 simple과 값이 같지만,
            추후 §5.1에서 D_max>1로 일반화될 때를 대비해 별도 함수로 분리해둔다)
"""
from __future__ import annotations
import numpy as np


def lsd_simple(depth_a: np.ndarray, depth_b: np.ndarray) -> float:
    assert depth_a.shape == depth_b.shape
    return float(np.mean(depth_a != depth_b))


def lsd_fine(depth_a: np.ndarray, depth_b: np.ndarray) -> float:
    assert depth_a.shape == depth_b.shape
    return float(np.mean(np.abs(depth_a.astype(np.float64) - depth_b.astype(np.float64))))
