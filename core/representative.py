"""
§3.3-b 대표벡터 c_I 산출 방식 4종.

  (0) node_text_embedding : core/embed.py가 이미 계산해둔, 문단 전체 텍스트를 encoder에
                             직접 입력한 임베딩. 이 모듈에서는 계산하지 않고 그대로 전달만 받는다
                             (encoder 재호출 없이 기존 캐시를 재사용하기 위함).
  (1) mean_centroid       : children 평균 후 L2 재정규화.
  (2) medoid              : children 중, "자신을 대표값으로 삼았을 때 epsilon_I가 가장 작은" 점
                             (= 다른 모든 점까지의 최대 코사인 거리가 최소인 점). 단순 평균 거리가 아니라
                             §2.2의 epsilon_I 정의(최댓값 기준)와 일치시키기 위해 max-distance 기준으로 정의.
  (3) meb (minimum enclosing ball center / Chebyshev center)
                             : Badoiu-Clarkson 근사 알고리즘으로 유클리드 공간에서 근사 MEB 중심을 구한 뒤
                             unit sphere로 재정규화 (§2.2 "unit sphere 위의 Chebyshev center").

모든 함수는 children_emb: np.ndarray [m, d] (L2-normalized 가정) 를 받아 c_I: np.ndarray [d] 를 반환한다.
m==0인 예외 상황은 호출부(analysis/*.py)에서 걸러진다.
"""
from __future__ import annotations
from typing import Callable, Dict

import numpy as np


def _renormalize(v: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(v)
    if norm < 1e-12:
        return v
    return v / norm


def rep_mean_centroid(children_emb: np.ndarray) -> np.ndarray:
    """(1) mean-centroid: 평균 후 재정규화. children이 1개면 그 점 자체가 반환된다."""
    mean_vec = children_emb.mean(axis=0)
    return _renormalize(mean_vec)


def rep_medoid(children_emb: np.ndarray) -> np.ndarray:
    """(2) medoid: children 중 max_j ||x_i - x_j||_2 (자기 자신을 대표값으로 쓸 때의 epsilon)가
    가장 작은 점을 선택. §2.2의 epsilon_I = max distance 정의와 정확히 같은 기준으로 후보를 고른다."""
    m = children_emb.shape[0]
    if m == 1:
        return children_emb[0].copy()

    cos_sim_matrix = children_emb @ children_emb.T          # [m, m]
    cos_sim_matrix = np.clip(cos_sim_matrix, -1.0, 1.0)
    sq_dist_matrix = np.clip(2.0 - 2.0 * cos_sim_matrix, 0.0, None)
    dist_matrix = np.sqrt(sq_dist_matrix)                     # [m, m]

    max_dist_per_candidate = dist_matrix.max(axis=1)          # 각 후보를 c_I로 썼을 때의 epsilon_I
    best_idx = int(np.argmin(max_dist_per_candidate))
    return children_emb[best_idx].copy()


def rep_meb_center(children_emb: np.ndarray, n_iter: int = 200, seed: int = 0) -> np.ndarray:
    """(3) minimum enclosing ball center 근사 (Badoiu-Clarkson 1-center 근사 알고리즘).

    절차: 임의의 시작점에서 출발해, 매 반복마다 "현재 중심에서 가장 먼 점" 방향으로
    1/(t+1) 만큼 중심을 이동시킨다. 유클리드 공간에서 (1+eps)-근사를 보장하는 표준 스트리밍 알고리즘이며,
    구현이 간단해 embedding 차원(수백~1000)에서도 충분히 빠르다.
    마지막에 unit sphere로 재정규화해 "unit sphere 위의 Chebyshev center"라는 §2.2 정의에 맞춘다.
    """
    m = children_emb.shape[0]
    if m == 1:
        return children_emb[0].copy()

    rng = np.random.RandomState(seed)
    center = children_emb[rng.randint(m)].copy()

    for t in range(1, n_iter + 1):
        dists = np.linalg.norm(children_emb - center, axis=1)
        farthest_idx = int(np.argmax(dists))
        farthest_point = children_emb[farthest_idx]
        step = 1.0 / (t + 1)
        center = center + step * (farthest_point - center)

    return _renormalize(center)


REPRESENTATIVE_FUNCS: Dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "mean_centroid": rep_mean_centroid,
    "medoid": rep_medoid,
    "meb": rep_meb_center,
    # "node_text_embedding"은 encoder 출력을 그대로 쓰므로 이 딕셔너리에 포함하지 않는다
    # (analysis/bound_tightness_ablation.py에서 별도 분기 처리).
}


def compute_representative(method: str, children_emb: np.ndarray, node_text_emb: np.ndarray = None) -> np.ndarray:
    """method 이름 하나로 c_I를 계산하는 단일 진입점.
    method == "node_text_embedding" 인 경우 node_text_emb(= core/embed.py의 para_emb 한 행)를 그대로 반환."""
    if method == "node_text_embedding":
        if node_text_emb is None:
            raise ValueError("method='node_text_embedding' 인 경우 node_text_emb를 반드시 전달해야 합니다.")
        return node_text_emb
    if method not in REPRESENTATIVE_FUNCS:
        raise ValueError(f"알 수 없는 representative 방식: {method}. "
                          f"가능한 값: node_text_embedding, {list(REPRESENTATIVE_FUNCS.keys())}")
    return REPRESENTATIVE_FUNCS[method](children_emb)
