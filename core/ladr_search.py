"""
§2.4 Bound-Gated Adaptive Descent — §5.0 실험용 2-level(문단 -> 문장) 축소판.

§5.0의 목적은 recall/latency 최적화가 아니라 "문단별 최종 depth가 query에 따라
실제로 달라지는가"를 확인하는 것이므로, 이 모듈은 임의 깊이 재귀 대신
D_max=1 (문단 -> 문장) 만 지원하는 단순화된 버전으로 작성한다.
§5.1 이후 전체 실험에서 임의 깊이로 일반화할 때는 이 파일의 구조를 그대로 확장한다
(root_nodes를 문단이 아니라 최상위 chunk로, children을 하위 chunk로 바꾸기만 하면 됨).

반환값의 핵심은 depth_vector: 문단 para_id -> 최종 도달 depth (0 또는 1).
  0 = 문단 대표 임베딩 수준에서 멈춤 (bound 미달로 pruning 되었거나, 그냥 채택만 됨)
  1 = 문장 단위까지 drill-down

주의: pruning된 문단(0)과 "문단 레벨에서 채택되어 그대로 유지된" 문단(역시 0)을
     구분해야 할 수 있어, depth_vector 외에 status_vector(pruned/kept_coarse/drilled)도 함께 기록한다.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Literal

import numpy as np

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from core.threshold import ThresholdTracker

Status = Literal["pruned", "kept_coarse", "drilled"]


@dataclass
class ParaSearchResult:
    para_id: str
    s_I: float                  # q · c_I
    epsilon_I: float
    upper_bound: float          # s_I + epsilon_I
    depth: int                  # 0 or 1
    status: Status
    max_child_score: float = float("nan")   # drilled인 경우 max_j q·x_j (§5.0-B 실험과 공유되는 값)


@dataclass
class SearchOutcome:
    doc_id: str
    query_id: str
    results: List[ParaSearchResult] = field(default_factory=list)

    def depth_vector(self, para_order: List[str]) -> np.ndarray:
        """para_order(문서 내 문단 고정 순서)에 맞춰 depth 배열을 재정렬해 반환.
        §5.0의 LSD/sigma_d 계산은 문단 순서가 query 간에 항상 동일해야 하므로 이 함수로 정렬을 강제한다."""
        depth_by_id = {r.para_id: r.depth for r in self.results}
        return np.array([depth_by_id[pid] for pid in para_order], dtype=np.int32)


def ladr_search_2level(
    query_emb: np.ndarray,          # [d]
    para_ids: List[str],
    para_emb: np.ndarray,           # [n_para, d]  c_I
    epsilon_by_para: Dict[str, float],
    sent_ids_by_para: Dict[str, List[str]],
    sent_emb_by_para: Dict[str, np.ndarray],
    threshold_tracker: ThresholdTracker,
    doc_id: str,
    query_id: str,
) -> SearchOutcome:
    """§2.4 알고리즘의 2-level(D_max=1) 축소판.

    - 모든 문단에 대해 s_I = q·c_I, upper_bound = s_I+epsilon_I 계산
    - upper_bound가 현재 T 미만이면 안전하게 pruning (status="pruned", depth=0)
    - 그 외 문단은 문장 단위로 drill-down (status="drilled", depth=1),
      drill-down 후 max_j q·x_j를 max_child_score로 기록 (frontier 갱신에 사용)
    - D_max=1이므로 "kept_coarse"(더 내려갈 레벨이 없어 그대로 채택)는 이 축소판에서는
      발생하지 않지만, 상위 호환을 위해 status enum에는 남겨둔다.
    """
    outcome = SearchOutcome(doc_id=doc_id, query_id=query_id)

    # 1) 문단 레벨 upper bound를 먼저 전부 계산해 내림차순 정렬 (best-first 순서, §2.4 PQ와 동일 취지)
    s_scores = para_emb @ query_emb   # [n_para]
    order = np.argsort(-s_scores)     # 내림차순 index

    for idx in order:
        para_id = para_ids[idx]
        s_I = float(s_scores[idx])
        eps_I = epsilon_by_para[para_id]
        ub = s_I + eps_I
        T = threshold_tracker.current()

        if ub < T:
            outcome.results.append(
                ParaSearchResult(para_id=para_id, s_I=s_I, epsilon_I=eps_I,
                                  upper_bound=ub, depth=0, status="pruned")
            )
            continue

        # drill-down: 문장 단위 계산
        sent_ids = sent_ids_by_para[para_id]
        sent_emb = sent_emb_by_para[para_id]
        if sent_emb.shape[0] == 0:
            # 문장이 없는 예외적 문단(파싱 실패 등)은 문단 레벨 그대로 채택
            outcome.results.append(
                ParaSearchResult(para_id=para_id, s_I=s_I, epsilon_I=eps_I,
                                  upper_bound=ub, depth=0, status="kept_coarse")
            )
            continue

        child_scores = sent_emb @ query_emb
        max_child_score = float(child_scores.max())

        # soundness 실시간 점검 (§5.0-B와 동일 취지의 assert) — 위반 시 구현 버그이므로 즉시 에러
        assert max_child_score <= ub + 1e-6, (
            f"soundness violation: M_I({max_child_score:.6f}) > U_I({ub:.6f}) at {para_id}"
        )

        outcome.results.append(
            ParaSearchResult(para_id=para_id, s_I=s_I, epsilon_I=eps_I,
                              upper_bound=ub, depth=1, status="drilled",
                              max_child_score=max_child_score)
        )
        threshold_tracker.update_with_new_frontier_item(max_child_score)

    return outcome
