"""
§5.0 전용 threshold T 관리.

두 모드 지원 (config.ladr.threshold_mode):
  - "fixed": 고정값 (config.ladr.threshold_fixed_value)
  - "topk_dynamic": 현재 frontier(확정된 채택 chunk)의 top-k 점수를 T로 사용,
    frontier가 커질수록 T가 점진적으로 상승 (단조 비감소 — §2.4 알고리즘의 break 최적화 전제조건)

§5.0은 2-level(문단->문장)만 다루므로 여기서는 "확정된 문장들의 점수 목록"을 frontier로 취급한다.
이 클래스는 §5.1 이후 전체 실험에서도 그대로 재사용 가능하도록 범용적으로 작성했다.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import List


@dataclass
class ThresholdTracker:
    mode: str = "fixed"
    fixed_value: float = 0.55
    topk_k: int = 5
    _frontier_scores: List[float] = field(default_factory=list)
    _current_T: float = float("-inf")

    def __post_init__(self):
        if self.mode == "fixed":
            self._current_T = self.fixed_value
        else:
            self._current_T = float("-inf")   # frontier가 비어있을 때는 아무것도 pruning하지 않음

    def current(self) -> float:
        return self._current_T

    def update_with_new_frontier_item(self, score: float) -> float:
        """frontier에 새 chunk가 추가될 때 호출. 단조 비감소를 보장한다."""
        self._frontier_scores.append(score)
        if self.mode == "topk_dynamic":
            sorted_scores = sorted(self._frontier_scores, reverse=True)
            if len(sorted_scores) >= self.topk_k:
                new_T = sorted_scores[self.topk_k - 1]
                self._current_T = max(self._current_T, new_T)   # 단조 비감소 강제
        # mode == "fixed"인 경우 T는 변하지 않음
        return self._current_T
