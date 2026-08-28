"""
§5.0.4 / §5.0.7 within-type vs cross-type LSD 페어 생성.

같은 문서 내에서:
  - within-type  : 같은 query_type을 가진 query 쌍 (예: a_factual 2개끼리)
  - cross-type   : 서로 다른 query_type을 가진 query 쌍 (예: a_factual vs b_thematic)
각 쌍에 대해 LSD(simple, fine)를 계산해 리스트로 반환한다.
이 리스트는 그대로 stats/run_wilcoxon_test.py에 전달된다.

주의: within-type 쌍은 같은 유형이 문서당 2개 이상 있어야 생기므로 (config 기준 a_factual만
count=2), 현재 pilot 설계에서는 within-type 비교가 a_factual 유형에서만 발생한다. b/c는
문서당 1개뿐이라 within-type 쌍이 만들어지지 않는다 — 이는 §5.0.7에서 명시할 제약사항이다.
"""
from __future__ import annotations
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from metrics.lsd import lsd_simple, lsd_fine


def _group_by_doc(records: List[dict]) -> Dict[str, List[dict]]:
    by_doc = defaultdict(list)
    for r in records:
        by_doc[r["doc_id"]].append(r)
    return by_doc


def build_lsd_pairs(records: List[dict]) -> Tuple[List[float], List[float], List[float], List[float]]:
    """반환: (within_simple, within_fine, cross_simple, cross_fine) — 각각 float 리스트."""
    by_doc = _group_by_doc(records)

    within_simple, within_fine = [], []
    cross_simple, cross_fine = [], []

    for doc_id, doc_records in by_doc.items():
        for r1, r2 in combinations(doc_records, 2):
            d1 = np.array(r1["depth_vector"])
            d2 = np.array(r2["depth_vector"])
            if d1.shape != d2.shape:
                continue   # 방어적 처리 (파싱 실패 등으로 para_order 불일치 시 스킵)

            s = lsd_simple(d1, d2)
            fdist = lsd_fine(d1, d2)

            if r1["query_type"] == r2["query_type"]:
                within_simple.append(s)
                within_fine.append(fdist)
            else:
                cross_simple.append(s)
                cross_fine.append(fdist)

    return within_simple, within_fine, cross_simple, cross_fine
