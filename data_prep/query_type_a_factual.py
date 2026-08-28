"""
Query 유형 (a) Fine-grained factual query 구성.

QASPER 원 질문 중 evidence_para_ids가 1~2개 문단으로 "좁게" 특정되는 것만 채택한다.
(evidence가 3개 이상 문단에 걸쳐 있으면 이미 thematic/multi-hop에 가까운 질문이라 (a) 취지에 안 맞음)

문서당 config.query_types.a_factual.count 개를 무작위(seed 고정)로 선택한다.
후보가 부족하면 있는 만큼만 채택하고 로그를 남긴다 (해당 문서는 §5.0.3에서 자동으로 query 수가 줄어듦).
"""
from __future__ import annotations
import random
from pathlib import Path
from typing import List

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from common.schema import Document, QAItem, GeneratedQuery


def select_factual_queries(doc: Document, qa_items: List[QAItem], count: int, seed: int) -> List[GeneratedQuery]:
    candidates = [
        qa for qa in qa_items
        if 1 <= len(qa.evidence_para_ids) <= 2 and qa.question.strip()
    ]
    rng = random.Random(seed + hash(doc.doc_id) % (10**6))
    rng.shuffle(candidates)
    chosen = candidates[:count]

    queries = []
    for i, qa in enumerate(chosen):
        queries.append(
            GeneratedQuery(
                query_id=f"{doc.doc_id}::a_factual::{i}",
                doc_id=doc.doc_id,
                query_type="a_factual",
                text=qa.question,
                gold_para_ids=qa.evidence_para_ids,
                source_section_ids=None,
                reviewed=True,   # 원본 QASPER 질문이므로 별도 사람 검수 불필요
            )
        )
    return queries


if __name__ == "__main__":
    from common.config_loader import load_config
    from data_prep.load_qasper import load_pilot_documents

    cfg = load_config()
    pilot = load_pilot_documents(cfg)
    doc0, qas0 = pilot[0]
    qs = select_factual_queries(doc0, qas0, cfg.query_types.a_factual.count, cfg.seed)
    for q in qs:
        print(q)
