"""
Query 유형 (c) Multi-hop/cross-section query 생성.

서로 다른 두 섹션(기본: introduction 계열 vs conclusion/result 계열)에서 문단을 뽑아
LLM에게 "두 섹션 정보를 모두 조합해야 답할 수 있는 질문"을 생성하게 한다.
gold_para_ids에는 사용된 두 섹션의 대표 문단 id를 기록해, 나중에 정성적 확인 및
LSD 해석(실제로 두 지점 모두 drill-down 되는지)에 활용한다.

HotpotQA distractor로 보강하는 옵션(hotpotqa.enabled=true)은 향후 §5.1 확장 시 사용,
§5.0 pilot 단계에서는 기본적으로 QASPER 자체 문서 내 두 섹션 조합만 사용한다.
"""
from __future__ import annotations
from pathlib import Path
from typing import List, Optional, Tuple

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from common.schema import Document, Paragraph, GeneratedQuery
from common.llm_client import LLMClient

SYSTEM_PROMPT = (
    "You are constructing evaluation questions for a research-paper retrieval experiment. "
    "You will be given two excerpts from DIFFERENT sections of the same paper. "
    "Write ONE question that can only be answered correctly by combining information from "
    "BOTH excerpts (a genuine multi-hop question) — a question answerable from only one excerpt "
    "is not acceptable. Phrase it naturally, in English. Return ONLY the question text, nothing else."
)

_INTRO_KEYWORDS = ("introduction", "motivation", "background")
_CONCLUSION_KEYWORDS = ("conclusion", "result", "discussion", "experiment", "evaluation")


def _pick_section_paragraph(doc: Document, keywords: Tuple[str, ...]) -> Optional[Paragraph]:
    for p in doc.paragraphs:
        if any(k in p.section_name.lower() for k in keywords):
            if len(p.text) > 100:
                return p
    return None


def _fallback_pick(doc: Document, exclude_para_id: Optional[str]) -> Optional[Paragraph]:
    for p in doc.paragraphs:
        if p.para_id != exclude_para_id and len(p.text) > 100:
            return p
    return None


def generate_multihop_queries(doc: Document, count: int, llm: LLMClient) -> List[GeneratedQuery]:
    para_a = _pick_section_paragraph(doc, _INTRO_KEYWORDS) or _fallback_pick(doc, None)
    para_b = _pick_section_paragraph(doc, _CONCLUSION_KEYWORDS)
    if para_b is None or (para_a and para_b.para_id == para_a.para_id):
        para_b = _fallback_pick(doc, para_a.para_id if para_a else None)

    if para_a is None or para_b is None:
        return []   # 섹션 구조가 너무 단순해 두 지점을 못 뽑으면 이 문서는 (c) 유형 없이 진행

    user_prompt = (
        f"Excerpt 1 (section: {para_a.section_name}):\n{para_a.text[:500]}\n\n"
        f"Excerpt 2 (section: {para_b.section_name}):\n{para_b.text[:500]}"
    )

    queries = []
    for i in range(count):
        question = llm.chat(SYSTEM_PROMPT, user_prompt)
        queries.append(
            GeneratedQuery(
                query_id=f"{doc.doc_id}::c_multihop::{i}",
                doc_id=doc.doc_id,
                query_type="c_multihop",
                text=question,
                gold_para_ids=[para_a.para_id, para_b.para_id],
                source_section_ids=[para_a.section_name, para_b.section_name],
                reviewed=False,
            )
        )
    return queries


if __name__ == "__main__":
    from common.config_loader import load_config
    from common.llm_client import build_llm_client_from_config
    from data_prep.load_qasper import load_pilot_documents

    cfg = load_config()
    pilot = load_pilot_documents(cfg)
    doc0, _ = pilot[0]
    llm = build_llm_client_from_config(cfg)
    qs = generate_multihop_queries(doc0, cfg.query_types.c_multihop.count, llm)
    for q in qs:
        print(q)
