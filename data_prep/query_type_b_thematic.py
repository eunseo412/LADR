"""
Query 유형 (b) Coarse-grained/thematic query 생성.

LLM(OpenAI, 추후 로컬 교체 가능)에게 문서 전체의 섹션 이름 + 앞부분 요약 텍스트를 주고,
"이 논문의 전체적인 기여/결론은 무엇인가" 류의 요약형 질문을 생성하게 한다.
생성 결과는 바로 채택하지 않고 reviewed=False로 표시해 review_queries.py를 거치게 한다.
"""
from __future__ import annotations
from pathlib import Path
from typing import List

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from common.schema import Document, GeneratedQuery
from common.llm_client import LLMClient

SYSTEM_PROMPT = (
    "You are constructing evaluation questions for a research-paper retrieval experiment. "
    "Given a paper's section titles and opening excerpts, write ONE broad, thematic question "
    "that can only be answered by understanding the paper's overall contribution and conclusions "
    "(not a single sentence or paragraph). The question must be answerable purely from the paper's "
    "content, in English, phrased naturally as a research question a reader might ask. "
    "Return ONLY the question text, nothing else."
)


def _build_document_digest(doc: Document, max_paras: int = 6, max_chars_per_para: int = 300) -> str:
    lines = []
    seen_sections = []
    for p in doc.paragraphs:
        if p.section_name not in seen_sections:
            seen_sections.append(p.section_name)
        if len(lines) >= max_paras:
            break
        snippet = p.text[:max_chars_per_para]
        lines.append(f"[{p.section_name}] {snippet}")
    digest = f"Title: {doc.title}\nSections: {', '.join(seen_sections)}\n\n" + "\n".join(lines)
    return digest


def generate_thematic_queries(doc: Document, count: int, llm: LLMClient) -> List[GeneratedQuery]:
    digest = _build_document_digest(doc)
    queries = []
    for i in range(count):
        question = llm.chat(SYSTEM_PROMPT, digest)
        queries.append(
            GeneratedQuery(
                query_id=f"{doc.doc_id}::b_thematic::{i}",
                doc_id=doc.doc_id,
                query_type="b_thematic",
                text=question,
                gold_para_ids=[],   # thematic query는 특정 문단이 아니라 전체가 근거이므로 비워둠
                source_section_ids=None,
                reviewed=False,     # review_queries.py에서 검수 후 True로 갱신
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
    qs = generate_thematic_queries(doc0, cfg.query_types.b_thematic.count, llm)
    for q in qs:
        print(q)
