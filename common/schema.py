"""
파이프라인 전체에서 공유하는 데이터 스키마 정의.
dataclass로 고정해두어 단계 간 필드 불일치를 방지한다.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class Sentence:
    sent_id: str          # f"{doc_id}::{para_id}::s{idx}"
    text: str


@dataclass
class Paragraph:
    para_id: str           # f"{doc_id}::p{idx}"
    section_name: str
    text: str              # 문단 전체 원문 (node text embedding 계산에 사용)
    sentences: List[Sentence] = field(default_factory=list)


@dataclass
class Document:
    doc_id: str
    title: str
    paragraphs: List[Paragraph] = field(default_factory=list)


@dataclass
class QAItem:
    """QASPER 원본 질문 하나 + evidence 문단 id 목록 (query 유형 a 후보 필터링에 사용)."""
    question: str
    evidence_para_ids: List[str]
    free_form_answer: str = ""


@dataclass
class GeneratedQuery:
    """실험에 사용될 최종 query 하나 (원본 a유형이든 LLM 생성 b/c유형이든 동일 스키마)."""
    query_id: str          # f"{doc_id}::{query_type}::{idx}"
    doc_id: str
    query_type: str        # "a_factual" | "b_thematic" | "c_multihop"
    text: str
    gold_para_ids: List[str] = field(default_factory=list)   # 정답/근거 문단 id (sanity check용, 없으면 빈 리스트)
    source_section_ids: Optional[List[str]] = None            # c_multihop 생성 시 사용한 섹션들 (추적용)
    reviewed: bool = False   # 사람 검수 통과 여부 (b, c 유형만 해당, a는 원본이라 기본 True 처리)
