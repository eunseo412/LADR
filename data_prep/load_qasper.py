"""
allenai/qasper 로딩 + pilot 문서 샘플링 + 공통 스키마 정규화.

QASPER 원본 구조 (HF datasets allenai/qasper 기준):
  - full_text: {section_name: [...], paragraphs: [[para1, para2, ...], ...]}  (섹션별 문단 리스트)
  - qas: {question: [...], answers: [{answer: {evidence: [...], free_form_answer: ...}}], ...}

이 스크립트는:
  1. 문서를 seed 고정 후 무작위 샘플링 (config.dataset.n_pilot_docs 편)
  2. 각 문서를 Document/Paragraph/Sentence 스키마로 변환 (문장 분할은 간단한 규칙 기반)
  3. 각 문서의 QAItem 목록(원 질문 + evidence 문단 매핑)을 함께 추출
     -> query_type_a_factual.py 에서 이 evidence 매핑으로 "문단 1~2개로 좁게 특정되는 질문"을 필터링
  4. 결과를 pickle로 캐싱 (재실행 시 재계산 방지)
"""
from __future__ import annotations
import re
import random
import pickle
from pathlib import Path
from typing import List, Tuple

from datasets import load_dataset

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from common.config_loader import load_config
from common.schema import Document, Paragraph, Sentence, QAItem

from dotenv import load_dotenv
load_dotenv()

from pathlib import Path
from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])")


def split_sentences(paragraph_text: str) -> List[str]:
    """간단한 규칙 기반 문장 분할. 학술 논문 문단이라 nltk punkt 대신 정규식으로 충분히 안정적.
    필요시 이 함수만 교체하면 다른 분할기(spacy 등)로 바꿀 수 있다."""
    text = paragraph_text.strip()
    if not text:
        return []
    sents = _SENT_SPLIT_RE.split(text)
    return [s.strip() for s in sents if s.strip()]


def _paragraph_evidence_index(full_text: dict) -> dict:
    """문단 원문(strip 후 첫 80자 해시 대용)을 key로, para_id를 value로 하는 역인덱스.
    QASPER evidence 필드가 문단 원문 텍스트 그대로 들어있는 경우가 많아, 텍스트 매칭으로 para_id를 복원한다."""
    index = {}
    para_counter = 0
    for section_name, paragraphs in zip(full_text["section_name"], full_text["paragraphs"]):
        for p_text in paragraphs:
            key = p_text.strip()
            if key:
                index[key] = f"p{para_counter}"
            para_counter += 1
    return index


def _build_document(doc_id: str, title: str, full_text: dict) -> Tuple[Document, dict]:
    doc = Document(doc_id=doc_id, title=title, paragraphs=[])
    para_counter = 0
    text_to_paraid = {}
    for section_name, paragraphs in zip(full_text["section_name"], full_text["paragraphs"]):
        for p_text in paragraphs:
            p_text = p_text.strip()
            if not p_text:
                continue
            para_id = f"{doc_id}::p{para_counter}"
            sent_texts = split_sentences(p_text)
            sentences = [
                Sentence(sent_id=f"{para_id}::s{i}", text=s)
                for i, s in enumerate(sent_texts)
            ]
            doc.paragraphs.append(
                Paragraph(para_id=para_id, section_name=section_name, text=p_text, sentences=sentences)
            )
            text_to_paraid[p_text] = para_id
            para_counter += 1
    return doc, text_to_paraid


def _extract_qas(doc_id: str, qas: dict, text_to_paraid: dict) -> List[QAItem]:
    items = []
    questions = qas.get("question", [])
    answers_list = qas.get("answers", [])
    for q, ans_wrap in zip(questions, answers_list):
        evidence_para_ids = set()
        free_form = ""
        # ans_wrap["answer"]는 여러 annotator의 답변 리스트
        for ans in ans_wrap.get("answer", []):
            free_form = free_form or ans.get("free_form_answer", "") or ""
            for ev in ans.get("evidence", []) or []:
                ev_key = ev.strip()
                if ev_key in text_to_paraid:
                    evidence_para_ids.add(text_to_paraid[ev_key])
        items.append(
            QAItem(
                question=q,
                evidence_para_ids=sorted(evidence_para_ids),
                free_form_answer=free_form,
            )
        )
    return items


def load_pilot_documents(cfg) -> List[Tuple[Document, List[QAItem]]]:
    cache_file = Path(cfg.dataset.cache_dir) / f"pilot_{cfg.dataset.split}_{cfg.dataset.n_pilot_docs}_seed{cfg.seed}.pkl"
    if cache_file.exists():
        with open(cache_file, "rb") as f:
            return pickle.load(f)
    ds = load_dataset(cfg.dataset.name, split=cfg.dataset.split, revision="refs/convert/parquet")
    rng = random.Random(cfg.seed)
    indices = list(range(len(ds)))
    rng.shuffle(indices)

    results = []
    for idx in indices:
        if len(results) >= cfg.dataset.n_pilot_docs:
            break
        row = ds[idx]
        doc_id = row["id"]
        title = row.get("title", doc_id)
        full_text = row["full_text"]
        qas = row["qas"]

        doc, text_to_paraid = _build_document(doc_id, title, full_text)
        # 문단이 너무 적은 논문(파싱 실패 등)은 pilot에서 제외
        if len(doc.paragraphs) < 8:
            continue
        qa_items = _extract_qas(doc_id, qas, text_to_paraid)
        results.append((doc, qa_items))

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_file, "wb") as f:
        pickle.dump(results, f)

    return results


if __name__ == "__main__":
    cfg = load_config()
    pilot = load_pilot_documents(cfg)
    print(f"pilot 문서 수: {len(pilot)}")
    doc0, qas0 = pilot[0]
    print(f"예시 문서: {doc0.title} | 문단 수: {len(doc0.paragraphs)} | QA 수: {len(qas0)}")
