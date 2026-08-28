"""
pilot 문서 전체 x query 전체에 대해 LADR-v2(2-level 축소판)를 실행하고,
{doc_id, query_id, query_type, depth_vector, para_order, raw_results} 레코드를 저장한다.

이 스크립트의 출력(jsonl/parquet)은 이후
  - metrics/lsd.py, metrics/sigma_d.py           (§5.0 LSD/σ_d 계산)
  - run_experiment/sanity_check_factual.py       (§5.0.4 정성적 확인)
  - §5.0-B bound tightness 분석 (raw_results 안의 s_I, epsilon_I, upper_bound, max_child_score)
에서 공통으로 재사용된다 — 재계산 없이 이 결과만으로 이후 단계를 모두 수행 가능하도록
raw_results를 결과 스키마에 전부 포함시킨다.
"""
from __future__ import annotations
import pickle
from dataclasses import asdict
from pathlib import Path
from typing import List

import numpy as np
from tqdm import tqdm

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from common.config_loader import load_config
from common.schema import Document, GeneratedQuery
from data_prep.load_qasper import load_pilot_documents
from core.embed import build_embedder_from_config
from core.epsilon import compute_epsilon_for_document
from core.threshold import ThresholdTracker
from core.ladr_search import ladr_search_2level


def run_ladr_for_document(cfg, doc: Document, queries: List[GeneratedQuery], embedder) -> List[dict]:
    doc_emb = embedder.embed_document(doc)
    epsilon_by_para = compute_epsilon_for_document(doc_emb)
    para_order = doc_emb["para_ids"]   # 문서 내 고정 순서 -- 모든 query가 이 순서로 depth_vector를 정렬

    doc_queries = [q for q in queries if q.doc_id == doc.doc_id]
    query_texts = [q.text for q in doc_queries]
    if not query_texts:
        return []
    query_embs = embedder.embed_queries(query_texts)

    records = []
    for q, q_emb in zip(doc_queries, query_embs):
        tracker = ThresholdTracker(
            mode=cfg.ladr.threshold_mode,
            fixed_value=cfg.ladr.threshold_fixed_value,
            topk_k=cfg.ladr.topk_dynamic_k,
        )
        outcome = ladr_search_2level(
            query_emb=q_emb,
            para_ids=para_order,
            para_emb=doc_emb["para_emb"],
            epsilon_by_para=epsilon_by_para,
            sent_ids_by_para=doc_emb["sent_ids_by_para"],
            sent_emb_by_para=doc_emb["sent_emb_by_para"],
            threshold_tracker=tracker,
            doc_id=doc.doc_id,
            query_id=q.query_id,
        )
        depth_vec = outcome.depth_vector(para_order)
        records.append({
            "doc_id": doc.doc_id,
            "query_id": q.query_id,
            "query_type": q.query_type,
            "query_text": q.text,
            "gold_para_ids": q.gold_para_ids,
            "para_order": para_order,
            "depth_vector": depth_vec.tolist(),
            "raw_results": [asdict(r) for r in outcome.results],
        })
    return records


def run_all(cfg, queries_path: Path) -> Path:
    with open(queries_path, "rb") as f:
        queries: List[GeneratedQuery] = pickle.load(f)

    pilot = load_pilot_documents(cfg)
    embedder = build_embedder_from_config(cfg)

    all_records = []
    for doc, _qa_items in tqdm(pilot, desc="LADR-v2 실행 (문서별)"):
        all_records += run_ladr_for_document(cfg, doc, queries, embedder)

    out_path = Path(cfg.paths.depth_records_dir) / "ladr_v2_records.pkl"
    with open(out_path, "wb") as f:
        pickle.dump(all_records, f)
    print(f"LADR-v2 depth 레코드 {len(all_records)}개 저장 -> {out_path}")
    return out_path


if __name__ == "__main__":
    cfg = load_config()
    queries_path = Path(cfg.paths.queries_dir) / "all_queries_final.pkl"
    if not queries_path.exists():
        raise FileNotFoundError(
            f"{queries_path} 가 없습니다. 먼저 data_prep/review_queries.py 로 "
            f"query 생성(generate_and_export) -> 사람 검수 -> import 단계를 완료하세요."
        )
    run_all(cfg, queries_path)
