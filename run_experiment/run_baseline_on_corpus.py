"""
동일 query 세트에 대해 SmartChunk류 global single-level baseline을 실행.
run_ladr_on_corpus.py와 완전히 동일한 레코드 스키마로 저장해 metrics 단계에서
LADR과 baseline을 같은 코드 경로로 비교할 수 있게 한다.

baseline은 정의상 raw_results/epsilon 등이 없으므로 해당 필드는 빈 값으로 채운다.
"""
from __future__ import annotations
import pickle
from pathlib import Path
from typing import List

from tqdm import tqdm

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from common.config_loader import load_config
from common.schema import Document, GeneratedQuery
from data_prep.load_qasper import load_pilot_documents
from core.embed import build_embedder_from_config
from core.baseline_global_level import baseline_global_level_depth_vector


def run_baseline_for_document(doc: Document, queries: List[GeneratedQuery], embedder) -> List[dict]:
    doc_emb = embedder.embed_document(doc)
    para_order = doc_emb["para_ids"]

    doc_queries = [q for q in queries if q.doc_id == doc.doc_id]
    query_texts = [q.text for q in doc_queries]
    if not query_texts:
        return []
    query_embs = embedder.embed_queries(query_texts)

    records = []
    for q, q_emb in zip(doc_queries, query_embs):
        depth_vec = baseline_global_level_depth_vector(
            query_emb=q_emb,
            para_ids=para_order,
            para_emb=doc_emb["para_emb"],
        )
        records.append({
            "doc_id": doc.doc_id,
            "query_id": q.query_id,
            "query_type": q.query_type,
            "query_text": q.text,
            "gold_para_ids": q.gold_para_ids,
            "para_order": para_order,
            "depth_vector": depth_vec.tolist(),
            "raw_results": [],   # baseline은 문단별 bound 정보가 없음
        })
    return records


def run_all(cfg, queries_path: Path) -> Path:
    with open(queries_path, "rb") as f:
        queries: List[GeneratedQuery] = pickle.load(f)

    pilot = load_pilot_documents(cfg)
    embedder = build_embedder_from_config(cfg)

    all_records = []
    for doc, _qa_items in tqdm(pilot, desc="Baseline(global-level) 실행 (문서별)"):
        all_records += run_baseline_for_document(doc, queries, embedder)

    out_path = Path(cfg.paths.depth_records_dir) / "baseline_global_level_records.pkl"
    with open(out_path, "wb") as f:
        pickle.dump(all_records, f)
    print(f"Baseline depth 레코드 {len(all_records)}개 저장 -> {out_path}")
    return out_path


if __name__ == "__main__":
    cfg = load_config()
    queries_path = Path(cfg.paths.queries_dir) / "all_queries_final.pkl"
    if not queries_path.exists():
        raise FileNotFoundError(f"{queries_path} 가 없습니다. review_queries.py 단계를 먼저 완료하세요.")
    run_all(cfg, queries_path)
