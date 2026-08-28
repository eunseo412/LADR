"""
LLM이 생성한 (b_thematic, c_multihop) query에 대한 사람 검수 워크플로.

두 단계로 구성:
  1. export_for_review(): 전체 pilot 문서에 대해 query 유형 a/b/c를 모두 생성한 뒤,
     b/c 유형만 CSV로 export (검수자가 approve 열에 1/0을 채워 넣도록)
  2. import_reviewed(): 검수자가 채운 CSV를 다시 읽어, approve=1인 항목만 reviewed=True로
     승격시키고 최종 query 세트(all_queries.pkl)를 저장.

a_factual 유형은 원본 QASPER 질문이라 검수 없이 그대로 포함된다.
"""
from __future__ import annotations
import csv
import pickle
from pathlib import Path
from typing import List

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from common.config_loader import load_config
from common.llm_client import build_llm_client_from_config
from common.schema import GeneratedQuery
from data_prep.load_qasper import load_pilot_documents
from data_prep.query_type_a_factual import select_factual_queries
from data_prep.query_type_b_thematic import generate_thematic_queries
from data_prep.query_type_c_multihop import generate_multihop_queries


def generate_all_queries(cfg) -> List[GeneratedQuery]:
    pilot = load_pilot_documents(cfg)
    llm = build_llm_client_from_config(cfg)

    all_queries: List[GeneratedQuery] = []
    for doc, qa_items in pilot:
        all_queries += select_factual_queries(doc, qa_items, cfg.query_types.a_factual.count, cfg.seed)
        all_queries += generate_thematic_queries(doc, cfg.query_types.b_thematic.count, llm)
        all_queries += generate_multihop_queries(doc, cfg.query_types.c_multihop.count, llm)

    raw_path = Path(cfg.paths.queries_dir) / "all_queries_raw.pkl"
    with open(raw_path, "wb") as f:
        pickle.dump(all_queries, f)
    print(f"생성된 query 총 {len(all_queries)}개 -> {raw_path}")
    return all_queries


def export_for_review(cfg, queries: List[GeneratedQuery]) -> Path:
    review_path = Path(cfg.paths.review_dir) / "review_b_c.csv"
    rows = [q for q in queries if q.query_type in ("b_thematic", "c_multihop")]

    with open(review_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["query_id", "doc_id", "query_type", "text", "source_section_ids", "approve(1/0)"])
        for q in rows:
            writer.writerow([
                q.query_id, q.doc_id, q.query_type, q.text,
                ";".join(q.source_section_ids or []), ""
            ])
    print(f"검수용 CSV export 완료: {review_path} ({len(rows)}행) — approve 열을 채운 뒤 import_reviewed()를 실행하세요.")
    return review_path


def import_reviewed(cfg, queries: List[GeneratedQuery], review_csv: Path) -> List[GeneratedQuery]:
    approved_ids = set()
    with open(review_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["approve(1/0)"].strip() == "1":
                approved_ids.add(row["query_id"])

    final_queries = []
    for q in queries:
        if q.query_type == "a_factual":
            final_queries.append(q)   # 검수 불필요, 그대로 포함
        elif q.query_id in approved_ids:
            q.reviewed = True
            final_queries.append(q)
        # 승인 안 된 b/c는 최종 세트에서 제외

    final_path = Path(cfg.paths.queries_dir) / "all_queries_final.pkl"
    with open(final_path, "wb") as f:
        pickle.dump(final_queries, f)
    print(f"최종 채택 query {len(final_queries)}개 -> {final_path}")
    return final_queries


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["generate_and_export", "import"], required=True)
    args = parser.parse_args()

    cfg = load_config()

    if args.stage == "generate_and_export":
        queries = generate_all_queries(cfg)
        export_for_review(cfg, queries)
    else:
        raw_path = Path(cfg.paths.queries_dir) / "all_queries_raw.pkl"
        with open(raw_path, "rb") as f:
            queries = pickle.load(f)
        review_csv = Path(cfg.paths.review_dir) / "review_b_c.csv"
        import_reviewed(cfg, queries, review_csv)
