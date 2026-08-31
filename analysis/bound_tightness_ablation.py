"""
§3.3-b 대표벡터 c_I 산출 방식 ablation.

analysis/bound_tightness.py의 로직을 그대로 따르되, c_I를 core/representative.py의
4가지 방식(node_text_embedding, mean_centroid, medoid, meb)으로 각각 다시 계산해
동일한 문서/query 세트에 대해 slack_I = U_I - M_I 를 재산출한다.

- 문장 임베딩(x_i)과 query 임베딩은 core/embed.py 캐시를 그대로 재사용 (encoder 재호출 없음).
- node_text_embedding 방식만 기존 캐시된 para_emb를 그대로 쓰고, 나머지 3방식은
  sent_emb_by_para로부터 core/representative.py를 호출해 c_I를 새로 계산한다.
- 방식별로 epsilon_I도 당연히 달라지므로 core/epsilon.compute_epsilon()을 방식마다 재계산한다.

출력: outputs/exp0/bound_tightness/ablation/{method}_records.pkl (방식별로 분리 저장)
      + 4방식을 합친 outputs/exp0/bound_tightness/ablation/all_methods_records.pkl (비교용, method 컬럼 포함)
"""
from __future__ import annotations
import pickle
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
from core.epsilon import compute_epsilon
from core.representative import compute_representative

METHODS = ["node_text_embedding", "mean_centroid", "medoid", "meb"]


def compute_ablation_for_document(
    doc: Document,
    queries: List[GeneratedQuery],
    embedder,
    threshold_value: float,
    methods: List[str],
) -> List[dict]:
    doc_emb = embedder.embed_document(doc)   # 캐시 재사용 -- encoder 재호출 없음
    para_ids = doc_emb["para_ids"]
    para_emb = doc_emb["para_emb"]                    # node_text_embedding 용 c_I
    sent_emb_by_para = doc_emb["sent_emb_by_para"]     # x_i, 4방식 공통으로 재사용

    doc_queries = [q for q in queries if q.doc_id == doc.doc_id]
    if not doc_queries:
        return []
    query_texts = [q.text for q in doc_queries]
    query_embs = embedder.embed_queries(query_texts)   # [n_query, d]

    # 방식별 c_I, epsilon_I를 문단마다 한 번씩만 계산해두고 query loop에서 재사용 (query 수만큼 중복 계산 방지)
    c_I_by_method_para: dict = {m: {} for m in methods}
    eps_by_method_para: dict = {m: {} for m in methods}
    for pi, para_id in enumerate(para_ids):
        children = sent_emb_by_para[para_id]
        if children.shape[0] == 0:
            continue
        for method in methods:
            node_text_emb = para_emb[pi] if method == "node_text_embedding" else None
            c_I = compute_representative(method, children, node_text_emb=node_text_emb)
            c_I_by_method_para[method][para_id] = c_I
            eps_by_method_para[method][para_id] = compute_epsilon(c_I, children)

    records = []
    for q, q_emb in zip(doc_queries, query_embs):
        for para_id in para_ids:
            children = sent_emb_by_para[para_id]
            if children.shape[0] == 0:
                continue
            child_scores = children @ q_emb
            M_I = float(child_scores.max())

            for method in methods:
                c_I = c_I_by_method_para[method][para_id]
                eps_I = eps_by_method_para[method][para_id]
                s_I = float(c_I @ q_emb)
                U_I = s_I + eps_I
                slack = U_I - M_I

                records.append({
                    "method": method,
                    "doc_id": doc.doc_id,
                    "query_id": q.query_id,
                    "query_type": q.query_type,
                    "para_id": para_id,
                    "n_sentences": int(children.shape[0]),
                    "s_I": s_I,
                    "epsilon_I": eps_I,
                    "U_I": U_I,
                    "M_I": M_I,
                    "slack": slack,
                    "soundness_ok": bool(M_I <= U_I + 1e-6),
                    "unnecessary_drilldown": bool(M_I < threshold_value <= U_I),
                })
    return records


def run_all(cfg, queries_path: Path, methods: List[str] = None) -> Path:
    methods = methods or METHODS
    with open(queries_path, "rb") as f:
        queries: List[GeneratedQuery] = pickle.load(f)

    pilot = load_pilot_documents(cfg)
    embedder = build_embedder_from_config(cfg)
    threshold_value = cfg.ladr.threshold_fixed_value

    all_records = []
    for doc, _qa_items in tqdm(pilot, desc="대표벡터 ablation 계산 (문서별)"):
        all_records += compute_ablation_for_document(doc, queries, embedder, threshold_value, methods)

    out_dir = Path(cfg.paths.output_dir) / "bound_tightness" / "ablation"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 방식별로도 분리 저장 (개별 분석 편의를 위해)
    for method in methods:
        method_records = [r for r in all_records if r["method"] == method]
        with open(out_dir / f"{method}_records.pkl", "wb") as f:
            pickle.dump(method_records, f)

    all_path = out_dir / "all_methods_records.pkl"
    with open(all_path, "wb") as f:
        pickle.dump(all_records, f)

    print(f"대표벡터 ablation 레코드 총 {len(all_records)}개 ({len(methods)}개 방식 x "
          f"{len(all_records)//len(methods)}개 문단-query 쌍) 저장 -> {all_path}")
    return all_path


if __name__ == "__main__":
    cfg = load_config()
    queries_path = Path(cfg.paths.queries_dir) / "all_queries_final.pkl"
    if not queries_path.exists():
        raise FileNotFoundError(f"{queries_path} 가 없습니다. review_queries.py 단계를 먼저 완료하세요.")
    run_all(cfg, queries_path)
