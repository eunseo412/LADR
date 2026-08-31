"""
§5.0-B Bound Tightness 실험 — Parent embedding vs child maximum similarity.

기존 core/ladr_search.py는 실제 검색 목적상 upper_bound < T 인 문단은 "안전하게 버리고"
child 유사도를 아예 계산하지 않는다 (그게 이 알고리즘의 존재 이유이므로).

하지만 이 실험은 정반대로, **pruning 여부와 무관하게 모든 문단에 대해 child를 전부 계산**해서
  M_I = max_j q·c_j   (실제 최댓값)
  U_I = q·c_I + eps_I (예측 상한)
  slack_I = U_I - M_I
를 구하는 것이 목적이다 (§5.0-B, md 원문 그대로). 즉 이 모듈은 core/ladr_search.py를
호출하지 않고, core/embed.py + core/epsilon.py 로 이미 계산해둔 c_I, eps_I, 문장 임베딩을
그대로 재사용하되 pruning 로직 없이 전수 비교만 수행한다 — "지금 코드와 연동"이라는 요구를
이 재사용 관계로 충족한다.

출력 레코드 스키마 (문단 x query 단위):
  {doc_id, query_id, query_type, para_id, level(=0, 문단->문장 비교이므로 고정),
   s_I, epsilon_I, U_I, M_I, slack, soundness_ok, unnecessary_drilldown(T 기준)}
"""
from __future__ import annotations
import pickle
from pathlib import Path
from typing import Dict, List

import numpy as np
from tqdm import tqdm

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from common.config_loader import load_config
from common.schema import Document, GeneratedQuery
from data_prep.load_qasper import load_pilot_documents
from core.embed import build_embedder_from_config
from core.epsilon import compute_epsilon_for_document


def compute_bound_tightness_for_document(
    doc: Document,
    queries: List[GeneratedQuery],
    embedder,
    threshold_value: float,
) -> List[dict]:
    """문서 하나 x 그 문서에 속한 query 전체에 대해 모든 문단의 U_I, M_I, slack을 계산한다.
    representative는 core/embed.py가 산출하는 node text embedding(§2.2 1순위 채택안)을 그대로 쓴다."""
    doc_emb = embedder.embed_document(doc)
    epsilon_by_para = compute_epsilon_for_document(doc_emb)

    para_ids = doc_emb["para_ids"]
    para_emb = doc_emb["para_emb"]                    # c_I, [n_para, d]
    sent_emb_by_para = doc_emb["sent_emb_by_para"]     # x_i, {para_id: [m_i, d]}

    doc_queries = [q for q in queries if q.doc_id == doc.doc_id]
    if not doc_queries:
        return []
    query_texts = [q.text for q in doc_queries]
    query_embs = embedder.embed_queries(query_texts)   # [n_query, d]

    s_matrix = para_emb @ query_embs.T   # [n_para, n_query] -- s_I = q·c_I, 문단 x query 한 번에 계산

    records = []
    for qi, (q, q_emb) in enumerate(zip(doc_queries, query_embs)):
        for pi, para_id in enumerate(para_ids):
            eps_I = epsilon_by_para[para_id]
            s_I = float(s_matrix[pi, qi])
            U_I = s_I + eps_I

            children = sent_emb_by_para[para_id]
            if children.shape[0] == 0:
                # 문장이 없는 예외적 문단은 비교 대상에서 제외 (soundness/slack 정의 불가)
                continue
            child_scores = children @ q_emb
            M_I = float(child_scores.max())
            slack = U_I - M_I

            records.append({
                "doc_id": doc.doc_id,
                "query_id": q.query_id,
                "query_type": q.query_type,
                "para_id": para_id,
                "s_I": s_I,
                "epsilon_I": eps_I,
                "U_I": U_I,
                "M_I": M_I,
                "slack": slack,
                "soundness_ok": bool(M_I <= U_I + 1e-6),
                # §5.0-B md 예시: "M_I < T <= U_I"이면 수학적으로는 안전하지만 사실 내려갈 필요가 없었던 경우
                "unnecessary_drilldown": bool(M_I < threshold_value <= U_I),
            })
    return records


def run_all(cfg, queries_path: Path) -> Path:
    with open(queries_path, "rb") as f:
        queries: List[GeneratedQuery] = pickle.load(f)

    pilot = load_pilot_documents(cfg)
    embedder = build_embedder_from_config(cfg)   # 기존 임베딩 캐시(core/embed.py)를 그대로 재사용
    threshold_value = cfg.ladr.threshold_fixed_value

    all_records = []
    for doc, _qa_items in tqdm(pilot, desc="Bound tightness 계산 (문서별)"):
        all_records += compute_bound_tightness_for_document(doc, queries, embedder, threshold_value)

    out_dir = Path(cfg.paths.output_dir) / "bound_tightness"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "bound_tightness_records.pkl"
    with open(out_path, "wb") as f:
        pickle.dump(all_records, f)
    print(f"bound tightness 레코드 {len(all_records)}개 저장 -> {out_path}")
    return out_path


if __name__ == "__main__":
    cfg = load_config()
    queries_path = Path(cfg.paths.queries_dir) / "all_queries_final.pkl"
    if not queries_path.exists():
        raise FileNotFoundError(f"{queries_path} 가 없습니다. review_queries.py 단계를 먼저 완료하세요.")
    run_all(cfg, queries_path)
