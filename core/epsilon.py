"""
§2.2 quantization radius epsilon_I 계산.

  epsilon_I = max_i || x_i - c_I ||_2

L2-normalize된 임베딩에서는
  ||x_i - c_I||_2 = sqrt(2 - 2 x_i^T c_I)
이므로 코사인 유사도만으로 동일하게 계산 가능 (제곱근 안이 음수가 되지 않도록 clip).

이 모듈은 representative 산출 방식이 무엇이든(§3.3-b) 동일한 공식을 적용할 수 있도록
c_I를 파라미터로 받는 형태로 작성한다 — node_text_embedding 뿐 아니라 이후 ablation에서
mean_centroid/medoid/meb로 교체 실험할 때도 이 함수를 그대로 재사용한다.
"""
from __future__ import annotations
from pathlib import Path
from typing import Dict

import numpy as np


def compute_epsilon(c_I: np.ndarray, children_emb: np.ndarray) -> float:
    """c_I: [d], children_emb: [m, d] (모두 L2-normalized 가정). m=0이면 0.0 반환."""
    if children_emb.shape[0] == 0:
        return 0.0
    cos_sim = children_emb @ c_I                      # [m]
    cos_sim = np.clip(cos_sim, -1.0, 1.0)
    sq_dist = np.clip(2.0 - 2.0 * cos_sim, 0.0, None)  # 수치오차로 음수 방지
    dist = np.sqrt(sq_dist)
    return float(dist.max())


def compute_epsilon_for_document(doc_emb: Dict[str, object]) -> Dict[str, float]:
    """embed.py의 embed_document() 출력(node text embedding 기반)에 대해
    문단별 epsilon_I를 일괄 계산한다."""
    para_ids = doc_emb["para_ids"]
    para_emb = doc_emb["para_emb"]
    sent_emb_by_para = doc_emb["sent_emb_by_para"]

    epsilons = {}
    for idx, para_id in enumerate(para_ids):
        c_I = para_emb[idx]
        children = sent_emb_by_para[para_id]
        epsilons[para_id] = compute_epsilon(c_I, children)
    return epsilons


if __name__ == "__main__":
    import sys
    sys.path.append(str(Path(__file__).resolve().parent.parent))
    from common.config_loader import load_config
    from data_prep.load_qasper import load_pilot_documents
    from core.embed import build_embedder_from_config

    cfg = load_config()
    pilot = load_pilot_documents(cfg)
    doc0, _ = pilot[0]
    embedder = build_embedder_from_config(cfg)
    doc_emb = embedder.embed_document(doc0)
    eps = compute_epsilon_for_document(doc_emb)
    vals = list(eps.values())
    print(f"epsilon_I 평균: {np.mean(vals):.4f}, 최대: {np.max(vals):.4f}, 최소: {np.min(vals):.4f}")
