"""
Sentence-Transformers 래퍼.

역할:
  - 문단 전체 텍스트 -> node text embedding (§2.2 대표벡터 c_I, 1순위 채택안)
  - 문장 개별 텍스트 -> x_i (children 임베딩)
  - 모든 임베딩은 L2-normalize 강제 (§2.2의 정규화 가정을 코드로 보장)
  - 문서 단위로 결과를 캐싱해 재실행 시 재계산 방지 (임베딩 계산이 pilot 규모에서도
    가장 비용이 큰 단계이므로)
"""
from __future__ import annotations
import hashlib
import pickle
from pathlib import Path
from typing import Dict, List

import numpy as np
from sentence_transformers import SentenceTransformer

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from common.schema import Document


class Embedder:
    def __init__(self, model_name: str, device: str = "cuda", batch_size: int = 32,
                 normalize: bool = True, cache_dir: str = "./cache/embeddings"):
        self.model = SentenceTransformer(model_name, device=device)
        self.batch_size = batch_size
        self.normalize = normalize
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.model_name = model_name

    def _encode(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.model.get_sentence_embedding_dimension()), dtype=np.float32)
        emb = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return emb.astype(np.float32)

    def _cache_path(self, doc_id: str) -> Path:
        key = hashlib.md5(f"{self.model_name}::{doc_id}".encode()).hexdigest()
        return self.cache_dir / f"{key}.pkl"

    def embed_document(self, doc: Document) -> Dict[str, object]:
        """문서 하나에 대해 문단(c_I) 임베딩과 문장(x_i) 임베딩을 모두 계산/캐싱한다.

        반환값 구조:
          {
            "para_ids": [...],
            "para_emb": np.ndarray [n_para, d],              # c_I (node text embedding)
            "sent_ids_by_para": {para_id: [sent_id, ...]},
            "sent_emb_by_para": {para_id: np.ndarray [m_i, d]},  # x_i
          }
        """
        cache_path = self._cache_path(doc.doc_id)
        if cache_path.exists():
            with open(cache_path, "rb") as f:
                return pickle.load(f)

        para_ids = [p.para_id for p in doc.paragraphs]
        para_texts = [p.text for p in doc.paragraphs]
        para_emb = self._encode(para_texts)   # c_I, §2.2 (0) node text embedding

        sent_ids_by_para = {}
        sent_emb_by_para = {}
        for p in doc.paragraphs:
            sent_texts = [s.text for s in p.sentences]
            sent_ids_by_para[p.para_id] = [s.sent_id for s in p.sentences]
            sent_emb_by_para[p.para_id] = self._encode(sent_texts)

        result = {
            "para_ids": para_ids,
            "para_emb": para_emb,
            "sent_ids_by_para": sent_ids_by_para,
            "sent_emb_by_para": sent_emb_by_para,
        }
        with open(cache_path, "wb") as f:
            pickle.dump(result, f)
        return result

    def embed_queries(self, queries: List[str]) -> np.ndarray:
        """query는 문서 캐시와 별개로 그때그때 계산 (query 수가 적어 캐싱 불필요)."""
        return self._encode(queries)


def build_embedder_from_config(cfg) -> Embedder:
    return Embedder(
        model_name=cfg.embedding.model_name,
        device=cfg.embedding.device,
        batch_size=cfg.embedding.batch_size,
        normalize=cfg.embedding.normalize,
        cache_dir=cfg.embedding.cache_dir,
    )


if __name__ == "__main__":
    from common.config_loader import load_config
    from data_prep.load_qasper import load_pilot_documents

    cfg = load_config()
    pilot = load_pilot_documents(cfg)
    doc0, _ = pilot[0]
    embedder = build_embedder_from_config(cfg)
    out = embedder.embed_document(doc0)
    print(f"문단 수: {len(out['para_ids'])}, c_I shape: {out['para_emb'].shape}")
