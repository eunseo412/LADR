"""
§5.0.6 개별 사례 히트맵.
문서 1편을 선택해 x=문단 index, y=query 유형(query_id), color=depth level.
"""
from __future__ import annotations
import pickle
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from common.config_loader import load_config


def plot_single_doc_heatmap(records: list, doc_id: str, out_path: Path):
    doc_records = [r for r in records if r["doc_id"] == doc_id]
    if not doc_records:
        raise ValueError(f"doc_id={doc_id} 에 해당하는 레코드가 없습니다.")

    doc_records = sorted(doc_records, key=lambda r: r["query_type"])
    matrix = np.array([r["depth_vector"] for r in doc_records])   # [n_query, n_para]
    labels = [f"{r['query_type']}::{r['query_id'].split('::')[-1]}" for r in doc_records]

    fig, ax = plt.subplots(figsize=(min(0.25 * matrix.shape[1] + 3, 20), 0.5 * matrix.shape[0] + 2))
    im = ax.imshow(matrix, aspect="auto", cmap="viridis", vmin=0, vmax=matrix.max() if matrix.max() > 0 else 1)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_xlabel("Paragraph index (document order)")
    ax.set_title(f"Layer Selection Divergence — doc_id={doc_id}")
    fig.colorbar(im, ax=ax, label="depth level")
    fig.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"히트맵 저장 -> {out_path}")


if __name__ == "__main__":
    cfg = load_config()
    records_path = Path(cfg.paths.depth_records_dir) / "ladr_v2_records.pkl"
    with open(records_path, "rb") as f:
        records = pickle.load(f)

    # 문단 수가 가장 많아 시각적으로 대비가 잘 드러나는 문서를 자동 선택
    from collections import Counter
    doc_counter = Counter(r["doc_id"] for r in records)
    target_doc_id = doc_counter.most_common(1)[0][0]

    out_path = Path(cfg.paths.viz_dir) / f"heatmap_{target_doc_id.replace('/', '_')}.png"
    plot_single_doc_heatmap(records, target_doc_id, out_path)
