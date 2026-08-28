"""
§5.0.4 정성적 sanity check.

(a) fine-grained factual query에 한해, QASPER evidence_para_ids(=gold_para_ids)와
실제로 depth>0(drill-down)로 나온 문단 id 집합을 대조한다.

이 체크는 두 가지 역할을 겸한다:
  1. LADR-v2 구현이 실제로 "정답이 있는 곳을 더 깊이 본다"는 상식적 방향으로 동작하는지 확인
  2. §5.0.8 성공기준 4번째 항목("fine-grained query에서 drill-down된 문단이 실제 정답 위치와 일치")의
     자동화된 근거 생성

출력: 문서별/쿼리별 hit(정답 문단이 drill-down 됨) 여부와, corpus 전체 hit-rate를 리포트.
불일치 사례(정답 문단인데 pruning된 경우)는 별도로 뽑아 진단용으로 저장한다
(§3.4 실패 모드 표 - "대표 임베딩 c_I 품질 저하" 항목과 직결).
"""
from __future__ import annotations
import json
import pickle
from pathlib import Path
from typing import List

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from common.config_loader import load_config


def check_factual_hits(records: List[dict]) -> dict:
    factual_records = [r for r in records if r["query_type"] == "a_factual" and r["gold_para_ids"]]

    hits, misses = [], []
    for r in factual_records:
        para_order = r["para_order"]
        depth_vec = r["depth_vector"]
        depth_by_para = dict(zip(para_order, depth_vec))

        gold_hit = any(depth_by_para.get(pid, 0) > 0 for pid in r["gold_para_ids"])
        entry = {
            "query_id": r["query_id"],
            "doc_id": r["doc_id"],
            "gold_para_ids": r["gold_para_ids"],
            "gold_hit": gold_hit,
        }
        (hits if gold_hit else misses).append(entry)

    total = len(factual_records)
    hit_rate = len(hits) / total if total else float("nan")

    return {
        "total_factual_queries": total,
        "hit_count": len(hits),
        "miss_count": len(misses),
        "hit_rate": hit_rate,
        "misses": misses,   # 진단용 — 실패 모드 분석에 사용
    }


def main(cfg):
    records_path = Path(cfg.paths.depth_records_dir) / "ladr_v2_records.pkl"
    with open(records_path, "rb") as f:
        records = pickle.load(f)

    report = check_factual_hits(records)
    out_path = Path(cfg.paths.report_dir) / "sanity_check_factual.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"factual query {report['total_factual_queries']}개 중 "
          f"{report['hit_count']}개 정답 문단이 drill-down됨 (hit rate={report['hit_rate']:.2%})")
    print(f"상세 리포트 -> {out_path}")


if __name__ == "__main__":
    cfg = load_config()
    main(cfg)
