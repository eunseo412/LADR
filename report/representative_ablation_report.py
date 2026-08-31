"""
§3.3-b 대표벡터 ablation 리포트.

4가지 방식(node_text_embedding, mean_centroid, medoid, meb)에 대해:
  - soundness (M_I <= U_I 위반 여부, 방식이 바뀌어도 항상 성립해야 함 -- §2.3은 c_I와 무관하게 성립)
  - slack 분포 (평균/중앙값/분위수)
  - 불필요한 drill-down 비율
  - epsilon_I 분포 (slack이 s_I-M_I 격차 때문인지 epsilon_I 자체 때문인지 분해해서 보기 위함)
  - "단일 문장 문단"(n_sentences==1, epsilon_I가 정의상 0이 되는 퇴화 케이스) 비율과, 이를 제외한
    "정직한" slack 통계를 별도로 함께 제공 (지난 bound_tightness_report.py 분석에서 지적된
    p10/p25 왜곡 문제를 이번 ablation 리포트에서는 처음부터 분리해서 보고한다)
  - 4방식 간 순위 비교 (평균 slack이 작을수록 tight -> 순위가 낮을수록 좋음)
"""
from __future__ import annotations
import json
import pickle
from pathlib import Path
from typing import List

import numpy as np

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from common.config_loader import load_config


def _stats_block(records: List[dict], threshold_value: float) -> dict:
    if not records:
        return {"n": 0}

    slacks = np.array([r["slack"] for r in records])
    epsilons = np.array([r["epsilon_I"] for r in records])
    soundness = np.array([r["soundness_ok"] for r in records])
    unnecessary = np.array([r["unnecessary_drilldown"] for r in records])
    n_sentences = np.array([r["n_sentences"] for r in records])

    multi_sentence_mask = n_sentences >= 2
    multi_slacks = slacks[multi_sentence_mask]

    return {
        "n_observations": len(records),
        "single_sentence_ratio": float((~multi_sentence_mask).mean()),
        "soundness": {
            "all_sound": bool(soundness.all()),
            "n_violations": int((~soundness).sum()),
        },
        "epsilon_I_distribution": {
            "mean": float(epsilons.mean()),
            "median": float(np.median(epsilons)),
            "p90": float(np.percentile(epsilons, 90)),
        },
        "slack_distribution_all": {
            "mean": float(slacks.mean()),
            "median": float(np.median(slacks)),
            "p10": float(np.percentile(slacks, 10)),
            "p25": float(np.percentile(slacks, 25)),
            "p75": float(np.percentile(slacks, 75)),
            "p90": float(np.percentile(slacks, 90)),
        },
        "slack_distribution_multi_sentence_only": {
            "description": "n_sentences>=2 인 문단만 (단일 문장 문단의 epsilon_I=0 퇴화 케이스 제외)",
            "n": int(multi_sentence_mask.sum()),
            "mean": float(multi_slacks.mean()) if multi_slacks.size else None,
            "median": float(np.median(multi_slacks)) if multi_slacks.size else None,
        },
        "unnecessary_drilldown_ratio": float(unnecessary.mean()),
    }


def build_comparison_report(all_records: List[dict], threshold_value: float) -> dict:
    methods = sorted(set(r["method"] for r in all_records))
    per_method = {}
    for method in methods:
        method_records = [r for r in all_records if r["method"] == method]
        per_method[method] = _stats_block(method_records, threshold_value)

    # 평균 slack(전체) 기준 순위 -- 작을수록(tight할수록) 좋은 방식
    ranking = sorted(
        methods,
        key=lambda m: per_method[m]["slack_distribution_all"]["mean"] if per_method[m]["n_observations"] else float("inf"),
    )

    return {
        "threshold_used": threshold_value,
        "methods_compared": methods,
        "per_method": per_method,
        "ranking_by_mean_slack_ascending": ranking,
        "interpretation_note": (
            "순위가 앞쪽(리스트 앞)일수록 평균 slack이 작아 bound가 더 tight함 -- "
            "efficiency(불필요한 drill-down 감소) 관점에서 더 유리한 대표벡터 산출 방식."
        ),
    }


if __name__ == "__main__":
    cfg = load_config()
    records_path = Path(cfg.paths.output_dir) / "bound_tightness" / "ablation" / "all_methods_records.pkl"
    with open(records_path, "rb") as f:
        all_records = pickle.load(f)

    report = build_comparison_report(all_records, threshold_value=cfg.ladr.threshold_fixed_value)

    out_path = Path(cfg.paths.report_dir) / "representative_ablation_report.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\n리포트 저장 -> {out_path}")
