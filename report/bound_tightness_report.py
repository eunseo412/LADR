"""
§5.0-B 성공 기준 자동 집계.

  - Soundness: 모든 관측에서 M_I <= U_I (위반 시 구현 재검토 필요 -> 위반 사례를 별도로 뽑아 보고)
  - Tightness: slack 분포의 평균/중앙값/분위수, 그리고 "불필요한 drill-down 비율"
    (M_I < T <= U_I 인 문단 x query 조합의 비율) -- 이 비율이 높을수록 bound가 loose해서
    efficiency가 훼손되고 있다는 뜻 (md 원문 취지 그대로)
  - level(트리 레벨)별 slack 추이 -- 현재 §5.0은 문단->문장 2-level만 다루므로 level은 항상 0으로
    고정되어 있음을 명시 (§5.1 이후 다단계 확장 시 이 축이 의미를 가짐)
"""
from __future__ import annotations
import json
import pickle
from pathlib import Path

import numpy as np

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from common.config_loader import load_config


def build_report(records: list, threshold_value: float) -> dict:
    if not records:
        return {"error": "records가 비어 있습니다. analysis/bound_tightness.py를 먼저 실행하세요."}

    slacks = np.array([r["slack"] for r in records], dtype=np.float64)
    soundness_flags = np.array([r["soundness_ok"] for r in records], dtype=bool)
    unnecessary_flags = np.array([r["unnecessary_drilldown"] for r in records], dtype=bool)

    violations = [r for r in records if not r["soundness_ok"]]

    report = {
        "n_observations": len(records),
        "threshold_used": threshold_value,

        "soundness": {
            "all_sound": bool(soundness_flags.all()),
            "n_violations": len(violations),
            "violation_examples": violations[:10],   # 있다면 최대 10건만 미리보기
        },

        "slack_distribution": {
            "mean": float(slacks.mean()),
            "median": float(np.median(slacks)),
            "std": float(slacks.std()),
            "p10": float(np.percentile(slacks, 10)),
            "p25": float(np.percentile(slacks, 25)),
            "p75": float(np.percentile(slacks, 75)),
            "p90": float(np.percentile(slacks, 90)),
            "max": float(slacks.max()),
            "min": float(slacks.min()),
        },

        "unnecessary_drilldown": {
            "description": "M_I < T <= U_I 인 관측 비율 -- 수학적으로 안전하지만 "
                            "실제로는 threshold를 넘는 child가 없어 불필요하게 drill-down 대상이 된 경우",
            "count": int(unnecessary_flags.sum()),
            "ratio": float(unnecessary_flags.mean()),
        },

        "note_on_level_axis": (
            "현재 §5.0 pilot은 문단->문장 2-level만 다루므로 모든 관측의 level이 0으로 고정되어 있어 "
            "레벨별 slack 추이 비교는 §5.1 이후 다단계 트리로 확장한 뒤 의미를 갖는다."
        ),
        "note_on_representative": (
            "현재 c_I는 §2.2의 1순위 채택안인 node text embedding으로만 계산되어 있다. "
            "mean-centroid/medoid/minimum-enclosing-ball과의 slack 비교(§3.3-b ablation)는 "
            "core/epsilon.py의 compute_epsilon()이 c_I를 인자로 받는 구조이므로, "
            "대표벡터 산출 방식만 바꿔 이 스크립트를 재실행하면 별도 구현 없이 비교 가능하다."
        ),
    }

    # query_type별 slack 평균도 참고용으로 함께 제공 (a/b/c 유형별로 bound가 다르게 tight한지)
    by_type = {}
    for qtype in sorted(set(r["query_type"] for r in records)):
        type_slacks = np.array([r["slack"] for r in records if r["query_type"] == qtype])
        by_type[qtype] = {
            "n": len(type_slacks),
            "mean_slack": float(type_slacks.mean()),
            "unnecessary_drilldown_ratio": float(
                np.mean([r["unnecessary_drilldown"] for r in records if r["query_type"] == qtype])
            ),
        }
    report["slack_by_query_type"] = by_type

    return report


if __name__ == "__main__":
    cfg = load_config()
    records_path = Path(cfg.paths.output_dir) / "bound_tightness" / "bound_tightness_records.pkl"
    with open(records_path, "rb") as f:
        records = pickle.load(f)

    report = build_report(records, threshold_value=cfg.ladr.threshold_fixed_value)

    out_path = Path(cfg.paths.report_dir) / "bound_tightness_report.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(json.dumps({k: v for k, v in report.items() if k != "soundness"}, ensure_ascii=False, indent=2))
    print(f"\nSoundness 위반 건수: {report['soundness']['n_violations']}")
    print(f"리포트 저장 -> {out_path}")
