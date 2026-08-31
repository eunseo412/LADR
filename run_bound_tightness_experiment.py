"""
§5.0-B Bound Tightness 실험 드라이버.

사전조건: outputs/exp0/queries/all_queries_final.pkl 이 이미 존재해야 한다
(즉 data_prep.review_queries 의 generate_and_export -> 사람 검수 -> import 단계가
§5.0 실험을 위해 이미 완료되어 있어야 함 -- 이 실험은 그 query 세트를 그대로 재사용한다).

실행:
    python run_bound_tightness_experiment.py

산출물:
    outputs/exp0/bound_tightness/bound_tightness_records.pkl   (분석용 원본 레코드)
    outputs/exp0/report/bound_tightness_report.json            (soundness/slack/불필요 drill-down 집계)
    outputs/exp0/viz/bound_tightness/*.png                     (히스토그램/박스플롯/산점도)
"""
from __future__ import annotations
from pathlib import Path
import pickle
import json

from common.config_loader import load_config
from analysis.bound_tightness import run_all as run_bound_tightness_all
from report.bound_tightness_report import build_report
from viz.slack_histogram import plot_slack_histogram


def main():
    cfg = load_config()
    queries_path = Path(cfg.paths.queries_dir) / "all_queries_final.pkl"
    if not queries_path.exists():
        raise FileNotFoundError(
            f"{queries_path} 가 없습니다. §5.0 실험의 data_prep.review_queries 단계를 먼저 완료하세요."
        )

    print("=== [1/3] bound tightness 계산 (모든 문단 x query, pruning 없이 전수 계산) ===")
    records_path = run_bound_tightness_all(cfg, queries_path)

    print("=== [2/3] 리포트 생성 (soundness / slack 분포 / 불필요 drill-down 비율) ===")
    with open(records_path, "rb") as f:
        records = pickle.load(f)
    report = build_report(records, threshold_value=cfg.ladr.threshold_fixed_value)
    report_path = Path(cfg.paths.report_dir) / "bound_tightness_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"리포트 저장 -> {report_path}")

    print("=== [3/3] 시각화 ===")
    out_dir = Path(cfg.paths.viz_dir) / "bound_tightness"
    plot_slack_histogram(records, threshold_value=cfg.ladr.threshold_fixed_value, out_dir=out_dir)

    print("\n--- 요약 ---")
    print(f"관측 수: {report['n_observations']}")
    print(f"Soundness 위반: {report['soundness']['n_violations']}건 "
          f"({'PASS' if report['soundness']['all_sound'] else 'FAIL - 구현 재검토 필요'})")
    print(f"slack 평균: {report['slack_distribution']['mean']:.4f} / 중앙값: {report['slack_distribution']['median']:.4f}")
    print(f"불필요한 drill-down 비율: {report['unnecessary_drilldown']['ratio']:.2%}")


if __name__ == "__main__":
    main()
