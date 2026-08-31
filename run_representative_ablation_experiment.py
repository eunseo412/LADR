"""
§3.3-b 대표벡터 c_I 산출 방식 ablation 실험 드라이버.

사전조건: outputs/exp0/queries/all_queries_final.pkl 이 이미 존재 (§5.0 query 세트를 그대로 재사용)
         outputs/exp0/queries 에 대한 문서 임베딩 캐시(core/embed.py)가 있으면 재계산 없이 빠르게 진행됨.

실행:
    python run_representative_ablation_experiment.py

비교 대상 4방식 (core/representative.py):
    0. node_text_embedding : 문단 전체 텍스트를 encoder에 직접 입력 (§2.2 1순위 채택안, 기존 실행값)
    1. mean_centroid       : children 평균 후 재정규화
    2. medoid               : children 중 max-distance가 최소인 점
    3. meb                  : Badoiu-Clarkson 근사 minimum enclosing ball 중심

산출물:
    outputs/exp0/bound_tightness/ablation/{method}_records.pkl / all_methods_records.pkl
    outputs/exp0/report/representative_ablation_report.json
    outputs/exp0/viz/representative_ablation/*.png (4장)
"""
from __future__ import annotations
from pathlib import Path
import pickle

from common.config_loader import load_config
from analysis.bound_tightness_ablation import run_all as run_ablation_all, METHODS
from report.representative_ablation_report import build_comparison_report
from viz.representative_ablation_viz import plot_all
import json


def main():
    cfg = load_config()
    queries_path = Path(cfg.paths.queries_dir) / "all_queries_final.pkl"
    if not queries_path.exists():
        raise FileNotFoundError(
            f"{queries_path} 가 없습니다. §5.0 실험의 data_prep.review_queries 단계를 먼저 완료하세요."
        )

    print(f"=== [1/3] 대표벡터 {len(METHODS)}종 ablation 계산: {METHODS} ===")
    all_records_path = run_ablation_all(cfg, queries_path, methods=METHODS)

    print("=== [2/3] 비교 리포트 생성 ===")
    with open(all_records_path, "rb") as f:
        all_records = pickle.load(f)
    report = build_comparison_report(all_records, threshold_value=cfg.ladr.threshold_fixed_value)
    report_path = Path(cfg.paths.report_dir) / "representative_ablation_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"리포트 저장 -> {report_path}")

    print("=== [3/3] 시각화 ===")
    out_dir = Path(cfg.paths.viz_dir) / "representative_ablation"
    plot_all(all_records, out_dir)

    print("\n--- 요약 (평균 slack, 작을수록 tight) ---")
    for method in report["ranking_by_mean_slack_ascending"]:
        m = report["per_method"][method]["slack_distribution_all"]["mean"]
        u = report["per_method"][method]["unnecessary_drilldown_ratio"]
        print(f"  {method:22s} mean_slack={m:.4f}  unnecessary_drilldown={u:.2%}")


if __name__ == "__main__":
    main()
