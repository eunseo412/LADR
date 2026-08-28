"""
§5.0 Layer Selection Divergence 실험 전체 파이프라인 드라이버.

순서:
  1. data_prep: query 생성 + (수동) 사람 검수 + import       <- 이 단계는 사람 개입이 필요해 별도 실행 권장
  2. run_experiment: LADR-v2 실행, baseline 실행, sanity check
  3. metrics/stats: LSD, sigma_d, wilcoxon test
  4. viz: 히트맵, aggregate 분포
  5. report: 성공기준 자동 판정

주의: query 생성-검수 단계(1)는 LLM 호출과 사람 승인이 필요하므로 이 스크립트에서
자동 실행하지 않는다. 아래 두 명령을 먼저 수동으로 실행한 뒤 main.py를 돌려야 한다.

    python -m data_prep.review_queries --stage generate_and_export
    # (사람이 outputs/exp0/review/review_b_c.csv 의 approve 열을 채움)
    python -m data_prep.review_queries --stage import

그 이후 이 스크립트(2~5단계)를 실행한다.
"""
from __future__ import annotations
from pathlib import Path

import sys
sys.path.append(str(Path(__file__).resolve().parent))
from common.config_loader import load_config

from run_experiment.run_ladr_on_corpus import run_all as run_ladr_all
from run_experiment.run_baseline_on_corpus import run_all as run_baseline_all
from run_experiment.sanity_check_factual import main as run_sanity_check

from stats.run_wilcoxon_test import run_tests as run_wilcoxon
from report.success_criteria_report import build_report

from viz.heatmap_single_doc import plot_single_doc_heatmap
from viz.aggregate_depth_distribution import plot_aggregate_depth_distribution

import pickle
import json
from collections import Counter


def main():
    cfg = load_config()
    queries_path = Path(cfg.paths.queries_dir) / "all_queries_final.pkl"
    if not queries_path.exists():
        raise FileNotFoundError(
            "all_queries_final.pkl 이 없습니다. 먼저 data_prep.review_queries 의 "
            "generate_and_export -> (사람 검수) -> import 단계를 완료하세요."
        )

    print("=== [2/5] run_experiment: LADR-v2 ===")
    run_ladr_all(cfg, queries_path)

    print("=== [2/5] run_experiment: baseline(global-level) ===")
    run_baseline_all(cfg, queries_path)

    print("=== [2/5] run_experiment: sanity check ===")
    run_sanity_check(cfg)

    print("=== [3/5] stats: wilcoxon test ===")
    ladr_records_path = Path(cfg.paths.depth_records_dir) / "ladr_v2_records.pkl"
    with open(ladr_records_path, "rb") as f:
        ladr_records = pickle.load(f)
    wilcoxon_report = run_wilcoxon(ladr_records)
    wilcoxon_out = Path(cfg.paths.report_dir) / "wilcoxon_test_report.json"
    with open(wilcoxon_out, "w", encoding="utf-8") as f:
        json.dump(wilcoxon_report, f, ensure_ascii=False, indent=2)

    print("=== [4/5] viz ===")
    doc_counter = Counter(r["doc_id"] for r in ladr_records)
    target_doc_id = doc_counter.most_common(1)[0][0]
    heatmap_path = Path(cfg.paths.viz_dir) / f"heatmap_{target_doc_id.replace('/', '_')}.png"
    plot_single_doc_heatmap(ladr_records, target_doc_id, heatmap_path)

    agg_path = Path(cfg.paths.viz_dir) / "aggregate_depth_distribution.png"
    plot_aggregate_depth_distribution(ladr_records, agg_path)

    print("=== [5/5] report: 성공기준 판정 ===")
    final_report = build_report(cfg)
    print(f"\n최종 판정: {'PASS' if final_report['overall_pass'] else 'FAIL'}")
    print(f"모든 산출물은 {cfg.paths.output_dir} 아래에 저장되었습니다.")


if __name__ == "__main__":
    main()
