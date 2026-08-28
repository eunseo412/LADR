"""
§5.0.8 성공 기준 4개 항목을 자동 집계해 pass/fail 리포트를 생성한다.

  1. sigma_d > 0 이 유의함 (LADR-v2, one-sample test: 관측된 sigma_d들이 0보다 유의하게 큰지)
  2. cross-type LSD > within-type LSD 가 통계적으로 유의함 (p<0.05) — stats/run_wilcoxon_test.py 결과 재사용
  3. baseline(global-level)의 sigma_d가 이론상/실측상 LADR보다 훨씬 작음(거의 0)
  4. sanity check: factual query hit-rate가 충분히 높음 (기준값은 config 없이 0.5로 임시 설정,
     실제 임계치는 연구자가 파일럿 결과를 보고 조정)
"""
from __future__ import annotations
import json
import pickle
from pathlib import Path

import numpy as np
from scipy import stats

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from common.config_loader import load_config
from metrics.sigma_d import sigma_d_for_records


HIT_RATE_PASS_THRESHOLD = 0.5   # 임시 기준 — pilot 결과 확인 후 조정 권장


def build_report(cfg) -> dict:
    ladr_path = Path(cfg.paths.depth_records_dir) / "ladr_v2_records.pkl"
    baseline_path = Path(cfg.paths.depth_records_dir) / "baseline_global_level_records.pkl"
    wilcoxon_path = Path(cfg.paths.report_dir) / "wilcoxon_test_report.json"
    sanity_path = Path(cfg.paths.report_dir) / "sanity_check_factual.json"

    with open(ladr_path, "rb") as f:
        ladr_records = pickle.load(f)
    with open(baseline_path, "rb") as f:
        baseline_records = pickle.load(f)
    with open(wilcoxon_path, "r", encoding="utf-8") as f:
        wilcoxon_report = json.load(f)
    with open(sanity_path, "r", encoding="utf-8") as f:
        sanity_report = json.load(f)

    # 1) sigma_d > 0 유의성 (LADR)
    ladr_sigma = np.array(list(sigma_d_for_records(ladr_records).values()))
    ladr_sigma = ladr_sigma[~np.isnan(ladr_sigma)]
    if len(ladr_sigma) >= 5:
        t_stat, t_p_two_sided = stats.ttest_1samp(ladr_sigma, popmean=0.0)
        t_p_one_sided = t_p_two_sided / 2 if t_stat > 0 else 1.0
    else:
        t_stat, t_p_one_sided = float("nan"), float("nan")

    criterion_1 = {
        "description": "LADR-v2의 sigma_d가 0보다 유의하게 큼",
        "ladr_sigma_d_mean": float(np.mean(ladr_sigma)) if len(ladr_sigma) else None,
        "t_statistic": float(t_stat) if not np.isnan(t_stat) else None,
        "p_value_one_sided": float(t_p_one_sided) if not np.isnan(t_p_one_sided) else None,
        "pass": bool(len(ladr_sigma) >= 5 and t_p_one_sided < 0.05 and np.mean(ladr_sigma) > 0),
    }

    # 2) cross-type LSD > within-type LSD (wilcoxon 결과 재사용)
    wilcoxon_doc_level = wilcoxon_report.get("wilcoxon_doc_level")
    criterion_2 = {
        "description": "문서 단위 cross-type LSD가 within-type LSD보다 유의하게 큼 (p<0.05)",
        "wilcoxon_doc_level": wilcoxon_doc_level,
        "pass": bool(wilcoxon_doc_level is not None and wilcoxon_doc_level["p_value"] < 0.05),
    }

    # 3) baseline sigma_d ≈ 0, LADR보다 훨씬 작음
    baseline_sigma = np.array(list(sigma_d_for_records(baseline_records).values()))
    baseline_sigma = baseline_sigma[~np.isnan(baseline_sigma)]
    criterion_3 = {
        "description": "Baseline(global-level)의 sigma_d가 이론상/실측상 0에 가깝고 LADR보다 훨씬 작음",
        "baseline_sigma_d_mean": float(np.mean(baseline_sigma)) if len(baseline_sigma) else None,
        "ladr_sigma_d_mean": criterion_1["ladr_sigma_d_mean"],
        "pass": bool(
            len(baseline_sigma) > 0 and len(ladr_sigma) > 0
            and np.mean(baseline_sigma) < 0.05
            and np.mean(baseline_sigma) < np.mean(ladr_sigma)
        ),
    }

    # 4) sanity check hit-rate
    criterion_4 = {
        "description": f"factual query hit-rate가 {HIT_RATE_PASS_THRESHOLD} 이상",
        "hit_rate": sanity_report["hit_rate"],
        "pass": bool(sanity_report["hit_rate"] is not None and sanity_report["hit_rate"] >= HIT_RATE_PASS_THRESHOLD),
    }

    overall_pass = all([criterion_1["pass"], criterion_2["pass"], criterion_3["pass"], criterion_4["pass"]])

    return {
        "criterion_1_sigma_d_significant": criterion_1,
        "criterion_2_cross_gt_within_lsd": criterion_2,
        "criterion_3_baseline_sigma_d_near_zero": criterion_3,
        "criterion_4_sanity_check_hit_rate": criterion_4,
        "overall_pass": overall_pass,
    }


if __name__ == "__main__":
    cfg = load_config()
    report = build_report(cfg)
    out_path = Path(cfg.paths.report_dir) / "success_criteria_report.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\n최종 판정: {'PASS' if report['overall_pass'] else 'FAIL'}")
    print(f"리포트 저장 -> {out_path}")
