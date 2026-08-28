"""
§5.0.7 통계 검정.

"cross-type LSD > within-type LSD"를 Wilcoxon signed-rank test로 검증.
paired test이므로 두 그룹의 표본 수가 같아야 하는데, within/cross 쌍의 개수는 문서별로
다르게 생성되므로(§within_vs_cross_type.py 주석 참고) 여기서는 각 그룹의 분포를
독립적으로 취급하는 방식(등수 매칭 없이 정렬 후 절단) 대신, scipy.stats.mannwhitneyu를
1차로 사용하고, 표본 수가 우연히 같을 때만 참고용으로 wilcoxon도 함께 리포트한다.

(연구자 메모: 문서 단위 짝지음이 필요한 엄밀한 paired 설계로 확장하려면 문서별
평균 cross-type LSD 대 평균 within-type LSD로 집계해 문서 단위 paired test를 수행하는
방식이 더 엄밀하다 — 이 스크립트는 그 "문서 단위 paired" 버전을 기본으로 사용하고,
전체 쌍 단위 mannwhitneyu는 보조 지표로 함께 리포트한다.)
"""
from __future__ import annotations
import json
import pickle
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import stats

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from common.config_loader import load_config
from metrics.lsd import lsd_simple
from metrics.within_vs_cross_type import build_lsd_pairs


def _doc_level_paired_lsd(records: list) -> tuple[list, list]:
    """문서별로 within-type 평균 LSD와 cross-type 평균 LSD를 하나씩 산출해 paired 배열 생성.
    둘 다 존재하는 문서만 사용 (within 쌍이 없는 문서 — 즉 동일 유형이 1개뿐인 문서는 제외)."""
    by_doc = defaultdict(list)
    for r in records:
        by_doc[r["doc_id"]].append(r)

    doc_within_means, doc_cross_means = [], []
    for doc_id, doc_records in by_doc.items():
        within_scores, cross_scores = [], []
        for r1, r2 in combinations(doc_records, 2):
            d1, d2 = np.array(r1["depth_vector"]), np.array(r2["depth_vector"])
            if d1.shape != d2.shape:
                continue
            score = lsd_simple(d1, d2)
            if r1["query_type"] == r2["query_type"]:
                within_scores.append(score)
            else:
                cross_scores.append(score)
        if within_scores and cross_scores:
            doc_within_means.append(float(np.mean(within_scores)))
            doc_cross_means.append(float(np.mean(cross_scores)))

    return doc_within_means, doc_cross_means


def run_tests(records: list) -> dict:
    within_simple, within_fine, cross_simple, cross_fine = build_lsd_pairs(records)

    report = {
        "n_within_pairs": len(within_simple),
        "n_cross_pairs": len(cross_simple),
        "within_simple_mean": float(np.mean(within_simple)) if within_simple else None,
        "cross_simple_mean": float(np.mean(cross_simple)) if cross_simple else None,
    }

    # 보조 지표: 전체 쌍 단위 Mann-Whitney U (독립표본 가정, 문서 간 pooling)
    if within_simple and cross_simple:
        u_stat, u_p = stats.mannwhitneyu(cross_simple, within_simple, alternative="greater")
        report["mannwhitneyu_pooled"] = {"statistic": float(u_stat), "p_value": float(u_p)}
    else:
        report["mannwhitneyu_pooled"] = None

    # 주 검정: 문서 단위 paired Wilcoxon signed-rank test
    doc_within_means, doc_cross_means = _doc_level_paired_lsd(records)
    report["n_docs_with_both_pair_types"] = len(doc_within_means)
    if len(doc_within_means) >= 5:   # wilcoxon은 표본이 너무 적으면 검정력이 무의미
        w_stat, w_p = stats.wilcoxon(doc_cross_means, doc_within_means, alternative="greater")
        report["wilcoxon_doc_level"] = {"statistic": float(w_stat), "p_value": float(w_p)}
    else:
        report["wilcoxon_doc_level"] = None
        report["wilcoxon_doc_level_warning"] = (
            f"paired 문서 수가 {len(doc_within_means)}개로 부족합니다 (>=5 권장). "
            f"pilot 문서 수를 늘리거나 a_factual count를 늘려 within-type 쌍을 확보하세요."
        )

    return report


if __name__ == "__main__":
    cfg = load_config()
    records_path = Path(cfg.paths.depth_records_dir) / "ladr_v2_records.pkl"
    with open(records_path, "rb") as f:
        records = pickle.load(f)

    report = run_tests(records)
    out_path = Path(cfg.paths.report_dir) / "wilcoxon_test_report.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"리포트 저장 -> {out_path}")
