"""
§5.0-B slack_I = U_I - M_I 분포 시각화.

  1. corpus 전체 slack 히스토그램 + threshold 근방 구간 강조
  2. query 유형별 slack 분포 비교 (박스플롯) -- a/b/c 유형에 따라 bound tightness가 다른지 확인
  3. slack vs U_I 산점도 -- U_I가 threshold 근방에 몰려 있는데 slack이 큰 구간이 있는지
     (그 구간이 바로 "불필요한 drill-down"이 집중되는 곳)

한글 폰트 깨짐(이전 aggregate_depth_distribution.png에서 발견된 문제)을 여기서도
겪지 않도록, 그림 텍스트는 영어로 통일한다. 한글 폰트 이슈 자체의 해결은 별도 요청 시 처리.
"""
from __future__ import annotations
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from common.config_loader import load_config


def plot_slack_histogram(records: list, threshold_value: float, out_dir: Path):
    df = pd.DataFrame(records)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) 전체 slack 히스토그램
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.histplot(df["slack"], bins=50, ax=ax, color="steelblue")
    ax.axvline(df["slack"].mean(), color="red", linestyle="--", label=f"mean={df['slack'].mean():.3f}")
    ax.axvline(df["slack"].median(), color="orange", linestyle="--", label=f"median={df['slack'].median():.3f}")
    ax.set_title("Bound Tightness: slack_I = U_I - M_I distribution")
    ax.set_xlabel("slack (smaller = tighter bound)")
    ax.set_ylabel("count")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "slack_histogram.png", dpi=150)
    plt.close(fig)

    # 2) query 유형별 slack 박스플롯
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.boxplot(data=df, x="query_type", y="slack", ax=ax)
    ax.set_title("Slack distribution by query type")
    ax.set_xlabel("query type")
    ax.set_ylabel("slack")
    fig.tight_layout()
    fig.savefig(out_dir / "slack_by_query_type.png", dpi=150)
    plt.close(fig)

    # 3) U_I vs slack 산점도, threshold 수직선 표시 -- U_I가 T 근방인데 slack이 큰 점들이
    #    "unnecessary_drilldown"에 해당
    fig, ax = plt.subplots(figsize=(7, 5))
    colors = df["unnecessary_drilldown"].map({True: "crimson", False: "steelblue"})
    ax.scatter(df["U_I"], df["slack"], c=colors, alpha=0.4, s=10)
    ax.axvline(threshold_value, color="black", linestyle=":", label=f"T={threshold_value}")
    ax.set_title("U_I vs slack (red = unnecessary drill-down: M_I < T <= U_I)")
    ax.set_xlabel("U_I (predicted upper bound)")
    ax.set_ylabel("slack")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "slack_vs_upper_bound.png", dpi=150)
    plt.close(fig)

    print(f"slack 시각화 3종 저장 완료 -> {out_dir}")


if __name__ == "__main__":
    cfg = load_config()
    records_path = Path(cfg.paths.output_dir) / "bound_tightness" / "bound_tightness_records.pkl"
    with open(records_path, "rb") as f:
        records = pickle.load(f)

    out_dir = Path(cfg.paths.viz_dir) / "bound_tightness"
    plot_slack_histogram(records, threshold_value=cfg.ladr.threshold_fixed_value, out_dir=out_dir)
