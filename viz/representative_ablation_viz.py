"""
§3.3-b 대표벡터 ablation 시각화 (영어 라벨 -- 한글 폰트 깨짐 방지, 이전 이슈 참고).

  1. slack_by_method_boxplot.png     : 4방식 전체 slack 분포 박스플롯 (한 그림에서 직접 비교)
  2. slack_by_method_multi_sent.png  : 단일 문장 문단을 제외한 "정직한" slack 비교
  3. epsilon_by_method_boxplot.png   : epsilon_I 자체의 방식별 분포 (slack 차이의 원인 진단용)
  4. unnecessary_drilldown_bar.png   : 방식별 불필요한 drill-down 비율 막대그래프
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

METHOD_ORDER = ["node_text_embedding", "mean_centroid", "medoid", "meb"]


def plot_all(all_records: list, out_dir: Path):
    df = pd.DataFrame(all_records)
    df["method"] = pd.Categorical(df["method"], categories=METHOD_ORDER, ordered=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) slack 전체 비교
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.boxplot(data=df, x="method", y="slack", order=METHOD_ORDER, ax=ax)
    ax.set_title("Bound tightness (slack) by representative method")
    ax.set_ylabel("slack = U_I - M_I  (smaller = tighter)")
    ax.set_xlabel("representative method")
    fig.tight_layout()
    fig.savefig(out_dir / "slack_by_method_boxplot.png", dpi=150)
    plt.close(fig)

    # 2) 단일 문장 문단 제외 비교
    df_multi = df[df["n_sentences"] >= 2]
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.boxplot(data=df_multi, x="method", y="slack", order=METHOD_ORDER, ax=ax)
    ax.set_title("Slack by method (paragraphs with >=2 sentences only)")
    ax.set_ylabel("slack = U_I - M_I")
    ax.set_xlabel("representative method")
    fig.tight_layout()
    fig.savefig(out_dir / "slack_by_method_multi_sent.png", dpi=150)
    plt.close(fig)

    # 3) epsilon_I 자체 비교 (slack 차이의 원인이 epsilon인지 s_I-M_I 격차인지 진단)
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.boxplot(data=df_multi, x="method", y="epsilon_I", order=METHOD_ORDER, ax=ax)
    ax.set_title("epsilon_I by method (paragraphs with >=2 sentences only)")
    ax.set_ylabel("epsilon_I (quantization radius)")
    ax.set_xlabel("representative method")
    fig.tight_layout()
    fig.savefig(out_dir / "epsilon_by_method_boxplot.png", dpi=150)
    plt.close(fig)

    # 4) 불필요한 drill-down 비율
    ratio_by_method = df.groupby("method")["unnecessary_drilldown"].mean().reindex(METHOD_ORDER)
    fig, ax = plt.subplots(figsize=(8, 5))
    ratio_by_method.plot(kind="bar", ax=ax, color="crimson")
    ax.set_title("Unnecessary drill-down ratio by method (M_I < T <= U_I)")
    ax.set_ylabel("ratio")
    ax.set_xlabel("representative method")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=20)
    fig.tight_layout()
    fig.savefig(out_dir / "unnecessary_drilldown_bar.png", dpi=150)
    plt.close(fig)

    print(f"대표벡터 ablation 시각화 4종 저장 완료 -> {out_dir}")


if __name__ == "__main__":
    cfg = load_config()
    records_path = Path(cfg.paths.output_dir) / "bound_tightness" / "ablation" / "all_methods_records.pkl"
    with open(records_path, "rb") as f:
        all_records = pickle.load(f)

    out_dir = Path(cfg.paths.viz_dir) / "representative_ablation"
    plot_all(all_records, out_dir)
