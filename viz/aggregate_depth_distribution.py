"""
§5.0.6 corpus 전체 aggregate: query 유형별 평균 depth 분포.
RAPTOR Fig.7 스타일이되, 레이어 percentage가 아니라 query 유형으로 split한 버전.
"""
# from __future__ import annotations
# import pickle
# from pathlib import Path

# import numpy as np
# import pandas as pd
# import seaborn as sns
# import matplotlib.pyplot as plt

# import sys
# sys.path.append(str(Path(__file__).resolve().parent.parent))
# from common.config_loader import load_config


# def plot_aggregate_depth_distribution(records: list, out_path: Path):
#     rows = []
#     for r in records:
#         depth_vec = r["depth_vector"]
#         mean_depth = float(np.mean(depth_vec)) if depth_vec else float("nan")
#         rows.append({"query_type": r["query_type"], "mean_depth": mean_depth})

#     df = pd.DataFrame(rows)

#     fig, ax = plt.subplots(figsize=(7, 5))
#     sns.violinplot(data=df, x="query_type", y="mean_depth", ax=ax, cut=0)
#     sns.stripplot(data=df, x="query_type", y="mean_depth", ax=ax, color="black", size=3, alpha=0.5)
#     ax.set_title("Query-type별 평균 drill-down depth 분포 (corpus 전체)")
#     ax.set_xlabel("Query type")
#     ax.set_ylabel("Mean depth per query (문단 평균)")
#     fig.tight_layout()

#     out_path.parent.mkdir(parents=True, exist_ok=True)
#     fig.savefig(out_path, dpi=150)
#     plt.close(fig)
#     print(f"aggregate 분포 그림 저장 -> {out_path}")


# if __name__ == "__main__":
#     cfg = load_config()
#     records_path = Path(cfg.paths.depth_records_dir) / "ladr_v2_records.pkl"
#     with open(records_path, "rb") as f:
#         records = pickle.load(f)

#     out_path = Path(cfg.paths.viz_dir) / "aggregate_depth_distribution.png"
#     plot_aggregate_depth_distribution(records, out_path)

from __future__ import annotations
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from common.config_loader import load_config


def plot_aggregate_depth_distribution(records: list, out_path: Path):
    rows = []
    for r in records:
        depth_vec = r["depth_vector"]
        mean_depth = float(np.mean(depth_vec)) if depth_vec else float("nan")
        rows.append({"query_type": r["query_type"], "mean_depth": mean_depth})

    df = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(7, 5))
    sns.violinplot(data=df, x="query_type", y="mean_depth", ax=ax, cut=0)
    sns.stripplot(data=df, x="query_type", y="mean_depth", ax=ax, color="black", size=3, alpha=0.5)
    
    # Translated graph content
    ax.set_title("Average Drill-Down Depth Distribution by Query Type (Entire Corpus)")
    ax.set_xlabel("Query type")
    ax.set_ylabel("Mean depth per query (Paragraph average)")
    fig.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved aggregate distribution plot -> {out_path}")


if __name__ == "__main__":
    cfg = load_config()
    records_path = Path(cfg.paths.depth_records_dir) / "ladr_v2_records.pkl"
    with open(records_path, "rb") as f:
        records = pickle.load(f)

    out_path = Path(cfg.paths.viz_dir) / "aggregate_depth_distribution.png"
    plot_aggregate_depth_distribution(records, out_path)