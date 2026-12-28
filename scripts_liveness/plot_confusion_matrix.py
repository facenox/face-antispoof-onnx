"""读取推理结果 JSON，绘制带指标注释的混淆矩阵图。

支持两种输入：
1. infer_liveness.py 单图/目录模式输出的 ``results``（标签从图片路径的 live/spoof 目录推断）；
2. ``--eval`` 模式输出的 ``records``（记录中自带 ``label`` 字段）。
"""
import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager


def _setup_chinese_font() -> None:
    """优先加载 Windows 微软雅黑字体，避免中文显示为方框。"""
    for font_path in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf"):
        if Path(font_path).is_file():
            font_manager.fontManager.addfont(font_path)
            prop = font_manager.FontProperties(fname=font_path)
            plt.rcParams["font.family"] = prop.get_name()
            break
    plt.rcParams["axes.unicode_minus"] = False


def infer_label(record: Dict[str, Any]) -> str:
    """从记录字段或图片路径的父目录提取 live/spoof 标签。"""
    label = record.get("label")
    if label in ("live", "spoof"):
        return label
    path = Path(str(record.get("image", "")))
    for part in reversed(path.parts):
        if part.lower() in ("live", "spoof"):
            return part.lower()
    raise ValueError(f"无法确定标签: {record.get('image')}")


def _compute_auc(live_scores: List[float], spoof_scores: List[float]) -> float:
    """以 logit_diff 为 real 方向得分，用平均秩公式计算 ROC-AUC。"""
    values = np.asarray(live_scores + spoof_scores, dtype=np.float64)
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    ranks = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and sorted_values[end] == sorted_values[start]:
            end += 1
        ranks[order[start:end]] = (start + end + 1) / 2.0
        start = end
    n_live = len(live_scores)
    rank_sum = float(np.sum(ranks[:n_live]))
    return (rank_sum - n_live * (n_live + 1) / 2.0) / (n_live * len(spoof_scores))


def _load_records(report: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], float]:
    """解析 JSON 报告，返回标准化记录列表与默认阈值。"""
    records = report.get("records") or report.get("results")
    if not isinstance(records, list) or not records:
        raise ValueError("JSON 中缺少 results/records 列表")
    threshold = float(report.get("threshold", 0.0))
    normalized = []
    for record in records:
        normalized.append({
            "label": infer_label(record),
            "logit_diff": float(record["logit_diff"]),
        })
    return normalized, threshold


def _annotate_matrix(ax: plt.Axes, display: np.ndarray, counts: np.ndarray,
                     row_totals: np.ndarray, cmap_name: str, title: str,
                     value_fmt: str) -> None:
    """绘制 2x2 热力图并标注样本数与行内占比。"""
    cmap = plt.get_cmap(cmap_name)
    image = ax.imshow(display, cmap=cmap, vmin=0, vmax=max(float(display.max()), 1e-9))
    # matplotlib 3.3 的 set_xticks 第二个位置参数是 minor，标签需单独设置
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["预测：真人", "预测：攻击"])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["真实：真人 (Live)", "真实：攻击 (Spoof)"])
    ax.set_title(title, fontsize=12, pad=10)
    ax.tick_params(axis="both", labelsize=10)
    for row in range(2):
        for col in range(2):
            count = counts[row, col]
            percent = count / row_totals[row] * 100.0 if row_totals[row] else 0.0
            color = "white" if display[row, col] > display.max() * 0.55 else "black"
            if value_fmt == "percent":
                text = f"{percent:.1f}%\n({int(round(count))} 张)"
            else:
                text = f"{int(round(count))} 张\n{percent:.1f}%"
            ax.text(col, row, text, ha="center", va="center", fontsize=15,
                    fontweight="bold", color=color)
    ax.set_xticks(np.arange(-0.5, 2, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 2, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    plt.colorbar(image, ax=ax, fraction=0.046, pad=0.04)


def plot_confusion_matrix(report: Dict[str, Any], output_path: Path, threshold: float) -> None:
    """绘制计数 + 行归一化 + 指标汇总的混淆矩阵图并保存 PNG。"""
    records, _ = _load_records(report)
    live = [r for r in records if r["label"] == "live"]
    spoof = [r for r in records if r["label"] == "spoof"]
    if not live or not spoof:
        raise ValueError("评估数据必须同时包含 live 与 spoof")

    tp = sum(1 for r in live if r["logit_diff"] >= threshold)
    fn = len(live) - tp
    fp = sum(1 for r in spoof if r["logit_diff"] >= threshold)
    tn = len(spoof) - fp
    counts = np.array([[tp, fn], [fp, tn]], dtype=np.float64)
    row_totals = counts.sum(axis=1)
    ratios = counts / row_totals[:, None] * 100.0

    apcer = fp / len(spoof)
    bpcer = fn / len(live)
    acer = (apcer + bpcer) / 2.0
    accuracy = (tp + tn) / len(records)
    balanced = (tp / len(live) + tn / len(spoof)) / 2.0
    auc = _compute_auc([r["logit_diff"] for r in live], [r["logit_diff"] for r in spoof])

    _setup_chinese_font()
    fig = plt.figure(figsize=(13.5, 6.8), facecolor="white")
    grid = fig.add_gridspec(1, 2, width_ratios=[1, 1], wspace=0.35,
                            left=0.07, right=0.97, top=0.86, bottom=0.22)
    ax_count = fig.add_subplot(grid[0, 0])
    ax_norm = fig.add_subplot(grid[0, 1])
    _annotate_matrix(ax_count, counts, counts, row_totals, "Blues",
                     "混淆矩阵（样本数，行内百分比）", "count")
    _annotate_matrix(ax_norm, ratios, counts, row_totals, "OrRd",
                     "行归一化混淆矩阵（%）", "percent")

    model_name = Path(str(report.get("model", "unknown"))).name
    fig.suptitle(
        f"活体检测混淆矩阵 | {model_name} | N={len(records)}（Live={len(live)}, Spoof={len(spoof)}）| 阈值 logit_diff ≥ {threshold:g} 判为真人",
        fontsize=13, fontweight="bold", y=0.96,
    )
    metrics_text = (
        f"准确率 {accuracy * 100:.2f}%    平衡准确率 {balanced * 100:.2f}%    "
        f"APCER（攻击误判为真人）{apcer * 100:.2f}%    "
        f"BPCER（真人误判为攻击）{bpcer * 100:.2f}%    "
        f"ACER {acer * 100:.2f}%    ROC-AUC {auc:.4f}"
    )
    fig.text(0.5, 0.09, metrics_text, ha="center", va="center", fontsize=10.5,
             bbox=dict(boxstyle="round,pad=0.6", facecolor="#F5F7FA", edgecolor="#C8D0DC"))
    fig.text(0.5, 0.025,
             "行 = 真实标签，列 = 模型预测（logit_diff = logit_real − logit_spoof）；颜色越深表示样本数/占比越大",
             ha="center", fontsize=9, color="#555555")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[plot] 混淆矩阵已保存: {output_path}")
    print(f"[plot] 计数矩阵 [[TP_live_as_real, FN_live_as_spoof], [FP_spoof_as_real, TN_spoof_as_spoof]] = "
          f"{counts.astype(int).tolist()}")
    print(f"[plot] accuracy={accuracy:.4f} balanced={balanced:.4f} APCER={apcer:.4f} "
          f"BPCER={bpcer:.4f} ACER={acer:.4f} AUC={auc:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="由推理结果 JSON 绘制混淆矩阵图")
    parser.add_argument("--json", default="outputs/infer_results.json", help="推理结果 JSON 路径")
    parser.add_argument("--output", default="outputs/vis/confusion_matrix.png", help="输出 PNG 路径")
    parser.add_argument("--threshold", type=float, default=None,
                        help="logit_diff 阈值，默认使用 JSON 中的 threshold")
    args = parser.parse_args()
    report = json.loads(Path(args.json).read_text(encoding="utf-8"))
    threshold = args.threshold if args.threshold is not None else float(report.get("threshold", 0.0))
    plot_confusion_matrix(report, Path(args.output), threshold)


if __name__ == "__main__":
    main()
