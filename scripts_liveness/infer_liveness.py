"""facenox MiniFASNetV2-SE ONNX Runtime 推理入口（单图/多图/目录递归 + 可选评估）。

流水线::

    BGR 原图 -> (YuNet bbox 或整图 bbox) -> 1.5 倍反射方形裁剪
    -> RGB letterbox 128×128 -> /255 折入首层卷积（默认 0~255 输入）
    -> ONNX Runtime -> 2 类 logits -> postprocess_liveness()

判定口径（上游 facenox）：``is_real = (logit[0] - logit[1] >= threshold)``，
默认阈值 ``0.0``（等价 demo --threshold 0.5）。

用法::

    # 单图 / 多图 / 目录递归 + 可视化
    python scripts_liveness\\infer_liveness.py --image assets\\docs\\face.jpg \
        --liveness-onnx outputs\\onnx\\MiniFASNetV2SE_opset9_gemm_255fold.onnx \
        --output-dir outputs\\vis

    # 按 live/spoof 目录统计 APCER/BPCER/ACER/AUC/混淆矩阵
    python scripts_liveness\\infer_liveness.py \
        --liveness-onnx outputs\\onnx\\MiniFASNetV2SE_opset9_gemm_255fold.onnx \
        --eval E:\\ov4600_models\\liveness_detection\\uniface\\test_pic\\CelebA_Spoof-mini\\val \
        --eval-limit 100 --eval-seed 20261225
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import onnxruntime as ort

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import config_liveness as config  # noqa: E402
from liveness_postprocess import postprocess_liveness  # noqa: E402
from liveness_preprocess import (  # noqa: E402
    crop_face_rgb,
    preprocess_crop_rgb,
)

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ---------------------------------------------------------------------------
# 输入发现与模型会话
# ---------------------------------------------------------------------------

def discover_images(inputs: Sequence[str]) -> List[Path]:
    """展开单图、多图与目录递归，按路径稳定排序去重。"""
    found: List[Path] = []
    for item in inputs:
        path = Path(item)
        if path.is_file():
            if path.suffix.lower() in SUPPORTED_EXTENSIONS:
                found.append(path)
        elif path.is_dir():
            found.extend(
                sorted(p for p in path.rglob("*")
                       if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS)
            )
        else:
            raise FileNotFoundError(f"输入路径不存在: {path}")
    unique = sorted(set(found))
    if not unique:
        raise FileNotFoundError(f"未发现支持的图片: {list(inputs)}")
    return unique


def resolve_input_scale(model_path: Path, input_scale: str) -> bool:
    """返回是否 /255（True=0~1 原契约，False=0~255 折入卷积主模型）。"""
    if input_scale == "0_1":
        return True
    if input_scale == "0_255":
        return False
    # auto：文件名含 255fold 判定为 0~255 输入
    return "255fold" not in model_path.name.lower()


def create_session(model_path: Path) -> Tuple[ort.InferenceSession, str]:
    """创建 CPUExecutionProvider 会话并返回输入名。"""
    if not model_path.is_file():
        raise FileNotFoundError(f"ONNX 模型不存在: {model_path}")
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    return session, session.get_inputs()[0].name


def load_detector() -> Any:
    """加载现有 YuNet 检测器（只在 detect/auto 模式使用）。"""
    sys.path.insert(0, config.SWIN_FACE_DIR)
    from edge_faceid_db.yunet_face import YunetOnnxDetector  # 延迟导入

    if not config.YUNET_ONNX.is_file():
        raise FileNotFoundError(f"YuNet ONNX 不存在: {config.YUNET_ONNX}")
    return YunetOnnxDetector(str(config.YUNET_ONNX))


# ---------------------------------------------------------------------------
# 人脸 bbox 选择与单张推理
# ---------------------------------------------------------------------------

def choose_bbox(
    image_bgr: np.ndarray,
    bbox_mode: str,
    detector: Optional[Any],
) -> Tuple[List[float], Optional[float], str]:
    """按模式返回 (bbox_xyxy, det_score, bbox_source)。"""
    height, width = image_bgr.shape[:2]
    if bbox_mode == "full":
        return [0.0, 0.0, float(width), float(height)], None, "full_image"
    if detector is None:
        raise ValueError(f"bbox_mode={bbox_mode} 需要 YuNet 检测器")
    faces = detector.detect(image_bgr)
    if not faces:
        if bbox_mode == "auto":
            return [0.0, 0.0, float(width), float(height)], None, "full_fallback"
        raise RuntimeError("YuNet 未检测到人脸")
    face = max(faces, key=lambda item: float(item.det_score))
    bbox = [float(v) for v in face.bbox[:4]]
    return bbox, float(face.det_score), "yunet"


def infer_crop_rgb(
    crop_rgb: np.ndarray,
    session: ort.InferenceSession,
    input_name: str,
    to_unit_range: bool,
    threshold: float,
) -> Dict[str, Any]:
    """对 128×128 RGB 裁剪图做预处理 + ORT 推理 + 后处理。"""
    blob = preprocess_crop_rgb(crop_rgb, config.MODEL_IMG_SIZE, to_unit_range)
    raw = session.run(None, {input_name: blob})[0]
    return postprocess_liveness(raw, threshold)


def infer_image_bgr(
    image_bgr: np.ndarray,
    session: ort.InferenceSession,
    input_name: str,
    to_unit_range: bool,
    threshold: float,
    bbox_mode: str,
    detector: Optional[Any],
) -> Dict[str, Any]:
    """单张原图推理：选 bbox → 1.5 倍反射裁剪 → 推理 → 返回逐脸结果。"""
    bbox, det_score, source = choose_bbox(image_bgr, bbox_mode, detector)
    crop_rgb = crop_face_rgb(image_bgr, bbox, config.CROP_EXPANSION)
    result = infer_crop_rgb(crop_rgb, session, input_name, to_unit_range, threshold)
    result.update({
        "bbox_xyxy": [round(float(v), 3) for v in bbox],
        "det_score": None if det_score is None else round(det_score, 6),
        "bbox_source": source,
        "crop_shape": list(crop_rgb.shape),
    })
    return result


def draw_result(image_bgr: np.ndarray, result: Dict[str, Any]) -> np.ndarray:
    """在图上画 bbox 与判定文本：绿色 real，红色 spoof。"""
    canvas = image_bgr.copy()
    color = (0, 200, 0) if result["is_real"] else (0, 0, 255)
    x1, y1, x2, y2 = [int(round(v)) for v in result["bbox_xyxy"]]
    cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
    label = "{} diff={:.3f} p_real={:.3f}".format(
        result["status"].upper(), result["logit_diff"], result["p_real"]
    )
    text_y = max(20, y1 - 8)
    cv2.putText(canvas, label, (max(0, x1), text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return canvas


# ---------------------------------------------------------------------------
# 评估指标
# ---------------------------------------------------------------------------

def compute_metrics(records: Sequence[Dict[str, Any]], threshold: float) -> Dict[str, Any]:
    """按给定阈值统计 APCER/BPCER/ACER/准确率/混淆矩阵。"""
    live = [r for r in records if r["label"] == "live"]
    spoof = [r for r in records if r["label"] == "spoof"]
    tp = sum(1 for r in live if r["logit_diff"] >= threshold)
    fn = len(live) - tp
    fp = sum(1 for r in spoof if r["logit_diff"] >= threshold)
    tn = len(spoof) - fp
    apcer = fp / len(spoof) if spoof else float("nan")
    bpcer = fn / len(live) if live else float("nan")
    acer = (apcer + bpcer) / 2.0 if spoof and live else float("nan")
    total = len(live) + len(spoof)
    accuracy = (tp + tn) / total if total else float("nan")
    balanced = ((tp / len(live)) + (tn / len(spoof))) / 2.0 if live and spoof else float("nan")
    return {
        "threshold": float(threshold),
        "live_total": len(live),
        "spoof_total": len(spoof),
        "confusion_matrix": {"TP_live_as_real": tp, "FN_live_as_spoof": fn,
                             "FP_spoof_as_real": fp, "TN_spoof_as_spoof": tn},
        "APCER": apcer,
        "BPCER": bpcer,
        "ACER": acer,
        "accuracy": accuracy,
        "balanced_accuracy": balanced,
    }


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """计算平均秩（处理并列），用于纯 numpy 的 AUC。"""
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    sorted_values = values[order]
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and sorted_values[end] == sorted_values[start]:
            end += 1
        average = (start + end + 1) / 2.0
        ranks[order[start:end]] = average
        start = end
    return ranks


def compute_auc(live_scores: Sequence[float], spoof_scores: Sequence[float]) -> float:
    """以 logit_diff 为 real 方向得分，用 Mann-Whitney U 统计计算 ROC-AUC。"""
    if not live_scores or not spoof_scores:
        return float("nan")
    scores = np.asarray(list(live_scores) + list(spoof_scores), dtype=np.float64)
    ranks = _average_ranks(scores)
    n_live = len(live_scores)
    positive_rank_sum = float(np.sum(ranks[:n_live]))
    return (positive_rank_sum - n_live * (n_live + 1) / 2.0) / (n_live * len(spoof_scores))


def sweep_best_threshold(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """在 logit_diff 候选值上扫描，返回 ACER 最小的阈值及对应指标。"""
    candidates = sorted({0.0} | {round(float(r["logit_diff"]), 6) for r in records})
    best_metrics: Optional[Dict[str, Any]] = None
    for threshold in candidates:
        metrics = compute_metrics(records, threshold)
        if best_metrics is None:
            best_metrics = metrics
            continue
        if (metrics["ACER"], -metrics["balanced_accuracy"]) < (
            best_metrics["ACER"], -best_metrics["balanced_accuracy"]
        ):
            best_metrics = metrics
    assert best_metrics is not None
    return best_metrics


def sample_eval_images(directory: Path, limit: int, seed: int) -> List[Path]:
    """从类别目录递归列图并按固定种子抽样（排序后抽样，结果可复现）。"""
    if not directory.is_dir():
        raise FileNotFoundError(f"评估类别目录不存在: {directory}")
    images = sorted(p for p in directory.rglob("*")
                    if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS)
    if not images:
        raise FileNotFoundError(f"评估类别目录没有图片: {directory}")
    if limit <= 0 or limit >= len(images):
        return images
    rng = random.Random(seed)
    chosen = rng.sample(images, limit)
    return sorted(chosen)


def run_evaluation(args: argparse.Namespace, session: ort.InferenceSession,
                   input_name: str, to_unit_range: bool, detector: Optional[Any]) -> Dict[str, Any]:
    """在 live/spoof 目录上逐张评估，保存指标 JSON 并返回结果。"""
    eval_root = Path(args.eval)
    records: List[Dict[str, Any]] = []
    errors: List[Dict[str, str]] = []
    for label in ("live", "spoof"):
        images = sample_eval_images(eval_root / label, args.eval_limit, args.eval_seed)
        for image_path in images:
            image_bgr = cv2.imread(str(image_path))
            if image_bgr is None:
                errors.append({"image": str(image_path), "error": "cv2.imread 返回 None"})
                continue
            try:
                result = infer_image_bgr(
                    image_bgr, session, input_name, to_unit_range, args.threshold,
                    args.bbox_mode, detector,
                )
            except Exception as error:  # 单张失败记录后继续，不静默丢弃
                errors.append({"image": str(image_path), "error": f"{type(error).__name__}: {error}"})
                continue
            records.append({
                "image": str(image_path),
                "label": label,
                "logit_diff": result["logit_diff"],
                "p_real": result["p_real"],
                "is_real": result["is_real"],
                "bbox_source": result["bbox_source"],
            })
    if not any(r["label"] == "live" for r in records) or not any(r["label"] == "spoof" for r in records):
        raise RuntimeError(f"评估集缺少 live 或 spoof 有效样本: root={eval_root} errors={len(errors)}")

    default_metrics = compute_metrics(records, args.threshold)
    best_metrics = sweep_best_threshold(records)
    auc = compute_auc(
        [r["logit_diff"] for r in records if r["label"] == "live"],
        [r["logit_diff"] for r in records if r["label"] == "spoof"],
    )
    report = {
        "eval_root": str(eval_root),
        "model": args.liveness_onnx,
        "input_scale": "0_1" if to_unit_range else "0_255",
        "bbox_mode": args.bbox_mode,
        "eval_limit": args.eval_limit,
        "eval_seed": args.eval_seed,
        "image_count": len(records),
        "error_count": len(errors),
        "errors": errors,
        "AUC_logit_diff": auc,
        "metrics_default_threshold": default_metrics,
        "metrics_best_threshold": best_metrics,
        "records": records,
    }
    output_path = Path(args.json) if args.json else (
        config.EVAL_OUTPUT_DIR / f"eval_{eval_root.name}.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print_metrics_summary(report, output_path)
    maybe_save_confusion_matrix(
        records, Path(args.liveness_onnx), args.threshold, None, [args.eval],
    )
    return report


def maybe_save_confusion_matrix(
    records: Sequence[Dict[str, Any]],
    model_path: Path,
    threshold: float,
    output_dir: Optional[Path],
    input_paths: Optional[Sequence[str]],
) -> Optional[Path]:
    """记录同时含 live/spoof 标签时自动绘制混淆矩阵图。

    默认保存到可视化目录的父目录（如 outputs\\vis -> outputs\\），避免与
    大量单张可视化图混在一起；未指定输出目录时保存到 outputs\\。
    """
    try:
        from plot_confusion_matrix import infer_label, plot_confusion_matrix
    except Exception as error:  # 绘图依赖缺失不应影响推理主流程
        print(f"[warn] 跳过混淆矩阵绘图: {type(error).__name__}: {error}", file=sys.stderr)
        return None
    labels = set()
    for record in records:
        try:
            labels.add(infer_label(record))
        except (KeyError, ValueError):
            return None
    if not {"live", "spoof"} <= labels:
        return None

    if output_dir is not None:
        target_dir = output_dir.parent if output_dir.name.lower() == "vis" else output_dir
    else:
        target_dir = config.OUTPUTS_DIR
    tag = Path(input_paths[0]).name if input_paths else "infer"
    output_path = target_dir / f"confusion_matrix_{tag}.png"
    report = {"model": str(model_path), "threshold": threshold, "results": list(records)}
    try:
        plot_confusion_matrix(report, output_path, threshold)
    except Exception as error:
        print(f"[warn] 混淆矩阵图生成失败: {type(error).__name__}: {error}", file=sys.stderr)
        return None
    return output_path


def print_metrics_summary(report: Dict[str, Any], output_path: Path) -> None:
    """在终端打印评估摘要。"""
    default = report["metrics_default_threshold"]
    best = report["metrics_best_threshold"]
    print("[eval] images={} errors={} AUC={:.4f}".format(
        report["image_count"], report["error_count"], report["AUC_logit_diff"]))
    for name, metrics in (("default", default), ("best", best)):
        print("[eval] {:<7} thr={:+.4f} APCER={:.4f} BPCER={:.4f} ACER={:.4f} "
              "acc={:.4f} bal_acc={:.4f} conf={}".format(
                  name, metrics["threshold"], metrics["APCER"], metrics["BPCER"],
                  metrics["ACER"], metrics["accuracy"], metrics["balanced_accuracy"],
                  metrics["confusion_matrix"]))
    print(f"[eval] json -> {output_path}")


# ---------------------------------------------------------------------------
# 命令行入口
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    """解析推理/评估参数。"""
    parser = argparse.ArgumentParser(description="facenox MiniFASNetV2-SE ONNX 推理与评估")
    parser.add_argument("--image", nargs="+", default=None,
                        help="单图、多图或目录（递归），支持 jpg/jpeg/png/bmp/webp")
    parser.add_argument("--liveness-onnx", default=str(config.MODEL_PATH),
                        help="活体 ONNX 路径，默认折入 /255 的 0~255 主模型")
    parser.add_argument("--input-scale", choices=["auto", "0_255", "0_1"], default="auto",
                        help="ONNX 输入域；auto：文件名含 255fold 用 0~255，否则 0~1")
    parser.add_argument("--output-dir", default=None, help="可视化输出目录（可选）")
    parser.add_argument("--json", default=None, help="推理或评估 JSON 输出路径（可选）")
    parser.add_argument("--threshold", type=float, default=config.DEFAULT_LOGIT_THRESHOLD,
                        help="logit_diff 判定阈值，默认 0.0（等价 demo --threshold 0.5）")
    parser.add_argument("--bbox-mode", choices=["auto", "detect", "full"], default=None,
                        help="auto=YuNet 失败回退整图；detect=必须检测到人脸；full=整图作为人脸区域")
    parser.add_argument("--eval", default=None,
                        help="评估根目录，需包含 live/ 与 spoof/ 子目录（支持递归）")
    parser.add_argument("--eval-limit", type=int, default=config.EVAL_PER_CLASS,
                        help="每类最多评估图片数，默认 100")
    parser.add_argument("--eval-seed", type=int, default=config.SAMPLE_SEED,
                        help="评估抽样随机种子")
    args = parser.parse_args()
    if args.image is None and args.eval is None:
        parser.error("必须提供 --image 或 --eval")
    return args


def main() -> None:
    """命令行入口：按模式执行推理可视化或数据集评估。"""
    args = parse_args()
    model_path = Path(args.liveness_onnx)
    to_unit_range = resolve_input_scale(model_path, args.input_scale)
    session, input_name = create_session(model_path)
    if args.eval is not None:
        args.bbox_mode = args.bbox_mode or "full"
        detector = None if args.bbox_mode == "full" else load_detector()
        run_evaluation(args, session, input_name, to_unit_range, detector)
        return

    args.bbox_mode = args.bbox_mode or "auto"
    detector = None if args.bbox_mode == "full" else load_detector()
    images = discover_images(args.image)
    output_dir = Path(args.output_dir) if args.output_dir else None
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)

    all_records: List[Dict[str, Any]] = []
    for index, image_path in enumerate(images):
        image_bgr = cv2.imread(str(image_path))
        if image_bgr is None:
            print(f"[warn] 无法读取图片，跳过: {image_path}", file=sys.stderr)
            continue
        try:
            result = infer_image_bgr(
                image_bgr, session, input_name, to_unit_range, args.threshold,
                args.bbox_mode, detector,
            )
        except Exception as error:
            print(f"[warn] 推理失败 {image_path}: {type(error).__name__}: {error}", file=sys.stderr)
            continue
        record = {"image": str(image_path), **result}
        all_records.append(record)
        print("{image}: {status} logit_diff={logit_diff:.4f} p_real={p_real:.4f} "
              "p_attack={p_attack:.4f} class_id={class_id} bbox_source={bbox_source} logits={logits}".format(
                  image=image_path, **result))
        if output_dir is not None:
            vis = draw_result(image_bgr, result)
            out_path = output_dir / f"{image_path.stem}_vis.jpg"
            if len(images) > 1 and out_path.exists():
                out_path = output_dir / f"{image_path.stem}_{index}_vis.jpg"
            cv2.imwrite(str(out_path), vis)

    json_path = Path(args.json) if args.json else (
        config.OUTPUTS_DIR / "infer_results.json" if args.output_dir else None
    )
    if json_path is not None:
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps({
            "model": str(model_path),
            "input_scale": "0_1" if to_unit_range else "0_255",
            "threshold": args.threshold,
            "bbox_mode": args.bbox_mode,
            "results": all_records,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[json] {json_path}")

    maybe_save_confusion_matrix(
        all_records, model_path, args.threshold, output_dir, args.image,
    )


if __name__ == "__main__":
    main()
