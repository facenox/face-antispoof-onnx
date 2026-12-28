"""从 anti-spoof 数据集抽取攻击图，生成 128×128 RGB spoof 校准集与原图备份（来源只读）。

口径（与 live 校准、推理一致）:
    - 数据源：``uniface/test_pic/anti-spoof/{printouts,cut-out-printouts,replay}``（只读）；
    - 抽样：每类固定配额（默认 67/67/66，共 200 张），按 9 个源视频分层、
      类内固定种子均匀抽样；
    - 每张：YuNet 检测人脸（多脸取 det_score 最高，得分低于阈值则跳过并补抽）→
      bbox 1.5 倍反射方形裁剪 → letterbox 128 RGB；
    - 输出裁剪图：``calibration/spoof/<类别前缀>__<原文件名>.png``（128×128 PNG）；
    - 原图备份：``calibration_originals/spoof/<同样的类别前缀名>.jpg``（字节原样复制）；
    - 幂等：裁剪图与备份都已存在且非 ``--overwrite`` 时跳过；原图缺失时补齐。

风险提示:
    - anti-spoof 为手机拍摄的可见光 RGB 数据，与 live 校准图（座舱 NIR 灰度）域不同；
      混合后能覆盖攻击样本的输出激活范围，但不代表座舱真实攻击分布。

用法::

    python scripts_liveness\\prepare_spoof_calibration.py
    python scripts_liveness\\prepare_spoof_calibration.py --overwrite
"""
from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import cv2

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import config_liveness as config  # noqa: E402
from liveness_preprocess import crop_face_rgb, letterbox_rgb  # noqa: E402

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPOOF_LABEL = "spoof"
# 类别目录名 → 输出文件名前缀（printouts 与 cut-out-printouts 原始文件名会重名）
CLASS_PREFIXES = {
    "printouts": "printouts",
    "cut-out-printouts": "cutout",
    "replay": "replay",
}
# 帧文件名末尾的 _0001 序号，剥离后即视频 clip 标识
FRAME_SUFFIX_PATTERN = re.compile(r"_\d{4}$")


def discover_frames(class_dir: Path) -> List[Path]:
    """列出攻击类别目录下的全部帧图片，按文件名排序。"""
    if not class_dir.is_dir():
        raise FileNotFoundError(f"攻击类别目录不存在: {class_dir}")
    frames = sorted(
        p for p in class_dir.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    if not frames:
        raise FileNotFoundError(f"攻击类别目录没有图片: {class_dir}")
    return frames


def build_candidate_order(frames: List[Path], seed: int) -> List[Path]:
    """按视频 clip 分层：clip 内固定种子洗牌，再跨 clip 轮询交错，保证各视频均匀且不连续。"""
    groups: Dict[str, List[Path]] = defaultdict(list)
    for frame in frames:
        clip = FRAME_SUFFIX_PATTERN.sub("", frame.stem)
        groups[clip].append(frame)
    rng = random.Random(f"{seed}:{frames[0].parent.name}")
    clip_names = sorted(groups)
    for clip in clip_names:
        groups[clip].sort()
        rng.shuffle(groups[clip])
    order: List[Path] = []
    max_len = max(len(groups[clip]) for clip in clip_names)
    for index in range(max_len):
        for clip in clip_names:
            if index < len(groups[clip]):
                order.append(groups[clip][index])
    return order


def is_already_128_rgb(path: Path) -> bool:
    """判断目标裁剪图是否已是 128×128×3 的图片（幂等跳过依据）。"""
    if not path.is_file():
        return False
    image = cv2.imread(str(path))
    return image is not None and image.shape == (config.MODEL_IMG_SIZE, config.MODEL_IMG_SIZE, 3)


def backup_original(source: Path, destination: Path) -> Path:
    """把攻击原图按字节原样复制到工作区备份目录（已存在则跳过，幂等）。"""
    if not destination.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(str(source), str(destination))
    return destination


def load_detector() -> Any:
    """加载现有 YuNet 检测器（只用于取原图人脸 bbox）。"""
    sys.path.insert(0, config.SWIN_FACE_DIR)
    from edge_faceid_db.yunet_face import YunetOnnxDetector  # 延迟导入

    if not config.YUNET_ONNX.is_file():
        raise FileNotFoundError(f"YuNet ONNX 不存在: {config.YUNET_ONNX}")
    return YunetOnnxDetector(str(config.YUNET_ONNX))


def process_frame(
    source: Path,
    prefix: str,
    output_dir: Path,
    originals_backup_dir: Path,
    detector: Any,
    det_score_min: float,
    overwrite: bool,
) -> Dict[str, Any]:
    """单帧：YuNet 检测 → 1.5 倍反射裁剪 → letterbox 128 RGB；同时备份原图。"""
    output_name = f"{prefix}__{source.stem}"
    destination = output_dir / SPOOF_LABEL / f"{output_name}.png"
    backup_path = originals_backup_dir / SPOOF_LABEL / f"{prefix}__{source.name}"
    record: Dict[str, Any] = {
        "label": SPOOF_LABEL,
        "source": str(source),
        "destination": str(destination),
        "backup": str(backup_path),
    }
    if not overwrite and is_already_128_rgb(destination):
        # 已生成的选中帧：补齐可能缺失的原图备份后幂等跳过
        backup_original(source, backup_path)
        record.update({"skipped": True, "selected": True, "reason": "目标已是 128×128×3，跳过（幂等）"})
        return record

    image_bgr = cv2.imread(str(source))
    if image_bgr is None:
        record.update({"skipped": False, "selected": False, "reason": "无法读取图片"})
        return record
    faces = detector.detect(image_bgr)
    if not faces:
        record.update({"skipped": False, "selected": False, "reason": "YuNet 未检测到人脸"})
        return record
    face = max(faces, key=lambda item: float(item.det_score))
    det_score = float(face.det_score)
    if det_score < det_score_min:
        record.update({
            "skipped": False, "selected": False, "det_score": round(det_score, 6),
            "reason": f"det_score < {det_score_min}",
        })
        return record
    bbox = [float(v) for v in face.bbox[:4]]
    height, width = image_bgr.shape[:2]
    crop = crop_face_rgb(image_bgr, bbox, config.CROP_EXPANSION)
    resized = letterbox_rgb(crop, config.MODEL_IMG_SIZE)
    if resized.shape != (config.MODEL_IMG_SIZE, config.MODEL_IMG_SIZE, 3):
        raise ValueError(f"预处理输出形状异常: {source} -> {resized.shape}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    # OpenCV 写图按 BGR 编码，这里转回 BGR 保存 RGB 像素内容
    if not cv2.imwrite(str(destination), cv2.cvtColor(resized, cv2.COLOR_RGB2BGR)):
        raise OSError(f"写入攻击校准图失败: {destination}")
    # 仅对通过检测的选中帧备份原图（被拒绝的候选帧不复制）
    backup_original(source, backup_path)
    record.update({
        "skipped": False,
        "selected": True,
        "original_shape": [height, width, image_bgr.shape[2]],
        "faces_detected": len(faces),
        "selected_bbox_xyxy": [round(v, 3) for v in bbox],
        "det_score": round(det_score, 6),
        "crop_shape": list(crop.shape),
        "output_shape": list(resized.shape),
    })
    return record


def select_class_frames(
    class_name: str,
    class_dir: Path,
    target: int,
    output_dir: Path,
    originals_backup_dir: Path,
    detector: Any,
    seed: int,
    det_score_min: float,
    overwrite: bool,
) -> List[Dict[str, Any]]:
    """为单个攻击类别选满 target 张有效帧并落盘，返回选中记录。"""
    prefix = CLASS_PREFIXES[class_name]
    candidates = build_candidate_order(discover_frames(class_dir), seed)
    selected: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []
    for source in candidates:
        if len(selected) >= target:
            break
        record = process_frame(
            source, prefix, output_dir, originals_backup_dir, detector, det_score_min, overwrite
        )
        is_selected = bool(record.pop("selected", False))
        if is_selected:
            selected.append(record)
        else:
            rejected.append(record)
        state = "ok" if is_selected else "skip"
        print("[spoof] {cls} {done}/{target} {state} {name} {detail}".format(
            cls=class_name, done=len(selected), target=target, state=state, name=source.name,
            detail=record.get("reason", "det={}".format(record.get("det_score"))),
        ), flush=True)
    if len(selected) < target:
        raise RuntimeError(
            f"{class_name} 有效帧不足: 需要 {target}，仅得到 {len(selected)}（拒绝 {len(rejected)} 张）"
        )
    return selected


def main() -> None:
    """命令行入口：抽取 anti-spoof 攻击图 → 128×128 RGB spoof 校准集 + 原图备份。"""
    parser = argparse.ArgumentParser(description="anti-spoof 攻击图 → facenox 128×128 RGB spoof 校准集")
    parser.add_argument("--source-root", default=str(config.ATTACK_SOURCE_ROOT))
    parser.add_argument("--output-dir", default=str(config.CALIBRATION_DIR))
    parser.add_argument("--originals-backup-dir", default=str(config.CALIBRATION_ORIGINALS_DIR))
    parser.add_argument("--seed", type=int, default=config.ATTACK_SAMPLE_SEED)
    parser.add_argument("--det-score-min", type=float, default=config.ATTACK_DET_SCORE_MIN)
    parser.add_argument("--overwrite", action="store_true", help="忽略幂等跳过，重新生成")
    parser.add_argument("--report", default=str(config.OVM_OUTPUT_DIR / "calibration_spoof_prepare.json"))
    args = parser.parse_args()

    source_root = Path(args.source_root)
    output_dir = Path(args.output_dir)
    originals_backup_dir = Path(args.originals_backup_dir)
    detector = load_detector()
    records: List[Dict[str, Any]] = []
    class_counts: Dict[str, int] = {}
    for class_name, target in config.ATTACK_CLASS_TARGETS.items():
        selected = select_class_frames(
            class_name, source_root / class_name, target, output_dir,
            originals_backup_dir, detector, args.seed, args.det_score_min, args.overwrite,
        )
        class_counts[class_name] = len(selected)
        records.extend(selected)

    summary = {
        "source_root": str(source_root),
        "output_dir": str(output_dir),
        "originals_backup_dir": str(originals_backup_dir),
        "seed": args.seed,
        "det_score_min": args.det_score_min,
        "bbox_source": "yunet",
        "expansion": config.CROP_EXPANSION,
        "input_size": config.MODEL_IMG_SIZE,
        "channel_order": "RGB",
        "class_targets": dict(config.ATTACK_CLASS_TARGETS),
        "class_counts": class_counts,
        "total": len(records),
        "processed": sum(1 for r in records if not r["skipped"]),
        "skipped": sum(1 for r in records if r["skipped"]),
        "risk_note": "攻击图来自 anti-spoof 手机可见光 RGB 数据，与 live 校准图（座舱 NIR 灰度）域不同",
        "records": records,
    }
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[spoof] summary: {} total={} processed={} skipped={} -> {}".format(
        class_counts, summary["total"], summary["processed"], summary["skipped"], report_path
    ))


if __name__ == "__main__":
    main()
