"""按 facenox 源码契约，从 uniface 同一批座舱原始图生成 128×128 RGB 校准集（live-only）。

口径（与推理一致）:
    - 样本清单：``uniface/calibration`` 下的 200 个文件名（uniface 已按 80×80 覆盖写回的同名图）；
    - 原图输入：``uniface/calibration_originals/<同名原图>``（1600×1300 座舱图，只读）；
    - 每张原图：YuNet 检测人脸（多脸取 det_score 最高）→ bbox 1.5 倍外扩、
      以长边补成正方形、越界 ``BORDER_REFLECT_101`` → letterbox 128×128（补边反射）；
    - 输出：``calibration/live/<stem>.png``（128×128 RGB PNG）。

风险提示（必须保留）:
    - 该批 200 张原始座舱图全部为 live，无 attack/spoof；校准集为 live-only、
      无 attack、未混合，量化激活范围未覆盖 spoof 类。

只读保证：uniface 下文件只读取、不写入；原图按字节原样复制一份到工作区
``calibration_originals/live/``（与裁剪图一一对应，已存在则跳过，幂等）。
幂等：目标已是 128×128×3 时跳过，``--overwrite`` 才重新覆盖。

用法::

    python scripts_liveness\\prepare_calibration.py
    python scripts_liveness\\prepare_calibration.py --overwrite
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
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
LIVE_LABEL = "live"


def discover_sample_files(sample_dir: Path) -> List[Path]:
    """列出 uniface 校准样本清单中的文件名（只读，不读取图像内容）。"""
    if not sample_dir.is_dir():
        raise FileNotFoundError(f"样本清单目录不存在: {sample_dir}")
    samples = sorted(
        p for p in sample_dir.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    if not samples:
        raise FileNotFoundError(f"样本清单目录没有图片: {sample_dir}")
    return samples


def resolve_original(sample_name: str, originals_dir: Path) -> Path:
    """按样本文件名在 uniface/calibration_originals 下定位同名原图。"""
    original = originals_dir / sample_name
    if not original.is_file():
        raise FileNotFoundError(f"缺少同名原图: {original}")
    return original


def backup_original(source: Path, destination: Path) -> Path:
    """把原图按字节原样复制到工作区备份目录（已存在则跳过，幂等）。"""
    if not destination.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(str(source), str(destination))
    return destination


def is_already_128_rgb(path: Path) -> bool:
    """判断目标文件是否已是 128×128×3 的图片（幂等跳过依据）。"""
    if not path.is_file():
        return False
    image = cv2.imread(str(path))
    return image is not None and image.shape == (config.MODEL_IMG_SIZE, config.MODEL_IMG_SIZE, 3)


def load_detector() -> Any:
    """加载现有 YuNet 检测器（只用于取原图人脸 bbox）。"""
    sys.path.insert(0, config.SWIN_FACE_DIR)
    from edge_faceid_db.yunet_face import YunetOnnxDetector  # 延迟导入

    if not config.YUNET_ONNX.is_file():
        raise FileNotFoundError(f"YuNet ONNX 不存在: {config.YUNET_ONNX}")
    return YunetOnnxDetector(str(config.YUNET_ONNX))


def process_image(
    sample_path: Path,
    originals_dir: Path,
    output_dir: Path,
    originals_backup_dir: Path,
    detector: Any,
    overwrite: bool,
) -> Dict[str, Any]:
    """单张样本：同名原图 → 备份原图 → YuNet bbox → 1.5 倍反射裁剪 → letterbox 128 RGB。"""
    destination = output_dir / LIVE_LABEL / f"{sample_path.stem}.png"
    record: Dict[str, Any] = {
        "label": LIVE_LABEL,
        "sample": str(sample_path),
        "destination": str(destination),
    }
    # 原图备份独立于裁剪图幂等：即使裁剪图已存在，也补齐工作区缺失的原图
    original_path = resolve_original(sample_path.name, originals_dir)
    backup_path = backup_original(original_path, originals_backup_dir / LIVE_LABEL / sample_path.name)
    record.update({"original": str(original_path), "backup": str(backup_path)})
    if not overwrite and is_already_128_rgb(destination):
        record.update({"skipped": True, "failed": False, "reason": "目标已是 128×128×3，跳过（幂等）"})
        return record

    image_bgr = cv2.imread(str(original_path))
    if image_bgr is None:
        raise ValueError(f"无法读取原图: {original_path}")
    height, width = image_bgr.shape[:2]
    record["original_shape"] = [height, width, image_bgr.shape[2]]

    faces = detector.detect(image_bgr)
    if not faces:
        record.update({"skipped": False, "failed": True, "reason": "YuNet 未检测到人脸"})
        return record
    face = max(faces, key=lambda item: float(item.det_score))
    bbox = [float(v) for v in face.bbox[:4]]
    crop = crop_face_rgb(image_bgr, bbox, config.CROP_EXPANSION)
    resized = letterbox_rgb(crop, config.MODEL_IMG_SIZE)
    if resized.shape != (config.MODEL_IMG_SIZE, config.MODEL_IMG_SIZE, 3):
        raise ValueError(f"预处理输出形状异常: {original_path} -> {resized.shape}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    # OpenCV 写图按 BGR 编码，这里转回 BGR 保存 RGB 像素内容
    if not cv2.imwrite(str(destination), cv2.cvtColor(resized, cv2.COLOR_RGB2BGR)):
        raise OSError(f"写入校准图失败: {destination}")
    record.update({
        "skipped": False,
        "failed": False,
        "faces_detected": len(faces),
        "selected_bbox_xyxy": [round(v, 3) for v in bbox],
        "det_score": round(float(face.det_score), 6),
        "crop_shape": list(crop.shape),
        "output_shape": list(resized.shape),
    })
    return record


def main() -> None:
    """命令行入口：uniface 同一批座舱原图 → facenox 128×128 RGB 校准集并输出记录 JSON。"""
    parser = argparse.ArgumentParser(
        description="uniface 同一批座舱原图 → facenox 128×128 RGB 校准集（YuNet 1.5 倍裁剪）"
    )
    parser.add_argument("--sample-dir", default=str(config.CALIBRATION_SAMPLE_DIR))
    parser.add_argument("--originals-dir", default=str(config.CALIBRATION_RAW_ORIGINALS_DIR))
    parser.add_argument("--output-dir", default=str(config.CALIBRATION_DIR))
    parser.add_argument("--originals-backup-dir", default=str(config.CALIBRATION_ORIGINALS_DIR),
                        help="原图备份目录（与裁剪图同结构的 live/ 子目录）")
    parser.add_argument("--overwrite", action="store_true", help="忽略幂等跳过，重新生成")
    parser.add_argument("--report", default=str(config.OVM_OUTPUT_DIR / "calibration_prepare.json"))
    args = parser.parse_args()

    sample_files = discover_sample_files(Path(args.sample_dir))
    detector = load_detector()
    records: List[Dict[str, Any]] = []
    for index, sample in enumerate(sample_files, 1):
        record = process_image(
            sample, Path(args.originals_dir), Path(args.output_dir),
            Path(args.originals_backup_dir), detector, args.overwrite
        )
        records.append(record)
        detail = record.get("reason") or "bbox={} det={} output={}".format(
            record.get("selected_bbox_xyxy"), record.get("det_score"), record.get("output_shape")
        )
        print("[prepare] {}/{} {name}: skipped={skipped} failed={failed} {detail}".format(
            index, len(sample_files), name=sample.name, skipped=record["skipped"],
            failed=record["failed"], detail=detail,
        ), flush=True)

    processed = sum(1 for r in records if not r["skipped"] and not r["failed"])
    skipped = sum(1 for r in records if r["skipped"])
    failed = sum(1 for r in records if r["failed"])
    summary = {
        "sample_dir": str(args.sample_dir),
        "originals_dir": str(args.originals_dir),
        "originals_backup_dir": str(args.originals_backup_dir),
        "output_dir": str(args.output_dir),
        "bbox_source": "yunet",
        "expansion": config.CROP_EXPANSION,
        "input_size": config.MODEL_IMG_SIZE,
        "channel_order": "RGB",
        "class_counts": {LIVE_LABEL: processed + skipped, "spoof": 0},
        "total": len(records),
        "processed": processed,
        "skipped": skipped,
        "failed": failed,
        "live_only": True,
        "attack_samples": 0,
        "risk_note": "仅 live、无 attack、未混合：该批 200 张原始座舱图全部为 live，量化激活范围未覆盖 spoof 类",
        "records": records,
    }
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[prepare] summary: {} total={} processed={} skipped={} failed={} -> {}".format(
        summary["class_counts"], summary["total"], processed, skipped, failed, report_path
    ))
    if failed:
        print("[prepare] WARNING: 存在 {} 张未生成（YuNet 未检测到人脸），见记录 JSON".format(failed))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
