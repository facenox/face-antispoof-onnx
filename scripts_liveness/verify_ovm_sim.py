"""用多张校准图验证 OVM 模拟器输出：通道对齐 + 与 ONNX 同输入逐张对比。

用法::

    python scripts_liveness\\verify_ovm_sim.py --per-class 5
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import config_liveness as config  # noqa: E402
from liveness_postprocess import postprocess_liveness  # noqa: E402
from liveness_preprocess import load_rgb_image, to_onnx_input_255, to_ovm_input  # noqa: E402


def collect_images(per_class: int) -> List[Path]:
    """从存在的类别目录（live/spoof）各取前 N 张（已排序，可复现）。

    当前校准集为 live-only（只有 calibration/live），此时只取 live 的 N 张；
    若将来补充 calibration/spoof，则自动同时取两类。
    """
    images: List[Path] = []
    labels = [label for label in ("live", "spoof") if (config.CALIBRATION_DIR / label).is_dir()]
    if not labels:
        raise FileNotFoundError(f"缺少校准目录: {config.CALIBRATION_DIR}")
    for label in labels:
        class_images = sorted((config.CALIBRATION_DIR / label).glob("*.png"))[:per_class]
        if not class_images:
            raise FileNotFoundError(f"缺少校准图: {config.CALIBRATION_DIR / label}")
        images.extend(class_images)
    return images


def main() -> None:
    """模拟器批量一致性验证入口。"""
    import npuc
    import onnxruntime as ort

    parser = argparse.ArgumentParser(description="OVM 模拟器多图通道对齐与 ONNX 数值对比")
    parser.add_argument("--per-class", type=int, default=5, help="每个存在的类别目录取多少张，默认 5 张")
    parser.add_argument("--ovm", default=str(config.OVM_PATH))
    parser.add_argument("--onnx", default=str(config.MODEL_PATH))
    parser.add_argument("--output", default=str(config.OVM_OUTPUT_DIR / "ovm_stage1_sim_batch.json"))
    args = parser.parse_args()

    images = collect_images(args.per_class)
    crops = [load_rgb_image(str(path)) for path in images]
    if any(crop is None for crop in crops):
        raise RuntimeError("存在无法读取的校准图")
    ovm_blobs = [to_ovm_input(crop) for crop in crops]
    onnx_blobs = [to_onnx_input_255(crop) for crop in crops]

    # npuc.ovm.sim 依赖先设置目标架构（与 run_ovm_stage1 的 import_and_optimize 一致）
    npuc.arch(config.TARGET_ARCH)
    # npuc.ovm.sim 在本机多帧一次加载会报 cnn_load，逐帧调用单帧模拟（与 run_ovm_stage1 一致）
    sim_outputs: List[np.ndarray] = []
    for index, ovm_blob in enumerate(ovm_blobs):
        current: List[np.ndarray] = []

        def input_callback(frame_index: int, _yuv_helper: object, blob: np.ndarray = ovm_blob) -> np.ndarray:
            if frame_index != 0:
                raise IndexError("单帧模拟只喂 1 帧")
            return blob

        def output_callback(_frame_index: int, _tids: object, ofms: List[np.ndarray],
                            sink: List[np.ndarray] = current) -> None:
            sink.append(np.array(ofms[0]))

        npuc.ovm.sim(
            args.ovm,
            0,
            config.INPUT_SIZE,
            config.INPUT_SIZE,
            3,
            config.IFM_QLEN,
            1,
            {"func": input_callback},
            {"func": output_callback},
            infer_type=npuc.ovm.InferType.RGB,
        )
        if len(current) != 1:
            raise RuntimeError(f"第 {index} 帧模拟器未返回输出")
        sim_outputs.append(current[0])

    session = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    records: List[Dict[str, Any]] = []
    max_diff_all = 0.0
    argmax_match = 0
    channels_set = set()
    for path, ovm_raw_array, onnx_blob in zip(images, sim_outputs, onnx_blobs):
        ovm_flat = ovm_raw_array.astype(np.float32).reshape(-1)
        channels_set.add(int(ovm_flat.size))
        onnx_logits = session.run(None, {input_name: onnx_blob})[0].astype(np.float32).reshape(-1)[:2]
        ovm_logits = ovm_flat[:2]
        diff = np.abs(ovm_logits - onnx_logits)
        max_diff_all = max(max_diff_all, float(diff.max()))
        ovm_post = postprocess_liveness(ovm_flat)
        onnx_post = postprocess_liveness(onnx_logits)
        argmax_match += int(ovm_post["class_id"] == onnx_post["class_id"])
        records.append({
            "image": str(path),
            "label": path.parent.name,
            "ovm_shape": list(np.shape(ovm_raw_array)),
            "ovm_channels": int(ovm_flat.size),
            "ovm_logits": ovm_logits.tolist(),
            "onnx_logits": onnx_logits.tolist(),
            "max_abs_diff": float(diff.max()),
            "ovm_logit_diff": ovm_post["logit_diff"],
            "onnx_logit_diff": onnx_post["logit_diff"],
            "argmax_ovm": ovm_post["class_id"],
            "argmax_onnx": onnx_post["class_id"],
        })

    summary = {
        "ovm": args.ovm,
        "onnx": args.onnx,
        "frame_count": len(images),
        "output_shapes": sorted({str(record["ovm_shape"]) for record in records}),
        "channels_seen": sorted(channels_set),
        "channel_alignment": "恰好 2 通道，直接使用" if channels_set == {2}
        else f"对齐/异常通道数 {sorted(channels_set)}，按前 2 通道比较",
        "max_abs_logit_diff": max_diff_all,
        "argmax_match": f"{argmax_match}/{len(images)}",
        "records": records,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[sim-batch] frames={} shapes={} max_abs_diff={:.6f} argmax_match={}".format(
        summary["frame_count"], summary["output_shapes"], max_diff_all, summary["argmax_match"]))
    print(f"[sim-batch] json -> {args.output}")


if __name__ == "__main__":
    main()
