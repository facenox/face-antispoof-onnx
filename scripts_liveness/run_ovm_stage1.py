"""facenox MiniFASNetV2-SE 阶段一 ONNX -> xNPU OVM 流水线。

固定顺序::

    npuc.arch('xNPU')
      -> npuc.frontend.from_onnx(config.MODEL_PATH)     # 先验证 SE/GlobalAveragePool/Mul 支持
      -> npuc.graphopt(graph, params)
      -> npuc.get_ovm_hdl(graph, params, INPUT_SHAPE, qfops_fn=..., qfnodes_fn=...)
      -> npuc.calib.run(handler, n, {"func": calib_callback})
      -> npuc.resolve_q(handler)
      -> npuc.export_qfnodes(handler, qfnodes_path)
      -> [检查 qfnodes；按 config.PATCH_TARGETS 做规则一致的最小修补（就地写回）]
      -> npuc.get_ovm_hdl(..., qfnodes_path) -> npuc.resolve_q(handler)
      -> [临时导出 resolved qfnodes 校验修补保留，再覆盖写回唯一 qfnodes_path]
      -> npuc.ovm.gen(ovm_path, handler, compression=False)
      -> npuc.ovm.sim(...)   # 冒烟：输出形状/通道对齐 + 与 ONNX 同输入对比
      -> npuc.ovm.ppa(...)   # PPA 估算
      -> （可选）npuc.ovm.cgen(...)

输入口径：校准回调返回 float32 RGB 0~255 NCHW [1,3,128,128]（/255 已折入首层卷积）；
模拟器输入 uint8 RGB NCHW [1,3,128,128]，infer_type=InferType.RGB，不启用 RGB_STD。

用法::

    python scripts_liveness\\run_ovm_stage1.py --stages calibrate generate simulate ppa
    python scripts_liveness\\run_ovm_stage1.py --stages simulate ppa     # 复用已生成的 OVM
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import shutil
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import config_liveness as config  # noqa: E402
from liveness_postprocess import postprocess_liveness  # noqa: E402
from liveness_preprocess import (  # noqa: E402
    crop_face_rgb,
    letterbox_rgb,
    load_rgb_image,
    to_onnx_input_255,
    to_ovm_input,
)

VALID_STAGES = ("calibrate", "generate", "simulate", "ppa", "cgen")
HEADER_PATTERN = re.compile(r"^\[(\d+),([^\]]+)\]$")
RULE_BITS = 16


# ---------------------------------------------------------------------------
# 通用辅助
# ---------------------------------------------------------------------------

def discover_calibration_images(directory: Path) -> List[Path]:
    """递归列出校准目录下全部图片（live/spoof 子目录），按路径稳定排序。"""
    if not directory.is_dir():
        raise FileNotFoundError(f"校准目录不存在: {directory}")
    images = sorted(
        path for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}
    )
    if not images:
        raise FileNotFoundError(f"校准目录没有图片: {directory}")
    return images


def load_calibration_image(path: Path) -> np.ndarray:
    """读取 128×128 RGB 校准图，返回 float32 RGB 0~255 NCHW [1,3,128,128]。"""
    image_rgb = load_rgb_image(str(path))
    if image_rgb is None:
        raise ValueError(f"无法读取校准图: {path}")
    if image_rgb.shape != (config.MODEL_IMG_SIZE, config.MODEL_IMG_SIZE, 3) or image_rgb.dtype != np.uint8:
        raise ValueError(
            f"校准图必须是 128×128×3 uint8 RGB，实际 {path}: {image_rgb.shape} {image_rgb.dtype}"
        )
    return to_onnx_input_255(image_rgb)


def count_calibration_classes(images: List[Path], root: Path) -> Dict[str, int]:
    """统计校准集按 live/spoof 子目录的分布（用于风险记录）。"""
    counts = Counter()
    for image in images:
        try:
            relative = image.relative_to(root)
            counts[relative.parts[0] if len(relative.parts) > 1 else "root"] += 1
        except ValueError:
            counts["external"] += 1
    return dict(sorted(counts.items()))


def setup_logging() -> None:
    """日志同时写入控制台与模型原生目录下的 .compile.log（UTF-8）。"""
    config.OVM_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    config.MODEL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(str(config.LOG_PATH), mode="w", encoding="utf-8"),
        ],
        force=True,
    )


def md5_file(path: Path) -> str:
    """计算文件 MD5。"""
    digest = hashlib.md5()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# qfnodes 解析、检查与最小修补
# ---------------------------------------------------------------------------

def parse_qfnodes(path: Path) -> List[Dict[str, Any]]:
    """把 qfnodes 文本解析为层块列表：{id, op, attrs, comments}。"""
    layers: List[Dict[str, Any]] = []
    current: Optional[Dict[str, Any]] = None
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        match = HEADER_PATTERN.match(line)
        if match:
            current = {"id": int(match.group(1)), "op": match.group(2), "attrs": {}, "comments": []}
            layers.append(current)
            continue
        if line.startswith("#"):
            if current is not None:
                current["comments"].append(line)
            continue
        if current is not None and ":" in line:
            key, value = line.split(":", 1)
            current["attrs"][key.strip()] = value.strip()
    return layers


def parse_q_value(value: str) -> Optional[Dict[str, Any]]:
    """解析 ``q,16,m,n`` 或 ``uq,8,m,n``；非法返回 None。"""
    parts = [item.strip() for item in value.split(",")]
    if len(parts) != 4 or parts[0] not in ("q", "uq"):
        return None
    try:
        bits, m, n = int(parts[1]), int(parts[2]), int(parts[3])
    except ValueError:
        return None
    return {"kind": parts[0], "bits": bits, "m": m, "n": n, "text": value}


def _find_layer_block(lines: List[str], layer_id: int, op: str) -> Tuple[int, int]:
    """在 qfnodes 行列表中找到 [layer_id,op] 块的起止行号。"""
    header = f"[{layer_id},{op}]"
    for start, line in enumerate(lines):
        if line.strip() == header:
            end = start + 1
            while end < len(lines) and not lines[end].startswith("["):
                end += 1
            return start, end
    raise ValueError(f"qfnodes 中找不到层 {header}；网络结构可能已变化，请重新确认补丁层号")


def _get_layer_attr(lines: List[str], start: int, end: int, key: str) -> str:
    """读取层块内某个量化属性值；不存在时报错。"""
    for index in range(start + 1, end):
        if ":" in lines[index] and lines[index].split(":", 1)[0].strip() == key:
            return lines[index].split(":", 1)[1].strip()
    raise ValueError(f"层块缺少属性 {key}: {lines[start]!r}")


def _set_layer_attr(lines: List[str], start: int, end: int, key: str, value: str) -> bool:
    """原地改写层块内某个属性；属性不存在返回 False。"""
    for index in range(start + 1, end):
        if ":" in lines[index] and lines[index].split(":", 1)[0].strip() == key:
            lines[index] = f"{key}: {value}"
            return True
    return False


def summarize_qfnodes(path: Path) -> Dict[str, Any]:
    """检查导出 qfnodes：算子统计、末层量化配置与疑似过窄的 co/cb 层。"""
    layers = parse_qfnodes(path)
    if len(layers) < 2:
        raise ValueError(f"qfnodes 解析失败（未发现有效层块）: {path}")
    op_counts = Counter(layer["op"] for layer in layers)
    narrow_layers: List[Dict[str, Any]] = []
    conv_records: List[Dict[str, Any]] = []
    for layer in layers:
        quant = {key: parse_q_value(value) for key, value in layer["attrs"].items()}
        cw, co, cb = quant.get("cw"), quant.get("co"), quant.get("cb")
        if cw is None or co is None:
            continue
        inferred_in_n = 16 - cw["n"] + co["n"] if cw["bits"] == 16 and co["bits"] == 16 else None
        record = {
            "id": layer["id"], "op": layer["op"], "cw": cw["text"], "co": co["text"],
            "cb": cb["text"] if cb else None, "inferred_in_n": inferred_in_n,
            "comments": layer["comments"],
        }
        conv_records.append(record)
        if co["n"] >= 14 or (cb is not None and cb["n"] >= 14):
            narrow_layers.append(record)
    return {
        "qfnodes_path": str(path),
        "layer_count": len(layers),
        "op_counts": dict(sorted(op_counts.items())),
        "input_block": next((layer for layer in layers if layer["op"] == "INPUT"), None),
        "last_layers": layers[-12:],
        "quantized_layers": len(conv_records),
        "narrow_co_cb_layers": narrow_layers,
        "conv_records_tail": conv_records[-12:],
    }


def patch_output_layers(path: Path) -> List[Dict[str, Any]]:
    """对 config.PATCH_TARGETS 指定的输出层做最小量化修补，就地写回 qfnodes。

    规则：``in.n + cw.n - co.n = 16``。修补前由 cw.n/co.n 反推 ``in.n``；
    把过窄的 co 放宽到目标 n，并同步调整 cw.n；输出层可同时放宽 cb/cbo。
    """
    if not config.PATCH_TARGETS:
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    changes: List[Dict[str, Any]] = []
    for layer_id in sorted(config.PATCH_TARGETS):
        spec = config.PATCH_TARGETS[layer_id]
        start, end = _find_layer_block(lines, layer_id, spec["op"])
        cw_value = _get_layer_attr(lines, start, end, "cw")
        co_value = _get_layer_attr(lines, start, end, "co")
        cw = parse_q_value(cw_value)
        co = parse_q_value(co_value)
        if cw is None or co is None or cw["bits"] != RULE_BITS or co["bits"] != RULE_BITS:
            raise ValueError(f"层 {layer_id} 的 cw/co 量化格式无法解析: cw={cw_value!r} co={co_value!r}")
        input_n = RULE_BITS - cw["n"] + co["n"]
        if not 0 <= input_n <= RULE_BITS:
            raise ValueError(f"层 {layer_id} 反推出异常的 in.n={input_n}；qfnodes 与硬件规则不符")
        target_co_n = int(spec["target_co_n"])
        if co["n"] <= target_co_n:
            continue  # 量程已经足够宽（n 越小量程越大），无需修改
        new_cw_n = RULE_BITS - input_n + target_co_n
        if not 0 <= new_cw_n <= 2 * RULE_BITS:
            raise ValueError(f"层 {layer_id} 计算出的 cw.n={new_cw_n} 超出合理范围")
        new_co_value = f"q,{RULE_BITS},{RULE_BITS - target_co_n},{target_co_n}"
        new_cw_value = f"q,{RULE_BITS},{RULE_BITS - new_cw_n},{new_cw_n}"
        if input_n + new_cw_n - target_co_n != RULE_BITS:
            raise ValueError(f"层 {layer_id} 修补后不满足硬件规则 in.n + cw.n - co.n = 16")
        changed = ["cw", "co"]
        _set_layer_attr(lines, start, end, "cw", new_cw_value)
        _set_layer_attr(lines, start, end, "co", new_co_value)
        if spec.get("relax_bias"):
            for key in ("cb", "cbo"):
                if _set_layer_attr(lines, start, end, key, new_co_value):
                    changed.append(key)
        changes.append({
            "layer_id": layer_id, "op": spec["op"], "input_n": input_n,
            "cw_before": cw_value, "cw_after": new_cw_value,
            "co_before": co_value, "co_after": new_co_value,
            "changed_attrs": changed,
        })
    if changes:
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return changes


def verify_patch_preserved(patched: Path, resolved: Path) -> List[Dict[str, str]]:
    """二次 resolve_q 后导出 resolved qfnodes，确认修补字段仍在（否则报错）。"""
    patched_lines = patched.read_text(encoding="utf-8").splitlines()
    resolved_lines = resolved.read_text(encoding="utf-8").splitlines()
    checked: List[Dict[str, str]] = []
    for layer_id in sorted(config.PATCH_TARGETS):
        spec = config.PATCH_TARGETS[layer_id]
        p_start, p_end = _find_layer_block(patched_lines, layer_id, spec["op"])
        r_start, r_end = _find_layer_block(resolved_lines, layer_id, spec["op"])
        for key in ("cw", "co", "cb", "cbo"):
            try:
                p_value = _get_layer_attr(patched_lines, p_start, p_end, key)
            except ValueError:
                continue
            r_value = _get_layer_attr(resolved_lines, r_start, r_end, key)
            if p_value != r_value:
                raise ValueError(
                    f"二次 resolve_q 改回了层 {layer_id} 的 {key}: 修补值 {p_value} -> {r_value}"
                )
            checked.append({"layer_id": str(layer_id), "attr": key, "value": r_value})
    return checked


# ---------------------------------------------------------------------------
# 流水线
# ---------------------------------------------------------------------------

class Stage1Pipeline:
    """阶段一流水线：持有 NPUC 图句柄并在各阶段间传递。"""

    def __init__(self, images: List[Path], sim_image: Path) -> None:
        self.images = images
        self.sim_image = sim_image
        self.graph: Any = None
        self.params: Any = None
        self.handler: Any = None
        self.sim_result: Optional[List[np.ndarray]] = None
        self.patch_changes: List[Dict[str, Any]] = []

    def import_and_optimize(self) -> None:
        """npuc.arch -> frontend.from_onnx -> graphopt（SE 算子支持在此暴露）。"""
        import npuc

        if not config.MODEL_PATH.is_file():
            raise FileNotFoundError(f"合规 ONNX 不存在: {config.MODEL_PATH}")
        logging.info("Target architecture: %s", config.TARGET_ARCH)
        npuc.arch(config.TARGET_ARCH)
        logging.info("Importing ONNX: %s", config.MODEL_PATH)
        try:
            self.graph, self.params = npuc.frontend.from_onnx(str(config.MODEL_PATH))
            logging.info("Optimizing graph")
            self.graph, self.params = npuc.graphopt(self.graph, self.params)
        except Exception as error:
            logging.error("NPUC 前端/优化失败（可能不支持 SE/Mul/8x8 Conv 等算子）: %s: %s",
                          type(error).__name__, error)
            raise
        logging.info("frontend.from_onnx + graphopt OK")

    def _new_handler(self, qfnodes_path: Path) -> None:
        """为当前优化图创建带量化规则的 OVM 句柄。"""
        import npuc

        logging.info("get_ovm_hdl: input_shape=%s qfops=%s qfnodes=%s",
                     config.INPUT_SHAPE, config.INITIAL_QFOPS_PATH.name, qfnodes_path.name)
        self.handler = npuc.get_ovm_hdl(
            self.graph,
            self.params,
            config.INPUT_SHAPE,
            qfops_fn=str(config.INITIAL_QFOPS_PATH),
            qfnodes_fn=str(qfnodes_path),
        )

    def calibrate(self) -> None:
        """用校准图收集激活范围、resolve_q、导出 qfnodes、检查并做最小修补。"""
        import npuc

        logging.info("Calibrating with %d images from %s", len(self.images), config.CALIBRATION_DIR)
        self._new_handler(config.INPUT_QFNODES_PATH)

        def calibration_callback(index: int) -> np.ndarray:
            # 校准输入为 float32 RGB 0~255 NCHW [1,3,128,128]（/255 已折入首层卷积）
            return load_calibration_image(self.images[index])

        self.handler = npuc.calib.run(self.handler, len(self.images), {"func": calibration_callback})
        self.handler = npuc.resolve_q(self.handler)
        config.MODEL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        npuc.export_qfnodes(self.handler, str(config.QFNODES_PATH))
        logging.info("Wrote calibrated qfnodes: %s", config.QFNODES_PATH)

        summary = summarize_qfnodes(config.QFNODES_PATH)
        logging.info("qfnodes layers=%d ops=%s", summary["layer_count"], summary["op_counts"])
        logging.info("narrow co/cb layers (n>=14): %d", len(summary["narrow_co_cb_layers"]))
        for record in summary["narrow_co_cb_layers"]:
            logging.warning("  narrow layer [%s,%s] cw=%s co=%s cb=%s",
                            record["id"], record["op"], record["cw"], record["co"], record["cb"])

        self.patch_changes = patch_output_layers(config.QFNODES_PATH)
        summary["patch_changes"] = self.patch_changes
        if self.patch_changes:
            logging.info("Applied %d in-place minimal patch(es) -> %s",
                         len(self.patch_changes), config.QFNODES_PATH)
            for change in self.patch_changes:
                logging.info("  layer [%s,%s]: cw %s -> %s; co %s -> %s; changed=%s",
                             change["layer_id"], change["op"], change["cw_before"], change["cw_after"],
                             change["co_before"], change["co_after"], change["changed_attrs"])
        else:
            logging.info("No patch applied (PATCH_TARGETS empty or ranges wide enough)")

        summary_path = config.OVM_OUTPUT_DIR / "ovm_stage1_qfnodes.json"
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        logging.info("qfnodes summary -> %s", summary_path)

    def _current_patch_changes(self) -> List[Dict[str, Any]]:
        """返回校准阶段记录的修补列表（支持单独运行 generate 时从 JSON 读取）。"""
        if self.patch_changes:
            return self.patch_changes
        summary_path = config.OVM_OUTPUT_DIR / "ovm_stage1_qfnodes.json"
        if not summary_path.is_file():
            return []
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return []
        return summary.get("patch_changes", [])

    def generate(self) -> None:
        """加载唯一 qfnodes、二次 resolve_q、校验修补保留，并生成 OVM 与 md5。"""
        import npuc

        qfnodes_path = config.QFNODES_PATH
        if not qfnodes_path.is_file():
            raise FileNotFoundError(f"缺少 qfnodes: {qfnodes_path}；请先运行 calibrate 阶段")
        logging.info("Generating OVM using qfnodes: %s", qfnodes_path)
        self._new_handler(qfnodes_path)
        self.handler = npuc.resolve_q(self.handler)

        patch_changes = self._current_patch_changes()
        with tempfile.TemporaryDirectory(prefix="facenox_ovm_") as temp_dir:
            resolved_path = Path(temp_dir) / qfnodes_path.name
            npuc.export_qfnodes(self.handler, str(resolved_path))
            if patch_changes:
                checked = verify_patch_preserved(qfnodes_path, resolved_path)
                logging.info("Patch preserved after 2nd resolve_q: %d attrs verified", len(checked))
            else:
                logging.info("No patch present; resolved qfnodes will overwrite working qfnodes")
            shutil.copyfile(str(resolved_path), str(qfnodes_path))
        logging.info("Final qfnodes saved: %s", qfnodes_path)

        config.OVM_PATH.parent.mkdir(parents=True, exist_ok=True)
        npuc.ovm.gen(str(config.OVM_PATH), self.handler, compression=False)
        logging.info("Wrote OVM: %s (%d bytes)", config.OVM_PATH, config.OVM_PATH.stat().st_size)
        ovm_md5 = md5_file(config.OVM_PATH)
        qfnodes_md5 = md5_file(qfnodes_path)
        config.MD5_PATH.write_text(
            f"{ovm_md5}  {config.OVM_PATH.name}\n{qfnodes_md5}  {qfnodes_path.name}\n",
            encoding="utf-8",
        )
        summary = {
            "qfnodes_path": str(qfnodes_path),
            "qfnodes_md5": qfnodes_md5,
            "ovm_path": str(config.OVM_PATH),
            "ovm_size_bytes": config.OVM_PATH.stat().st_size,
            "ovm_md5": ovm_md5,
            "patch_applied": bool(patch_changes),
            "patch_changes": patch_changes,
        }
        (config.OVM_OUTPUT_DIR / "ovm_stage1_generate.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def _build_simulator_input(self) -> Dict[str, np.ndarray]:
        """用现有 YuNet 检测原图中的脸，生成与推理一致的 128×128 RGB 裁剪输入。"""
        sys.path.insert(0, config.SWIN_FACE_DIR)
        from edge_faceid_db.yunet_face import YunetOnnxDetector

        image = cv2.imread(str(self.sim_image))
        if image is None:
            raise FileNotFoundError(f"模拟器图片读取失败: {self.sim_image}")
        detector = YunetOnnxDetector(str(config.YUNET_ONNX))
        faces = detector.detect(image)
        if faces:
            face = max(faces, key=lambda item: float(item.det_score))
            crop = letterbox_rgb(crop_face_rgb(image, face.bbox, config.CROP_EXPANSION), config.MODEL_IMG_SIZE)
            logging.info("sim image=%s bbox=%s det_score=%.4f",
                         self.sim_image.name, [round(float(v), 2) for v in face.bbox],
                         float(face.det_score))
        else:
            # 冒烟兜底：若自带图片未检出人脸，改用第一张校准图（已是 128×128 RGB）
            logging.warning("模拟器图片未检测到人脸，改用校准图: %s", self.images[0])
            crop = load_rgb_image(str(self.images[0]))
            if crop is None:
                raise RuntimeError(f"模拟器输入构建失败: {self.sim_image}")
        return {
            "ovm": to_ovm_input(crop),           # uint8 RGB [1,3,128,128]
            "onnx": to_onnx_input_255(crop),     # float32 RGB 0~255 [1,3,128,128]
        }

    def simulate(self) -> None:
        """npuc.ovm.sim 冒烟：输出形状/通道对齐 + 与 ONNX 同输入对比。"""
        import npuc
        import onnxruntime as ort

        if not config.OVM_PATH.is_file():
            raise FileNotFoundError(f"缺少 OVM: {config.OVM_PATH}；请先运行 generate 阶段")
        blobs = self._build_simulator_input()
        self.sim_result = None

        def simulator_callback(index: int, _yuv_helper: object) -> np.ndarray:
            if index != 0:
                raise IndexError("模拟器冒烟只喂 1 帧")
            return blobs["ovm"]

        def output_callback(index: int, _tids: object, ofms: List[np.ndarray]) -> None:
            self.sim_result = [np.array(item) for item in ofms]
            logging.info("Simulator output count: %d", len(ofms))
            for output_index, output in enumerate(ofms):
                logging.info("Simulator output %d shape: %s", output_index, np.shape(output))

        npuc.ovm.sim(
            str(config.OVM_PATH),
            0,
            config.INPUT_SIZE,
            config.INPUT_SIZE,
            3,
            config.IFM_QLEN,
            1,
            {"func": simulator_callback},
            {"func": output_callback},
            infer_type=npuc.ovm.InferType.RGB,
        )
        if not self.sim_result:
            raise RuntimeError("npuc.ovm.sim 未返回输出")
        session = ort.InferenceSession(str(config.MODEL_PATH), providers=["CPUExecutionProvider"])
        onnx_logits = session.run(None, {session.get_inputs()[0].name: blobs["onnx"]})[0]
        self._record_sim_comparison(onnx_logits)

    def _record_sim_comparison(self, onnx_logits: np.ndarray) -> None:
        """记录 sim 输出形状、通道对齐、前 2 通道 logits 与 ONNX 同输入差异。"""
        ovm_raw = np.asarray(self.sim_result[0], dtype=np.float32).reshape(-1)
        if ovm_raw.size < 2:
            raise RuntimeError(f"OVM 输出通道不足 2: size={ovm_raw.size}")
        ovm_logits = ovm_raw[:2]
        onnx_flat = np.asarray(onnx_logits, dtype=np.float32).reshape(-1)[:2]
        diff = np.abs(ovm_logits - onnx_flat)
        ovm_post = postprocess_liveness(ovm_raw)
        onnx_post = postprocess_liveness(onnx_flat)
        extra = ovm_raw[2:]
        record = {
            "ovm_output_count": len(self.sim_result),
            "ovm_output_shapes": [list(np.shape(item)) for item in self.sim_result],
            "ovm_first_output_channels": int(ovm_raw.size),
            "channel_alignment": "恰好 2 通道，直接使用" if ovm_raw.size == 2
            else f"对齐为 {ovm_raw.size} 通道，取前 2 通道",
            "extra_channels_after_2": extra.tolist(),
            "ovm_logits_first2": ovm_logits.tolist(),
            "onnx_logits_first2": onnx_flat.tolist(),
            "max_abs_logit_diff_first2": float(diff.max()),
            "argmax_ovm": int(ovm_post["class_id"]),
            "argmax_onnx": int(onnx_post["class_id"]),
            "postprocess_ovm": ovm_post,
            "postprocess_onnx": onnx_post,
        }
        path = config.OVM_OUTPUT_DIR / "ovm_stage1_sim.json"
        path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        logging.info("OVM postprocess: %s", json.dumps({k: ovm_post[k] for k in
                     ("logits", "probs", "logit_diff", "class_id", "class_name", "p_real", "p_attack", "is_real")},
                     ensure_ascii=False))
        logging.info("ONNX postprocess: %s", json.dumps({k: onnx_post[k] for k in
                     ("logits", "probs", "logit_diff", "class_id", "class_name", "p_real", "p_attack", "is_real")},
                     ensure_ascii=False))
        logging.info("OVM vs ONNX first-2 logits max abs diff: %.6f (argmax %d vs %d)",
                     record["max_abs_logit_diff_first2"], record["argmax_ovm"], record["argmax_onnx"])
        logging.info("sim comparison -> %s", path)

    def estimate_ppa(self) -> None:
        """估算 OVM 的功耗、性能和面积相关指标，并保存 JSON。"""
        import npuc

        if not config.OVM_PATH.is_file():
            raise FileNotFoundError(f"缺少 OVM: {config.OVM_PATH}；请先运行 generate 阶段")
        ppa = npuc.ovm.ppa(
            str(config.OVM_PATH),
            0,
            config.INPUT_SIZE,
            config.INPUT_SIZE,
            3,
            config.IFM_QLEN,
            config.IFM_SIGNED,
        )
        total_time = ppa.time_frame + ppa.sw_overheads
        non_hw = ppa.km_sw + ppa.km_simd + ppa.km_swfb
        logging.info("================ PPA information ================")
        logging.info("NPU processing time = %.6f s per inference", ppa.time_frame)
        logging.info("SW overheads        = %.6f s per inference", ppa.sw_overheads)
        logging.info("Total time          = %.6f s per inference", total_time)
        logging.info("Frame rate          = %.3f FPS", 1.0 / total_time)
        logging.info("NPU total OP        = %.3f GOPs per inference", ppa.ops_frame)
        logging.info("NPU DDR bandwidth   = %.3f MB per inference", ppa.bandwidth_frame)
        logging.info("NPU average power   = %.3f mW at 1 FPS (indicative only)", ppa.power_frame)
        logging.info("Nodes in graph      = %d", ppa.nodes_count)
        logging.info("Pre-process node    = %s", "Y" if ppa.pre_node else "N")
        logging.info("Post-process node   = %s", "Y" if ppa.post_node else "N")
        logging.info("HW nodes            = %d", ppa.km_hw)
        logging.info("SW+HW nodes         = %d", ppa.km_sw)
        logging.info("SIMD nodes          = %d", ppa.km_simd)
        logging.info("SWFB nodes          = %d", ppa.km_swfb)
        if non_hw:
            logging.warning("PPA contains %d non-HW nodes; board-side total latency may exceed estimate.", non_hw)
        record = {
            "time_frame_s": float(ppa.time_frame),
            "sw_overheads_s": float(ppa.sw_overheads),
            "total_time_s": float(total_time),
            "fps": float(1.0 / total_time),
            "ops_frame_gops": float(ppa.ops_frame),
            "bandwidth_frame_mb": float(ppa.bandwidth_frame),
            "power_frame_mw": float(ppa.power_frame),
            "nodes_count": int(ppa.nodes_count),
            "pre_node": bool(ppa.pre_node),
            "post_node": bool(ppa.post_node),
            "km_hw": int(ppa.km_hw),
            "km_sw": int(ppa.km_sw),
            "km_simd": int(ppa.km_simd),
            "km_swfb": int(ppa.km_swfb),
        }
        (config.OVM_OUTPUT_DIR / "ovm_stage1_ppa.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def generate_c_template(self) -> None:
        """可选：生成 C 模板。"""
        import npuc

        if not config.OVM_PATH.is_file():
            raise FileNotFoundError(f"缺少 OVM: {config.OVM_PATH}")
        c_path = npuc.ovm.cgen(
            str(config.OVM_PATH), 0, config.INPUT_SIZE, config.INPUT_SIZE, 3,
            config.IFM_QLEN, str(config.C_TEMPLATE_PATH), infer_type=npuc.ovm.InferType.RGB,
        )
        logging.info("Wrote C simulator template: %s", c_path)


def parse_args() -> argparse.Namespace:
    """解析阶段选择与校准集覆盖参数。"""
    parser = argparse.ArgumentParser(description="facenox MiniFASNetV2-SE 阶段一 ONNX -> xNPU OVM")
    parser.add_argument("--stages", nargs="+", choices=VALID_STAGES, default=list(VALID_STAGES[:5]),
                        help="要执行的阶段；ONNX 导入与 graphopt 总是先执行")
    parser.add_argument("--calibration-limit", type=int, default=None,
                        help="仅使用排序后的前 N 张校准图（调试用）")
    parser.add_argument("--calibration-dir", default=None,
                        help="覆盖 config.CALIBRATION_DIR 的校准图目录")
    parser.add_argument("--sim-image", default=None,
                        help="覆盖 config.SIMULATOR_IMAGE 的模拟器冒烟图片")
    return parser.parse_args()


def main() -> None:
    """命令行入口。"""
    args = parse_args()
    setup_logging()
    calibration_dir = Path(args.calibration_dir) if args.calibration_dir else config.CALIBRATION_DIR
    sim_image = Path(args.sim_image) if args.sim_image else config.SIMULATOR_IMAGE

    images: List[Path] = []
    if "calibrate" in args.stages:
        images = discover_calibration_images(calibration_dir)
        if args.calibration_limit is not None:
            if args.calibration_limit <= 0:
                raise ValueError("--calibration-limit 必须大于 0")
            images = images[:args.calibration_limit]
        logging.info("Calibration images: %d (from %s) classes=%s",
                     len(images), calibration_dir, count_calibration_classes(images, calibration_dir))

    pipeline = Stage1Pipeline(images, sim_image)
    pipeline.import_and_optimize()
    if "calibrate" in args.stages:
        pipeline.calibrate()
    if "generate" in args.stages:
        pipeline.generate()
    if "simulate" in args.stages:
        pipeline.simulate()
    if "ppa" in args.stages:
        pipeline.estimate_ppa()
    if "cgen" in args.stages:
        pipeline.generate_c_template()
    logging.info("Stage1 pipeline finished: stages=%s", args.stages)


if __name__ == "__main__":
    main()
