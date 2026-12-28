"""检查 MiniFASNetV2-SE ONNX 的元信息、算子统计、关键属性与 OVM 合规性。

用法::

    python scripts_liveness\\inspect_onnx.py models\\best\\98.20\\best_model.onnx
    python scripts_liveness\\inspect_onnx.py outputs\\onnx\\MiniFASNetV2SE_opset9_gemm_255fold.onnx \
        --md outputs\\stage_report\\x.md --json outputs\\onnx\\x.json

检查依据：uniface 的 inspect_onnx.py 与 OVM 0.8 算子白名单。
本脚本只读模型文件，不修改被检查的 ONNX。
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import onnx
from onnx import TensorProto, helper


# OVM 0.8 算子白名单（与 uniface/scripts/inspect_onnx.py 一致；PRelu 按 ONNX 名称写作 PRelu）
ALLOWED_OPS = {
    "Gemm", "Relu", "PRelu", "Sigmoid", "Add", "Flatten", "Concat",
    "BatchNormalization", "Softmax", "Upsample", "LpNormalization", "Reshape",
    "LeakyRelu", "Clip", "SpaceToDepth", "Conv", "MaxPool", "AveragePool",
    "Transpose", "Slice", "GlobalMaxPool", "GlobalAveragePool",
    "ConvTranspose", "Round", "Mul", "Pad",
}

COMPLIANT_OPSET = 9
COMPLIANT_INPUT_SHAPE = [1, 3, 128, 128]
COMPLIANT_OUTPUT_SHAPE = [1, 2]

# Gemm 合规要求：transA=0、transB=1、alpha=1.0、beta=1.0
GEMM_ALLOWED = {"alpha": 1.0, "beta": 1.0, "transA": 0, "transB": 1}


def _sha256_file(path: Path) -> str:
    """计算文件 SHA-256 十六进制字符串。"""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _dtype_name(elem_type: int) -> str:
    """把 ONNX TensorProto 元素类型枚举转为可读名称。"""
    try:
        return TensorProto.DataType.Name(elem_type)
    except ValueError:
        return f"UNKNOWN({elem_type})"


def _shape_of_value_info(value_info: onnx.ValueInfoProto) -> List[Any]:
    """提取 ValueInfo 的形状；未知维记为 None，符号维保留字符串。"""
    dims: List[Any] = []
    for dim in value_info.type.tensor_type.shape.dim:
        if dim.HasField("dim_value"):
            dims.append(int(dim.dim_value))
        elif dim.HasField("dim_param"):
            dims.append(str(dim.dim_param))
        else:
            dims.append(None)
    return dims


def _is_dynamic_shape(dims: Sequence[Any]) -> bool:
    """形状中是否包含动态维（非正整数）。"""
    return any(not isinstance(dim, int) or dim <= 0 for dim in dims)


def _attrs(node: onnx.NodeProto) -> Dict[str, Any]:
    """把节点属性转成字典。"""
    return {attr.name: helper.get_attribute_value(attr) for attr in node.attribute}


def _tensor_shapes(model: onnx.ModelProto) -> Dict[str, List[Any]]:
    """汇总 initializer 与 value_info 中已知的静态形状。"""
    shapes: Dict[str, List[Any]] = {
        init.name: list(init.dims) for init in model.graph.initializer
    }
    for value_info in list(model.graph.value_info) + list(model.graph.input) + list(model.graph.output):
        shape = _shape_of_value_info(value_info)
        if shape:
            shapes[value_info.name] = shape
    return shapes


def _collect_io(model: onnx.ModelProto, which: str) -> List[Dict[str, Any]]:
    """收集图输入或输出的名称、类型与形状。"""
    items = []
    for value_info in getattr(model.graph, which):
        tensor_type = value_info.type.tensor_type
        dims = _shape_of_value_info(value_info)
        items.append({
            "name": value_info.name,
            "dtype": _dtype_name(tensor_type.elem_type),
            "shape": dims,
            "dynamic": _is_dynamic_shape(dims),
        })
    return items


def _collect_conv_details(model: onnx.ModelProto, shapes: Dict[str, List[Any]]) -> List[Dict[str, Any]]:
    """记录每个 Conv 的核、group、步长、padding、膨胀与权重形状。"""
    details = []
    for node in model.graph.node:
        if node.op_type != "Conv":
            continue
        attrs = _attrs(node)
        details.append({
            "name": node.name,
            "kernel_shape": list(attrs.get("kernel_shape", [])),
            "group": int(attrs.get("group", 1)),
            "strides": list(attrs.get("strides", [1, 1])),
            "pads": list(attrs.get("pads", [0, 0, 0, 0])),
            "dilations": list(attrs.get("dilations", [1, 1])),
            "weight_shape": shapes.get(node.input[1]) if len(node.input) > 1 else None,
        })
    return details


def _collect_prelu_slopes(model: onnx.ModelProto, shapes: Dict[str, List[Any]]) -> List[Dict[str, Any]]:
    """记录每个 PRelu 的斜率输入形状。"""
    slopes = []
    for node in model.graph.node:
        if node.op_type != "PRelu":
            continue
        slope_name = node.input[1] if len(node.input) > 1 else ""
        slopes.append({"name": node.name, "slope_name": slope_name, "slope_shape": shapes.get(slope_name)})
    return slopes


def _collect_flatten(model: onnx.ModelProto) -> List[Dict[str, Any]]:
    """记录 Flatten 节点的 axis 属性。"""
    return [
        {"name": node.name, "axis": int(_attrs(node).get("axis", 1))}
        for node in model.graph.node if node.op_type == "Flatten"
    ]


def _collect_matmul_gemm(model: onnx.ModelProto, shapes: Dict[str, List[Any]]) -> Dict[str, List[Dict[str, Any]]]:
    """分别记录 MatMul 与 Gemm 的输入输出形状及 Gemm 属性。"""
    matmuls, gemms = [], []
    for node in model.graph.node:
        input_shapes = [shapes.get(name) for name in node.input]
        output_shapes = [shapes.get(name) for name in node.output]
        if node.op_type == "MatMul":
            matmuls.append({"name": node.name, "input_shapes": input_shapes, "output_shapes": output_shapes})
        elif node.op_type == "Gemm":
            attrs = _attrs(node)
            gemms.append({
                "name": node.name,
                "input_shapes": input_shapes,
                "output_shapes": output_shapes,
                "transA": int(attrs.get("transA", 0)),
                "transB": int(attrs.get("transB", 0)),
                "alpha": float(attrs.get("alpha", 1.0)),
                "beta": float(attrs.get("beta", 1.0)),
                "bias_shape": input_shapes[2] if len(input_shapes) > 2 else None,
            })
    return {"MatMul": matmuls, "Gemm": gemms}


def _collect_batchnorm(model: onnx.ModelProto) -> List[Dict[str, Any]]:
    """记录 BatchNormalization 的 epsilon、momentum 与属性键。"""
    items = []
    for node in model.graph.node:
        if node.op_type != "BatchNormalization":
            continue
        attrs = _attrs(node)
        items.append({
            "name": node.name,
            "epsilon": float(attrs.get("epsilon", 1e-5)),
            "momentum": float(attrs.get("momentum", 0.9)),
            "attribute_keys": sorted(attrs.keys()),
            "input_count": len(node.input),
            "output_count": len(node.output),
        })
    return items


def _collect_se_ops(model: onnx.ModelProto) -> Dict[str, Any]:
    """记录 SE 分支相关算子详情（GlobalAveragePool / Sigmoid / Mul / Relu）。"""
    se_where = {"GlobalAveragePool": [], "Sigmoid": [], "Mul": [], "Relu": []}
    for node in model.graph.node:
        if node.op_type in se_where:
            se_where[node.op_type].append({
                "name": node.name,
                "inputs": list(node.input),
                "outputs": list(node.output),
            })
    return se_where


def _check_conv(item: Dict[str, Any]) -> List[str]:
    """单个 Conv 的合规问题列表。"""
    issues = []
    kernel = item["kernel_shape"]
    group = item["group"]
    weight = item["weight_shape"]
    if group not in (1, None) and (weight is None or group != weight[0]):
        issues.append(f"Conv {item['name']} 的 group={group} 与权重形状 {weight} 不符")
    if len(kernel) == 2 and max(kernel) > 5:
        issues.append(f"Conv {item['name']} 的 kernel {kernel} 大于 5x5")
    return issues


def _check_avgpool(model: onnx.ModelProto) -> List[str]:
    """检查 AveragePool 是否均为 NPUC optimal 配置（2×2 s2 或 4×4 s4、无 padding）。"""
    issues: List[str] = []
    for node in model.graph.node:
        if node.op_type != "AveragePool":
            continue
        attrs = _attrs(node)
        kernel = list(attrs.get("kernel_shape", []))
        strides = list(attrs.get("strides", [1, 1]))
        pads = list(attrs.get("pads", [0, 0, 0, 0]))
        if kernel not in ([2, 2], [4, 4]) or strides != kernel or any(int(p) != 0 for p in pads):
            issues.append(
                f"AveragePool {node.name} 非 optimal 配置: kernel={kernel} strides={strides} pads={pads}"
            )
    return issues


def collect_notes(info: Dict[str, Any]) -> List[str]:
    """收集需要记录但不算不合规的事项（SE 分支、5x5 depthwise）。"""
    notes: List[str] = []
    for conv in info["conv"]:
        if conv["group"] != 1 and conv["kernel_shape"] == [5, 5]:
            notes.append(
                f"Conv {conv['name']} 为 5x5 depthwise（group={conv['group']}；"
                "仅 3x3 会被 NPU 加速，需 PPA 验证）"
            )
    op_counts = info["op_counts"]
    for op_name in ("GlobalAveragePool", "Mul", "Sigmoid", "Relu"):
        if op_counts.get(op_name, 0) > 0:
            notes.append(f"含 SE 分支算子 {op_name} x{op_counts[op_name]}（需验证 NPUC 支持）")
    if op_counts.get("AveragePool", 0) > 0:
        notes.append(
            f"正文 AveragePool x{op_counts['AveragePool']}（用 4×4 s4 / 2×2 s2 optimal 链替换"
            " >17 的 GlobalAveragePool，等价全局均值并避免 SWFB 软件回退）"
        )
    return notes


def check_compliance(model: onnx.ModelProto, info: Dict[str, Any]) -> List[str]:
    """对照白名单与输入输出契约检查模型，返回不合规项列表（空表示通过）。"""
    issues: List[str] = []
    opset = info["opset_import"]
    if opset.get("") != COMPLIANT_OPSET:
        issues.append(f"opset 为 {opset.get('')}，要求 {COMPLIANT_OPSET}")

    for io_name, items, expected in (
        ("输入", info["inputs"], COMPLIANT_INPUT_SHAPE),
        ("输出", info["outputs"], COMPLIANT_OUTPUT_SHAPE),
    ):
        if len(items) != 1:
            issues.append(f"{io_name}数量为 {len(items)}，期望 1")
        for item in items:
            if item["shape"] != expected:
                issues.append(f"{io_name} {item['name']} 形状 {item['shape']}，要求 {expected}")
            if item["dynamic"]:
                issues.append(f"{io_name} {item['name']} 含动态维：{item['shape']}")

    unknown_ops = sorted(set(info["op_counts"]) - ALLOWED_OPS)
    if unknown_ops:
        issues.append(f"白名单外算子：{unknown_ops}")
    if info["op_counts"].get("MatMul", 0) > 0:
        issues.append(f"存在 MatMul x{info['op_counts']['MatMul']}（需改 Gemm）")

    for gemm in info["linear"]["Gemm"]:
        if (gemm["transA"], gemm["transB"]) != (GEMM_ALLOWED["transA"], GEMM_ALLOWED["transB"]):
            issues.append(f"Gemm {gemm['name']} transA/transB={gemm['transA']}/{gemm['transB']} 不合规")
        if gemm["alpha"] != 1.0 or gemm["beta"] != 1.0:
            issues.append(f"Gemm {gemm['name']} alpha/beta={gemm['alpha']}/{gemm['beta']} 不合规")
        bias_shape = gemm["bias_shape"]
        if bias_shape is None or len(bias_shape) != 1:
            issues.append(f"Gemm {gemm['name']} bias 形状 {bias_shape} 不是 1 维 [out_units]")
    for conv in info["conv"]:
        issues.extend(_check_conv(conv))
    for flatten in info["flatten"]:
        if flatten["axis"] != 1:
            issues.append(f"Flatten {flatten['name']} axis={flatten['axis']}，要求 1")
    issues.extend(_check_avgpool(model))
    unexpected = sorted(set(info["op_counts"]) & {"MaxPool", "Concat", "Reshape", "Clip", "Upsample"})
    if unexpected:
        issues.append(f"注意：出现需复核的算子 {unexpected}")
    for bn in info["batchnorm"]:
        if "training_mode" in bn["attribute_keys"]:
            issues.append(f"BatchNormalization {bn['name']} 带 training_mode 属性（CDK 1.7.4 预期不识别）")
        if bn["output_count"] != 1:
            issues.append(f"BatchNormalization {bn['name']} 输出数 {bn['output_count']}，应为 1")
    return issues


def inspect_model(path: Path) -> Dict[str, Any]:
    """读取并分析一个 ONNX 文件，返回全部检查数据。"""
    model = onnx.load(str(path))
    shapes = _tensor_shapes(model)
    op_counts = Counter(node.op_type for node in model.graph.node)
    info: Dict[str, Any] = {
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "sha256": _sha256_file(path),
        "ir_version": model.ir_version,
        "opset_import": {item.domain: item.version for item in model.opset_import},
        "producer_name": model.producer_name,
        "producer_version": model.producer_version,
        "inputs": _collect_io(model, "input"),
        "outputs": _collect_io(model, "output"),
        "op_counts": dict(sorted(op_counts.items())),
        "node_count": len(model.graph.node),
        "conv": _collect_conv_details(model, shapes),
        "prelu": _collect_prelu_slopes(model, shapes),
        "flatten": _collect_flatten(model),
        "linear": _collect_matmul_gemm(model, shapes),
        "batchnorm": _collect_batchnorm(model),
        "se_ops": _collect_se_ops(model),
    }
    info["issues"] = check_compliance(model, info)
    info["notes"] = collect_notes(info)
    return info


def _format_io(items: List[Dict[str, Any]]) -> List[str]:
    """格式化输入/输出信息为 Markdown 行。"""
    lines = ["| 名称 | dtype | 形状 | 是否动态 |", "|---|---|---|---|"]
    for item in items:
        lines.append("| {} | {} | {} | {} |".format(
            item["name"], item["dtype"], item["shape"], "是" if item["dynamic"] else "否"))
    return lines


def render_markdown(info: Dict[str, Any]) -> str:
    """把检查结果渲染为 Markdown 文本。"""
    lines: List[str] = [f"### 模型：`{info['path']}`", ""]
    lines.append(f"- 大小：{info['size_bytes']} 字节")
    lines.append(f"- SHA-256：`{info['sha256']}`")
    lines.append(f"- ir_version：{info['ir_version']}")
    lines.append(f"- opset_import：{info['opset_import']}")
    lines.append(f"- producer：{info['producer_name']} {info['producer_version']}")
    lines.append(f"- 节点总数：{info['node_count']}")
    lines += ["", "**输入**", ""] + _format_io(info["inputs"])
    lines += ["", "**输出**", ""] + _format_io(info["outputs"])

    lines += ["", "**算子统计**", "", "| op_type | 数量 |", "|---|---:|"]
    for op_type, count in info["op_counts"].items():
        lines.append(f"| {op_type} | {count} |")

    lines += ["", "**Conv 明细**", "",
              "| 节点名 | kernel | group | strides | pads | dilations | 权重形状 |",
              "|---|---|---:|---|---|---|---|"]
    for conv in info["conv"]:
        lines.append("| {} | {} | {} | {} | {} | {} | {} |".format(
            conv["name"], conv["kernel_shape"], conv["group"], conv["strides"],
            conv["pads"], conv["dilations"], conv["weight_shape"]))

    slope_shapes = Counter(str(item["slope_shape"]) for item in info["prelu"])
    lines += ["", f"**PRelu 斜率形状**（共 {len(info['prelu'])} 个）：{dict(slope_shapes)}", ""]
    for item in info["prelu"]:
        lines.append(f"- `{item['name']}` → `{item['slope_name']}` 斜率形状 `{item['slope_shape']}`")

    lines += ["", "**SE 分支算子**", ""]
    for op_name, items in info["se_ops"].items():
        for item in items:
            lines.append(f"- `{op_name}` `{item['name']}`: {item['inputs']} → {item['outputs']}")

    lines += ["", "**Flatten**", ""]
    for item in info["flatten"]:
        lines.append(f"- `{item['name']}`：axis={item['axis']}")

    lines += ["", "**MatMul / Gemm**", ""]
    for item in info["linear"]["MatMul"]:
        lines.append(f"- MatMul `{item['name']}`：inputs={item['input_shapes']} → output={item['output_shapes']}")
    for item in info["linear"]["Gemm"]:
        lines.append(
            "- Gemm `{}`：transA={} transB={} alpha={} beta={}；inputs={} → output={}；bias 形状={}".format(
                item["name"], item["transA"], item["transB"], item["alpha"], item["beta"],
                item["input_shapes"], item["output_shapes"], item["bias_shape"]))

    lines += ["", "**BatchNormalization**", ""]
    for bn in info["batchnorm"]:
        lines.append(
            "- `{}`：epsilon={} momentum={} 属性键={} 输入数={} 输出数={}".format(
                bn["name"], bn["epsilon"], bn["momentum"], bn["attribute_keys"],
                bn["input_count"], bn["output_count"]))

    lines += ["", "**需记录事项（非不合规）**", ""]
    if info["notes"]:
        for note in info["notes"]:
            lines.append(f"- 记录：{note}")
    else:
        lines.append("- 无")

    lines += ["", "**合规检查结果**", ""]
    if info["issues"]:
        for issue in info["issues"]:
            lines.append(f"- [不合规] {issue}")
    else:
        lines.append("- [通过] 无非合规项")
    return "\n".join(lines) + "\n"


def main() -> None:
    """命令行入口：检查一个或多个 ONNX 文件。"""
    parser = argparse.ArgumentParser(description="检查 MiniFASNetV2-SE ONNX 并输出合规报告")
    parser.add_argument("models", nargs="+", help="待检查的 ONNX 路径")
    parser.add_argument("--md", default=None, help="可选：Markdown 报告输出路径（多模型追加）")
    parser.add_argument("--json", default=None, help="可选：JSON 输出路径（多模型为列表）")
    args = parser.parse_args()

    infos = [inspect_model(Path(item)) for item in args.models]
    markdown = "\n".join(render_markdown(info) for info in infos)
    print(markdown)
    if args.md:
        Path(args.md).write_text(markdown, encoding="utf-8")
    if args.json:
        payload: Any = infos[0] if len(infos) == 1 else infos
        Path(args.json).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
