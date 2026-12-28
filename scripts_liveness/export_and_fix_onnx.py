"""从 facenox FP32 .pth 重导出 opset 9 固定输入 ONNX，并生成 /255 折入首层卷积的版本。

流程::

    models/best/98.20/best_model.pth（FP32，非量化）
      -> torch 1.9 构建 MultiFTNet(num_classes=2, conv6_kernel=(8,8))
      -> 加载 state_dict 并 eval()；仅导出时把 Flatten 换成等价 nn.Flatten(1)
      -> torch.onnx.export(opset_version=9, 固定 [1,3,128,128], 无 dynamic_axes)
      -> 临时 raw（仅内部对照，验证后自动删除）
      -> MatMul -> Gemm(transA=0, transB=1, alpha=1.0, beta=1.0, 1 维零 bias)
      -> outputs/onnx/MiniFASNetV2SE_opset9_gemm.onnx          （输入 0~1 RGB 原契约）
      -> 首层 Conv 权重 ×(1/255)
      -> outputs/onnx/MiniFASNetV2SE_opset9_gemm_255fold.onnx  （输入 0~255 RGB，OVM 主用）
      -> onnx.checker + ORT 数值对比（vs 官方 ONNX 与 PyTorch）

用法::

    python scripts_liveness\\export_and_fix_onnx.py
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import logging
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import helper, numpy_helper

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config_liveness as config  # noqa: E402

# 验证输入：5 个固定种子随机 [0,1] 图 + 3 个边界常量图
RANDOM_SEEDS = (0, 1, 2, 3, 4)
CONST_VALUES = (0.0, 0.5, 1.0)
DIFF_TARGET = 1e-5
EXPECTED_OPS = {"Gemm", "MatMul", "Relu", "PRelu", "Sigmoid", "Add", "Flatten",
                "BatchNormalization", "Conv", "GlobalAveragePool", "Mul"}


def _sha256_file(path: Path) -> str:
    """计算文件 SHA-256。"""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_module(name: str, path: Path) -> Any:
    """按文件路径加载模块，避免 site-packages 中同名 src 包遮蔽仓库命名空间包。"""
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载模块: {name} ({path})")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def build_model() -> torch.nn.Module:
    """构建 MultiFTNet（MiniFASNetV2-SE + 训练用 FT 分支），加载 FP32 state_dict 后 eval。"""
    config_module = _load_module("facenox_minifasv2_config", ROOT / "src" / "minifasv2" / "config.py")
    model_module = _load_module("facenox_minifasv2_model", ROOT / "src" / "minifasv2" / "model.py")
    get_kernel = config_module.get_kernel
    MultiFTNet = model_module.MultiFTNet

    if not config.MODEL_WEIGHTS_PATH.is_file():
        raise FileNotFoundError(f"FP32 权重不存在: {config.MODEL_WEIGHTS_PATH}")
    checkpoint = torch.load(str(config.MODEL_WEIGHTS_PATH), map_location="cpu")
    state_dict = checkpoint.get("model_state_dict") or checkpoint.get("state_dict") or checkpoint
    model = MultiFTNet(
        num_channels=3,
        num_classes=2,
        embedding_size=128,
        conv6_kernel=get_kernel(128, 128),
    )
    # 与上游 scripts/export_onnx.py 相同的 key 归一化，兼容旧命名
    mapped: Dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        new_key = key[7:] if key.startswith("module.") else key
        new_key = new_key.replace("model.prob", "model.logits").replace(".prob", ".logits")
        new_key = new_key.replace("model.drop", "model.dropout").replace(".drop", ".dropout")
        new_key = new_key.replace("FTGenerator.ft.", "FTGenerator.fourier_transform.")
        new_key = new_key.replace("FTGenerator.ft", "FTGenerator.fourier_transform")
        mapped[new_key] = value
    missing, unexpected = model.load_state_dict(mapped, strict=False)
    # 允许 unexpected（例如训练专用 FT 分支），但不允许缺权重
    if missing:
        raise RuntimeError(f"state_dict 缺少权重: {missing[:10]}")
    if unexpected:
        logging.info("忽略未使用的权重 key 数: %d（例：%s）", len(unexpected), unexpected[:3])
    model.eval()
    return model


def _prepare_export_model(model: torch.nn.Module) -> torch.nn.Module:
    """导出前校验：把自定义 view Flatten 换成等价 nn.Flatten(1)，避免导出 Shape/Reshape 链。"""
    original = model.model.conv_6_flatten
    probe = torch.rand(1, 3, 128, 128)
    with torch.no_grad():
        before = model(probe).numpy()
    model.model.conv_6_flatten = torch.nn.Flatten(start_dim=1)
    with torch.no_grad():
        after = model(probe).numpy()
    diff = float(np.max(np.abs(before - after)))
    if diff > 1e-6:
        raise RuntimeError(f"替换 nn.Flatten(1) 后输出不一致: max abs diff={diff}")
    logging.info("导出包装校验：nn.Flatten(1) 与原 view 输出最大差 %.3e", diff)
    _ = original  # 保留引用仅说明替换的是无状态模块
    return model


def export_opset9(model: torch.nn.Module, raw_path: Path) -> None:
    """用 torch 1.9 导出 opset 9、固定 batch=1 的临时 raw ONNX。"""
    dummy_input = torch.rand(1, 3, 128, 128)
    torch.onnx.export(
        model,
        dummy_input,
        str(raw_path),
        export_params=True,
        opset_version=9,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes=None,
    )
    logging.info("已导出 opset9 raw: %s", raw_path)


def rewrite_matmul_to_gemm(model: onnx.ModelProto) -> List[Dict[str, Any]]:
    """把图中所有 MatMul(W[K,N]) 原地改写为 Gemm(A, W.T[N,K], zero_bias[N])。"""
    graph = model.graph
    initializers = {init.name: init for init in graph.initializer}
    records: List[Dict[str, Any]] = []
    for node in graph.node:
        if node.op_type != "MatMul":
            continue
        if len(node.input) != 2 or node.input[1] not in initializers:
            raise ValueError(f"MatMul {node.name} 的第二输入不是 initializer: {list(node.input)}")
        weight_name = node.input[1]
        weight = initializers[weight_name]
        if weight.data_type != onnx.TensorProto.FLOAT:
            raise ValueError(f"MatMul {node.name} 权重不是 float32: {weight.data_type}")
        if sum(1 for other in graph.node if other is not node and weight_name in other.input) != 0:
            raise ValueError(f"权重 {weight_name} 还被其他节点共享，不能原地改写")
        weight_array = numpy_helper.to_array(weight)
        if weight_array.ndim != 2:
            raise ValueError(f"MatMul {node.name} 权重维度不是 2: {weight_array.shape}")
        transposed = np.ascontiguousarray(weight_array.T.astype(np.float32))
        out_units, in_units = transposed.shape
        weight.CopyFrom(numpy_helper.from_array(transposed, name=weight_name))

        bias_name = f"{node.name}_bias" if node.name else f"{node.output[0]}_bias"
        if bias_name in initializers:
            raise ValueError(f"bias 名称冲突: {bias_name}")
        bias = numpy_helper.from_array(np.zeros((out_units,), dtype=np.float32), name=bias_name)
        graph.initializer.append(bias)
        initializers[bias_name] = bias

        node.op_type = "Gemm"
        node.input[1] = weight_name
        node.input.append(bias_name)
        del node.attribute[:]
        for attr_name, value in (("transA", 0), ("transB", 1), ("alpha", 1.0), ("beta", 1.0)):
            node.attribute.append(helper.make_attribute(attr_name, value))
        records.append({
            "node": node.name,
            "weight_name": weight_name,
            "weight_shape_before": list(weight_array.shape),
            "weight_shape_after": [out_units, in_units],
            "bias_name": bias_name,
            "bias_shape": [out_units],
        })
    return records


def normalize_gemm_nodes(model: onnx.ModelProto) -> None:
    """确保已有 Gemm 节点属性合规、带 1 维零 bias（torch 可能直接导出 Gemm）。"""
    graph = model.graph
    initializers = {init.name: init for init in graph.initializer}
    for node in graph.node:
        if node.op_type != "Gemm":
            continue
        attrs = {attr.name: helper.get_attribute_value(attr) for attr in node.attribute}
        del node.attribute[:]
        for attr_name, default in (("transA", 0), ("transB", 1), ("alpha", 1.0), ("beta", 1.0)):
            node.attribute.append(helper.make_attribute(attr_name, attrs.get(attr_name, default)))
        if len(node.input) == 2:
            weight_shape = numpy_helper.to_array(initializers[node.input[1]]).shape
            out_units = int(weight_shape[0]) if attrs.get("transB", 1) == 1 else int(weight_shape[1])
            bias_name = f"{node.name}_bias" if node.name else f"{node.output[0]}_bias"
            if bias_name not in initializers:
                graph.initializer.append(
                    numpy_helper.from_array(np.zeros((out_units,), dtype=np.float32), name=bias_name)
                )
                initializers[bias_name] = graph.initializer[-1]
            node.input.append(bias_name)
        elif len(node.input) != 3:
            raise ValueError(f"Gemm {node.name} 输入数异常: {list(node.input)}")


def _optimal_avgpool_kernels(size: int) -> List[int]:
    """把 size×size 全局均值拆成 NPUC optimal 的 4×4 stride4 / 2×2 stride2 序列。"""
    kernels: List[int] = []
    remaining = size
    while remaining > 2 and remaining % 4 == 0:
        kernels.append(4)
        remaining //= 4
    while remaining > 1 and remaining % 2 == 0:
        kernels.append(2)
        remaining //= 2
    if remaining != 1:
        raise ValueError(f"无法用 4×4/2×2 AveragePool 整除分解尺寸 {size}")
    return kernels


def rewrite_large_global_avgpool(model: onnx.ModelProto) -> List[Dict[str, Any]]:
    """把输入高/宽 >17 的 GlobalAveragePool 改写为等价的 AveragePool 链。

    背景：NPUC 对 ifmh/ifmw >17 的 GlobalAveragePool 没有硬件最优路径，会回退到
    npusim_globalavgpool（SWFB 软件节点）。用 4×4 stride4（余下 2×2 stride2）的
    平均池化链逐级求均值，数学上等价于全局平均池化，且全部使用 NPUC optimal
    池化配置，可保持 HW 执行（如 32×32 → 8×8 → 2×2 → 1×1，3 个 AveragePool）。
    """
    try:
        inferred = onnx.shape_inference.infer_shapes(copy.deepcopy(model))
        shapes = {
            item.name: [dim.dim_value for dim in item.type.tensor_type.shape.dim]
            for item in list(inferred.graph.value_info) + list(inferred.graph.input)
            + list(inferred.graph.output)
        }
    except Exception as error:
        raise RuntimeError(f"GlobalAveragePool 改写前 shape inference 失败: {error}") from error

    rewritten: List[onnx.NodeProto] = []
    records: List[Dict[str, Any]] = []
    for node in model.graph.node:
        if node.op_type != "GlobalAveragePool":
            rewritten.append(node)
            continue
        input_shape = shapes.get(node.input[0])
        if not input_shape or len(input_shape) != 4:
            raise ValueError(f"无法确定 GlobalAveragePool {node.name} 输入形状: {input_shape}")
        height, width = int(input_shape[2]), int(input_shape[3])
        if max(height, width) <= 17:
            rewritten.append(node)
            continue
        if height != width:
            raise ValueError(f"GlobalAveragePool {node.name} 输入非正方形: {height}x{width}")
        kernels = _optimal_avgpool_kernels(height)
        base_name = node.name or node.output[0]
        current_input = node.input[0]
        stage_names: List[str] = []
        for stage_index, kernel in enumerate(kernels, 1):
            is_last = stage_index == len(kernels)
            stage_output = node.output[0] if is_last else f"{node.output[0]}_gap_avgpool_s{stage_index}"
            stage_name = f"{base_name}_avgpool_{kernel}x{kernel}_s{stage_index}"
            rewritten.append(helper.make_node(
                "AveragePool", [current_input], [stage_output], name=stage_name,
                kernel_shape=[kernel, kernel], strides=[kernel, kernel], pads=[0, 0, 0, 0],
            ))
            stage_names.append(stage_name)
            current_input = stage_output
        records.append({
            "node": node.name,
            "input_shape": input_shape,
            "kernels": kernels,
            "new_nodes": stage_names,
        })
    if records:
        del model.graph.node[:]
        model.graph.node.extend(rewritten)
    return records


def _find_first_conv(model: onnx.ModelProto) -> onnx.NodeProto:
    """找到直接消费图输入的首层 Conv（conv1）。"""
    graph_inputs = {item.name for item in model.graph.input}
    for node in model.graph.node:
        if node.op_type == "Conv" and node.input and node.input[0] in graph_inputs:
            return node
    for node in model.graph.node:
        if node.op_type == "Conv" and "conv1" in node.name.lower():
            return node
    raise ValueError("未找到直接消费图输入的首层 Conv")


def fold_div255_into_first_conv(model: onnx.ModelProto) -> Dict[str, Any]:
    """把输入 /255 折入首层 Conv 权重：Conv(x/255, W) == Conv(x, W/255)。"""
    node = _find_first_conv(model)
    initializers = {init.name: init for init in model.graph.initializer}
    weight_name = node.input[1]
    if weight_name not in initializers:
        raise ValueError(f"首层 Conv 权重不是 initializer: {weight_name}")
    if len(node.input) >= 3 and node.input[2] not in initializers:
        raise ValueError(f"首层 Conv 的 bias 不是 initializer: {node.input[2]}")
    # torch 导出会把 conv1 后的 BatchNorm 折叠进 Conv，因此 conv1 可能带 bias；
    # Conv(x/255, W) + b == Conv(x, W/255) + b，bias 保持不变。
    weight = initializers[weight_name]
    array = numpy_helper.to_array(weight).astype(np.float32)
    folded = np.ascontiguousarray(array / 255.0, dtype=np.float32)
    weight.CopyFrom(numpy_helper.from_array(folded, name=weight_name))
    return {
        "node": node.name,
        "weight_name": weight_name,
        "weight_shape": list(array.shape),
        "scale": 1.0 / 255.0,
        "has_bias_unchanged": len(node.input) >= 3,
        "before_absmax": float(np.max(np.abs(array))),
        "after_absmax": float(np.max(np.abs(folded))),
        "before_sha256": hashlib.sha256(array.tobytes()).hexdigest(),
        "after_sha256": hashlib.sha256(folded.tobytes()).hexdigest(),
    }


def _finalize_model(model: onnx.ModelProto, output_path: Path) -> Dict[str, Any]:
    """shape inference + checker + 保存，返回算子统计等元信息。"""
    try:
        model = onnx.shape_inference.infer_shapes(model)
    except Exception as error:  # shape inference 失败不阻断，但需要记录
        logging.warning("shape_inference 失败: %s", error)
    onnx.checker.check_model(model)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(output_path))
    op_counts = dict(sorted(Counter(node.op_type for node in model.graph.node).items()))
    return {
        "path": str(output_path),
        "size_bytes": output_path.stat().st_size,
        "sha256": _sha256_file(output_path),
        "op_counts": op_counts,
    }


def build_validation_inputs() -> List[Tuple[str, np.ndarray]]:
    """构造 [0,1] 验证输入：5 个随机图 + 3 个常量图。"""
    inputs: List[Tuple[str, np.ndarray]] = []
    for seed in RANDOM_SEEDS:
        rng = np.random.default_rng(seed)
        tensor = rng.uniform(0.0, 1.0, size=(1, 3, 128, 128)).astype(np.float32)
        inputs.append((f"rand_seed{seed}", tensor))
    for value in CONST_VALUES:
        inputs.append((f"const_{value}", np.full((1, 3, 128, 128), value, dtype=np.float32)))
    return inputs


def _run_onnx(path: Path, tensor: np.ndarray) -> np.ndarray:
    """用 CPUExecutionProvider 运行 ONNX 并返回首个输出。"""
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return session.run(None, {session.get_inputs()[0].name: tensor})[0]


def _summarize_diffs(
    name: str,
    transforms_a: List[Tuple[str, np.ndarray]],
    run_a,
    run_b,
) -> Dict[str, Any]:
    """逐输入比较两组输出，返回最大/平均绝对差与 argmax 一致数。"""
    max_abs = 0.0
    mean_abs_list: List[float] = []
    argmax_match = 0
    for _, tensor_a in transforms_a:
        out_a = run_a(tensor_a)
        out_b = run_b(tensor_a)
        diff = np.abs(np.asarray(out_a, dtype=np.float64) - np.asarray(out_b, dtype=np.float64))
        max_abs = max(max_abs, float(diff.max()))
        mean_abs_list.append(float(diff.mean()))
        argmax_match += int(np.argmax(out_a[0]) == np.argmax(out_b[0]))
    return {
        "comparison": name,
        "max_abs_diff": max_abs,
        "mean_abs_diff": float(np.mean(mean_abs_list)),
        "argmax_match": f"{argmax_match}/{len(transforms_a)}",
        "within_target_1e-5": max_abs <= DIFF_TARGET,
    }


def verify(outputs: Dict[str, Path], torch_model: torch.nn.Module) -> Dict[str, Any]:
    """对照官方 ONNX / PyTorch / 合规 ONNX / 折入 /255 的 ONNX 做数值验证。"""
    inputs = build_validation_inputs()

    def run_torch(tensor: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return torch_model(torch.from_numpy(tensor)).numpy()

    def run_official(tensor: np.ndarray) -> np.ndarray:
        return _run_onnx(config.OFFICIAL_ONNX_PATH, tensor)

    def run_contract(tensor: np.ndarray) -> np.ndarray:
        return _run_onnx(outputs["contract"], tensor)

    def run_folded(tensor: np.ndarray) -> np.ndarray:
        # 折入 /255 的模型输入为 0~255（= 原契约输入 ×255）
        return _run_onnx(outputs["folded"], tensor * 255.0)

    results = [
        _summarize_diffs("contract_on_0_1 vs official_onnx", inputs, run_contract, run_official),
        _summarize_diffs("contract_on_0_1 vs pytorch", inputs, run_contract, run_torch),
        _summarize_diffs("folded_on_0_255 vs official_onnx", inputs, run_folded, run_official),
        _summarize_diffs("folded_on_0_255 vs pytorch", inputs, run_folded, run_torch),
    ]
    for record in results:
        logging.info("验证 %-36s max_abs=%.3e mean_abs=%.3e argmax=%s <=1e-5:%s",
                     record["comparison"], record["max_abs_diff"], record["mean_abs_diff"],
                     record["argmax_match"], record["within_target_1e-5"])
    if not all(record["within_target_1e-5"] for record in results):
        raise RuntimeError("数值验证超过 1e-5 阈值，请检查导出/改写结果")
    return {"test_count": len(inputs), "comparisons": results}


def setup_logging() -> None:
    """日志同时输出到控制台和 logs/export_and_fix_onnx.log。"""
    config.LOGS_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(str(config.LOGS_DIR / "export_and_fix_onnx.log"), mode="w", encoding="utf-8"),
        ],
        force=True,
    )


def main() -> None:
    """命令行入口：导出、改写、折入 /255、合规检查与数值验证。"""
    parser = argparse.ArgumentParser(description="facenox FP32 pth -> opset9 合规 ONNX（含 /255 折入首层卷积）")
    parser.parse_args()
    setup_logging()

    model = build_model()
    model = _prepare_export_model(model)
    with tempfile.TemporaryDirectory(prefix="facenox_onnx_") as temp_dir:
        raw_path = Path(temp_dir) / "MiniFASNetV2SE_opset9_raw.onnx"
        export_opset9(model, raw_path)
        raw_model = onnx.load(str(raw_path))
        raw_ops = dict(sorted(Counter(node.op_type for node in raw_model.graph.node).items()))
        logging.info("raw 算子统计: %s", raw_ops)
        unexpected = sorted(set(raw_ops) - EXPECTED_OPS)
        if unexpected:
            raise RuntimeError(f"raw 出现预期外算子（可能需 Flatten 改写）: {unexpected}")

        # 生成保留 0~1 输入契约的合规 ONNX
        contract_model = copy.deepcopy(raw_model)
        rewrites = rewrite_matmul_to_gemm(contract_model)
        normalize_gemm_nodes(contract_model)
        if any(node.op_type == "MatMul" for node in contract_model.graph.node):
            raise RuntimeError("MatMul 改写后仍存在 MatMul")
        if len(rewrites) != 2:
            logging.warning("期望改写 2 个 MatMul，实际 %d 个（检查是否已由 torch 导出为 Gemm）", len(rewrites))
        avgpool_rewrites = rewrite_large_global_avgpool(contract_model)
        for item in avgpool_rewrites:
            logging.info("GlobalAveragePool 改写: %s shape=%s kernels=%s -> %s",
                         item["node"], item["input_shape"], item["kernels"], item["new_nodes"])
        contract_meta = _finalize_model(contract_model, config.ONNX_CONTRACT_PATH)

        # 生成输入 0~255、/255 折入首层 Conv 的主用合规 ONNX
        folded_model = copy.deepcopy(contract_model)
        fold_record = fold_div255_into_first_conv(folded_model)
        folded_meta = _finalize_model(folded_model, config.MODEL_PATH)

    verification = verify({"contract": config.ONNX_CONTRACT_PATH, "folded": config.MODEL_PATH}, model)
    report = {
        "source_weights": {
            "path": str(config.MODEL_WEIGHTS_PATH),
            "size_bytes": config.MODEL_WEIGHTS_PATH.stat().st_size,
            "sha256": _sha256_file(config.MODEL_WEIGHTS_PATH),
        },
        "official_onnx": {
            "path": str(config.OFFICIAL_ONNX_PATH),
            "size_bytes": config.OFFICIAL_ONNX_PATH.stat().st_size,
            "sha256": _sha256_file(config.OFFICIAL_ONNX_PATH),
        },
        "raw_op_counts": raw_ops,
        "gemm_rewrites": rewrites,
        "avgpool_rewrites": avgpool_rewrites,
        "div255_fold": fold_record,
        "contract_onnx": contract_meta,
        "folded_onnx": folded_meta,
        "verification": verification,
    }
    json_path = config.ONNX_OUTPUT_DIR / "export_verify.json"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    logging.info("合规 ONNX（0~1）: %s", config.ONNX_CONTRACT_PATH)
    logging.info("合规 ONNX（0~255 主用）: %s", config.MODEL_PATH)
    logging.info("验证记录: %s", json_path)


if __name__ == "__main__":
    main()
