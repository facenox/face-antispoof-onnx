"""facenox MiniFASNetV2-SE 活体检测后处理（2 类 logits / diff 口径）。

上游口径（facenox/face-antispoof-onnx ``src/inference/inference.py`` + ``demo.py``）：
    - 模型输出 ``[1, 2]`` logits：class 0 = real，class 1 = spoof；
    - ``logit_diff = logit[0] - logit[1]``；
    - ``is_real = logit_diff >= threshold``（demo 默认 ``--threshold 0.5``，
      换算 logit 阈值 ``log(p/(1-p)) = 0.0``）；
    - ``confidence = abs(logit_diff)``；
    - softmax 后 ``p_real = p[0]``、``p_attack = p[1] = 1 - p_real``。

用法（库模块，无命令行入口；由 infer_liveness.py / run_ovm_stage1.py 导入）::

    from liveness_postprocess import postprocess_liveness

    result = postprocess_liveness(np.array([[1.2, -0.3]], dtype=np.float32))
    # 字段：logits / probs / p_real / p_attack / logit_diff / class_id /
    #       class_name / is_real / is_attack / status / confidence / threshold /
    #       pred_score / raw_channel_count
"""
from __future__ import annotations

from typing import Any

import numpy as np

NUM_CLASSES = 2
CLASS_NAMES = {0: "real", 1: "spoof"}
DEFAULT_LOGIT_THRESHOLD = 0.0


def softmax(logits: np.ndarray) -> np.ndarray:
    """数值稳定的 softmax，返回 float32 概率。"""
    values = np.asarray(logits, dtype=np.float64).reshape(-1)
    values = values - np.max(values)
    exp_values = np.exp(values)
    return (exp_values / np.sum(exp_values)).astype(np.float32)


def postprocess_liveness(
    raw_output: np.ndarray,
    threshold: float = DEFAULT_LOGIT_THRESHOLD,
) -> dict[str, Any]:
    """把 2 类 logits 转成概率、logit_diff 与 real/spoof 判定字段。

    注：NPUC 可能把 2 通道输出对齐为 4/8 通道，调用方必须先与 ONNX 同输入
    比对确认前 2 个通道是 2 类 logits，再交给本函数截取前 2 通道处理。
    """
    flat = np.asarray(raw_output, dtype=np.float32).reshape(-1)
    if flat.size < NUM_CLASSES:
        raise ValueError(f"liveness 输出通道不足 {NUM_CLASSES}: shape={np.shape(raw_output)}")

    raw_channel_count = int(flat.size)
    logits = flat[:NUM_CLASSES].copy()
    probs = softmax(logits)

    real_logit = float(logits[0])
    spoof_logit = float(logits[1])
    logit_diff = real_logit - spoof_logit
    # 上游判定口径：logit 差与阈值比较（阈值 0.0 等价 0.5 概率阈值）
    is_real = logit_diff >= float(threshold)
    class_id = int(np.argmax(logits))
    class_name = CLASS_NAMES[class_id]
    return {
        "logits": [real_logit, spoof_logit],
        "probs": [float(probs[0]), float(probs[1])],
        "p_real": float(probs[0]),
        "p_attack": float(probs[1]),
        "logit_diff": float(logit_diff),
        "threshold": float(threshold),
        "class_id": class_id,
        "class_name": class_name,
        "is_real": bool(is_real),
        "is_attack": not bool(is_real),
        "status": "real" if is_real else "spoof",
        "confidence": float(abs(logit_diff)),
        "pred_score": float(probs[class_id]),
        "raw_channel_count": raw_channel_count,
    }
