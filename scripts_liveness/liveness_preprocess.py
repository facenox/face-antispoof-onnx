"""facenox MiniFASNetV2-SE 活体检测预处理（128×128 RGB，只含活体部分）。

输入：原图 BGR + 检测器给出的原图坐标 bbox [x1, y1, x2, y2]
输出：128×128 RGB uint8 裁剪；可转 ONNX float32 输入或 OVM 模拟器 uint8 输入。

裁剪口径严格对齐 facenox/face-antispoof-onnx：
    - 先 BGR→RGB（上游 demo.py 先 cvtColor 再 crop，RGB 错序会明显掉点）；
    - bbox 外扩 1.5 倍、以长边补成正方形，越界用 cv2.BORDER_REFLECT_101；
    - 缩放/letterbox 到 128×128，补边同样用 cv2.BORDER_REFLECT_101；
    - 放大用 INTER_LANCZOS4、缩小用 INTER_AREA；
    - 默认输出 0~255 float32（/255 已折入首层卷积）；需要上游原契约时显式 /255。

用法（库模块，无命令行入口；由 infer_liveness.py / run_ovm_stage1.py /
prepare_calibration.py 导入）::

    from liveness_preprocess import (
        crop_face_rgb, letterbox_rgb, to_onnx_input_255, to_ovm_input,
    )

    crop = crop_face_rgb(image_bgr, bbox_xyxy, expansion_factor=1.5)  # (128,128,3) uint8 RGB
    onnx_blob = to_onnx_input_255(crop)                               # float32 [1,3,128,128], 0~255
    ovm_blob = to_ovm_input(crop)                                     # uint8 [1,3,128,128]
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

# 模型输入边长与默认外扩倍数（与上游 demo.py 默认值一致）
INPUT_SIZE = 128
DEFAULT_CROP_EXPANSION = 1.5


def _to_int_bbox(bbox_xyxy: Sequence[float]) -> Tuple[float, float, float, float]:
    """把 bbox 转成 4 个 float 并校验宽高有效。"""
    if len(bbox_xyxy) < 4:
        raise ValueError(f"bbox 需要 4 个坐标 [x1,y1,x2,y2]: {bbox_xyxy}")
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy[:4]]
    width, height = x2 - x1, y2 - y1
    if width <= 0 or height <= 0:
        raise ValueError(f"无效 bbox 宽高: {bbox_xyxy}")
    return x1, y1, width, height


def crop_square_rgb(
    image_rgb: np.ndarray,
    bbox_xyxy: Sequence[float],
    expansion_factor: float = DEFAULT_CROP_EXPANSION,
) -> np.ndarray:
    """从 RGB 原图按 facenox 口径裁出正方形人脸区域（越界反射填充，不缩放）。

    参数:
        image_rgb: (H, W, 3) uint8 RGB 原图
        bbox_xyxy: 原图坐标 [x1, y1, x2, y2]
        expansion_factor: 以 bbox 长边为基准的外扩倍数，默认 1.5

    返回:
        (crop_size, crop_size, 3) uint8 RGB 裁剪图；crop_size = int(max(w,h)*expansion)
    """
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError(f"image_rgb 形状应为 (H,W,3): {image_rgb.shape}")
    if expansion_factor <= 0:
        raise ValueError(f"expansion_factor 必须大于 0: {expansion_factor}")

    original_height, original_width = image_rgb.shape[:2]
    x1, y1, width, height = _to_int_bbox(bbox_xyxy)

    # 与上游 crop() 一致：长边决定正方形边长，中心不变，坐标取整
    max_dim = max(width, height)
    center_x = x1 + width / 2.0
    center_y = y1 + height / 2.0
    x_start = int(center_x - max_dim * expansion_factor / 2.0)
    y_start = int(center_y - max_dim * expansion_factor / 2.0)
    crop_size = int(max_dim * expansion_factor)
    if crop_size <= 0:
        raise ValueError(f"crop_size 非法: {crop_size}")

    crop_x1 = max(0, x_start)
    crop_y1 = max(0, y_start)
    crop_x2 = min(original_width, x_start + crop_size)
    crop_y2 = min(original_height, y_start + crop_size)
    if crop_x2 <= crop_x1 or crop_y2 <= crop_y1:
        raise ValueError(f"bbox 完全位于图像外，无法裁剪: {bbox_xyxy}")

    # 越界部分向上/左/下/右反射填充，与原图范围拼接成正方形
    top_pad = max(0, -y_start)
    left_pad = max(0, -x_start)
    bottom_pad = max(0, (y_start + crop_size) - original_height)
    right_pad = max(0, (x_start + crop_size) - original_width)
    crop = image_rgb[crop_y1:crop_y2, crop_x1:crop_x2, :]
    result = cv2.copyMakeBorder(
        crop, top_pad, bottom_pad, left_pad, right_pad, cv2.BORDER_REFLECT_101
    )
    if result.shape[0] != crop_size or result.shape[1] != crop_size:
        raise ValueError(
            f"裁剪尺寸不一致: 期望 {crop_size}x{crop_size}，实际 "
            f"{result.shape[0]}x{result.shape[1]}"
        )
    return result


def crop_face_rgb(
    image_bgr: np.ndarray,
    bbox_xyxy: Sequence[float],
    expansion_factor: float = DEFAULT_CROP_EXPANSION,
) -> np.ndarray:
    """BGR 原图 → RGB 正方形人脸裁剪（先换 RGB，再按 1.5 倍反射裁剪）。"""
    if image_bgr is None or image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError("image_bgr 必须是 (H,W,3) 的 BGR 图像")
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    return crop_square_rgb(image_rgb, bbox_xyxy, expansion_factor)


def letterbox_rgb(
    crop_rgb: np.ndarray, size: int = INPUT_SIZE
) -> np.ndarray:
    """等比缩放 + 反射补边到 size×size（上游 preprocess 的几何部分，不 /255）。

    参数:
        crop_rgb: (H, W, 3) uint8 RGB 图（通常为正方形）
        size: 目标边长，默认 128

    返回:
        (size, size, 3) uint8 RGB 图
    """
    if size <= 0:
        raise ValueError(f"目标尺寸必须大于 0: {size}")
    old_height, old_width = crop_rgb.shape[:2]
    ratio = float(size) / max(old_height, old_width)
    scaled_height = int(old_height * ratio)
    scaled_width = int(old_width * ratio)
    if scaled_height <= 0 or scaled_width <= 0:
        raise ValueError(f"缩放后尺寸非法: {scaled_height}x{scaled_width}")
    interpolation = cv2.INTER_LANCZOS4 if ratio > 1.0 else cv2.INTER_AREA
    resized = cv2.resize(
        crop_rgb, (scaled_width, scaled_height), interpolation=interpolation
    )

    # 居中补边，补边像素采用反射，避免黑边改变分类器输入分布
    delta_width = size - scaled_width
    delta_height = size - scaled_height
    top = delta_height // 2
    bottom = delta_height - top
    left = delta_width // 2
    right = delta_width - left
    return cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_REFLECT_101
    )


def preprocess_crop_rgb(
    crop_rgb: np.ndarray,
    size: int = INPUT_SIZE,
    to_unit_range: bool = False,
) -> np.ndarray:
    """正方形人脸裁剪 → 模型输入张量 float32 [1,3,size,size]（RGB）。

    参数:
        crop_rgb: (H,W,3) uint8 RGB 裁剪图（未 letterbox 或已 128 均可）
        size: 模型输入边长
        to_unit_range: True 时 /255 到 [0,1]（上游原契约）；
                       False 时保留 0~255（/255 折入首层卷积的 OVM 主用契约）
    """
    if crop_rgb.ndim != 3 or crop_rgb.shape[2] != 3:
        raise ValueError(f"crop_rgb 形状应为 (H,W,3): {crop_rgb.shape}")
    letterboxed = letterbox_rgb(crop_rgb, size)
    tensor = letterboxed.transpose(2, 0, 1).astype(np.float32)
    if to_unit_range:
        tensor = tensor / 255.0
    return np.ascontiguousarray(tensor[None])


def prepare_input_from_image(
    image_bgr: np.ndarray,
    bbox_xyxy: Sequence[float],
    expansion_factor: float = DEFAULT_CROP_EXPANSION,
    size: int = INPUT_SIZE,
    to_unit_range: bool = False,
) -> np.ndarray:
    """一步完成：BGR 原图 + bbox → 模型 float32 输入 [1,3,size,size]（RGB）。"""
    crop = crop_face_rgb(image_bgr, bbox_xyxy, expansion_factor)
    return preprocess_crop_rgb(crop, size, to_unit_range)


def _validate_crop_shape(crop_rgb_u8: np.ndarray, size: int) -> None:
    """校验 128×128 RGB uint8 裁剪图尺寸，避免通道/尺寸错配静默通过。"""
    expected = (size, size, 3)
    if crop_rgb_u8.shape != expected or crop_rgb_u8.dtype != np.uint8:
        raise ValueError(
            f"crop 应为 {expected} uint8 RGB，实际 {crop_rgb_u8.shape} {crop_rgb_u8.dtype}"
        )


def to_onnx_input_255(crop_rgb_u8: np.ndarray, size: int = INPUT_SIZE) -> np.ndarray:
    """HWC uint8 RGB 128×128 → ONNX 输入: float32 [1,3,128,128]，0~255 RGB。"""
    _validate_crop_shape(crop_rgb_u8, size)
    return np.ascontiguousarray(crop_rgb_u8.astype(np.float32).transpose(2, 0, 1)[None])


def to_onnx_input_unit(crop_rgb_u8: np.ndarray, size: int = INPUT_SIZE) -> np.ndarray:
    """HWC uint8 RGB 128×128 → 上游原契约输入: float32 [1,3,128,128]，[0,1] RGB。"""
    _validate_crop_shape(crop_rgb_u8, size)
    tensor = crop_rgb_u8.astype(np.float32) / 255.0
    return np.ascontiguousarray(tensor.transpose(2, 0, 1)[None])


def to_ovm_input(crop_rgb_u8: np.ndarray, size: int = INPUT_SIZE) -> np.ndarray:
    """HWC uint8 RGB 128×128 → OVM 模拟器/UQ8 输入: uint8 [1,3,128,128] RGB。"""
    _validate_crop_shape(crop_rgb_u8, size)
    return np.ascontiguousarray(crop_rgb_u8.transpose(2, 0, 1)[None])


def load_rgb_image(path: str) -> Optional[np.ndarray]:
    """读取图片为 RGB uint8（OpenCV 默认 BGR，这里显式转成 RGB）。"""
    image_bgr = cv2.imread(str(path))
    if image_bgr is None:
        return None
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
