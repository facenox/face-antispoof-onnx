"""facenox MiniFASNetV2-SE 静默活体第一阶段 ONNX -> xNPU OVM 流水线固定配置。

本文件不调用 NPUC API，只集中保存路径、目标架构与模型输入约定，避免把模型
专用值散落在 ``run_ovm_stage1.py`` 中。

上游模型契约（来源：facenox/face-antispoof-onnx ``demo.py`` / ``src/inference``）：
    - 模型：MiniFASNetV2-SE（2 类分类器：class 0 = real，class 1 = spoof）；
    - 输入：``[1, 3, 128, 128]`` float32，RGB，原契约像素 /255 到 [0, 1]；
    - 输出：``[1, 2]`` logits；
    - 判定：``is_real = (logit[0] - logit[1] >= threshold)``；上游 demo 默认
      ``--threshold 0.5`` 等价于 logit 阈值 ``log(0.5/0.5) = 0.0``；
    - 裁剪：bbox 外扩 1.5 倍、长边补成正方形、越界 ``BORDER_REFLECT_101``，
      缩放/letterbox 到 128×128（补边同样反射），通道顺序必须是 RGB。

OAX4600 OVM 输入契约（本阶段采用 /255 折入首层卷积后的主模型）：
    - ONNX 输入名 ``input``（NPUC 前端绑定为 ``data``），``1×3×128×128``，
      RGB，原始像素 0~255（/255 已乘进首层 Conv 权重）；
    - 输出 ``output``，``1×2`` logits；
    - 量化：首层 IFM 无符号 UQ8；权重 Q16；模拟器 uint8 RGB [1,3,128,128]，
      ``infer_type=npuc.ovm.InferType.RGB``，不启用 RGB_STD。

用法（配置模块，无命令行入口；由各脚本导入）::

    from config_liveness import MODEL_PATH, INPUT_SHAPE, IFM_QLEN, IFM_SIGNED
"""
from pathlib import Path

# 本实施目录（即 facenox 仓库根目录），上游克隆与新增脚本/产物都从这里派生。
ROOT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# 输出目录（对齐 uniface 的 outputs/onnx、outputs/ovm/<模型名>、outputs/stage_report）
# ---------------------------------------------------------------------------
OUTPUTS_DIR = ROOT / "outputs"
STAGE_REPORT_DIR = OUTPUTS_DIR / "stage_report"
ONNX_OUTPUT_DIR = OUTPUTS_DIR / "onnx"
OVM_OUTPUT_DIR = OUTPUTS_DIR / "ovm"
EVAL_OUTPUT_DIR = OUTPUTS_DIR / "eval"
LOGS_DIR = ROOT / "logs"
# 单模型 OVM 原生交付件目录。
MODEL_OUTPUT_DIR = OVM_OUTPUT_DIR / "minifasnet_v2se"

# ---------------------------------------------------------------------------
# 模型与权重（优先使用仓库内 FP32 权重，不用量化 ONNX）
# ---------------------------------------------------------------------------
MODEL_WEIGHTS_PATH = ROOT / "models" / "best" / "98.20" / "best_model.pth"
OFFICIAL_ONNX_PATH = ROOT / "models" / "best" / "98.20" / "best_model.onnx"
# 上游二进制量化模型仅作对照，禁止作为转换源。
QUANTIZED_ONNX_PATH = ROOT / "models" / "best" / "98.20" / "best_model_quantized.onnx"

# 合规 ONNX（输入 0~1 RGB，保留上游数值契约，用于对照与 ORT 验证）。
ONNX_CONTRACT_PATH = ONNX_OUTPUT_DIR / "MiniFASNetV2SE_opset9_gemm.onnx"
# 合规 ONNX（主用：输入 0~255 RGB，/255 折入首层 Conv 权重，供 OVM 转换）。
MODEL_PATH = ONNX_OUTPUT_DIR / "MiniFASNetV2SE_opset9_gemm_255fold.onnx"

# 校准集目录：128×128 RGB 图（live 来自 uniface 同一批座舱原图；spoof 来自 anti-spoof 三类攻击图）。
CALIBRATION_DIR = ROOT / "calibration"
# 原图备份目录：与 calibration/{live,spoof} 对应的原始图（字节原样复制，不入库）。
CALIBRATION_ORIGINALS_DIR = ROOT / "calibration_originals"

# 校准数据源（与 uniface 同一批原始座舱图；uniface 必须只读，本工程只读取、不写入）：
#   - CALIBRATION_SAMPLE_DIR：uniface 已覆盖写回的 200 张 80×80 样本文件名清单（只取文件名）；
#   - CALIBRATION_RAW_ORIGINALS_DIR：对应 1600×1300 原始座舱图（读取后按 YuNet bbox →
#     1.5 倍反射方形裁剪 → letterbox 128 RGB 生成 facenox 校准图）。
UNIFACE_ROOT = Path(r"E:\ov4600_models\liveness_detection\uniface")
CALIBRATION_SAMPLE_DIR = UNIFACE_ROOT / "calibration"
CALIBRATION_RAW_ORIGINALS_DIR = UNIFACE_ROOT / "calibration_originals"

# 攻击图校准源（anti-spoof 数据集，只读；三类攻击均衡抽取 → calibration/spoof）。
ATTACK_SOURCE_ROOT = UNIFACE_ROOT / "test_pic" / "anti-spoof"
ATTACK_CLASS_TARGETS = {
    "printouts": 67,
    "cut-out-printouts": 67,
    "replay": 66,
}
ATTACK_SAMPLE_SEED = 20261228
ATTACK_DET_SCORE_MIN = 0.5

# 评估数据源（方案 A：只读引用 uniface/test_pic 下已有标注 RGB 数据）。
EVAL_SOURCE_ROOT = UNIFACE_ROOT / "test_pic" / "CelebA_Spoof-mini"
EVAL_SOURCE_SPLIT = "val"
EVAL_PER_CLASS = 100                 # 评估集 live/spoof 各 100 张
SAMPLE_SEED = 20261225               # 固定抽样种子，保证可复现

# ---------------------------------------------------------------------------
# 预处理/后处理契约
# ---------------------------------------------------------------------------
MODEL_IMG_SIZE = 128
CROP_EXPANSION = 1.5
DEFAULT_LOGIT_THRESHOLD = 0.0  # 等价上游 demo --threshold 0.5 -> log(0.5/0.5)

# ---------------------------------------------------------------------------
# NPUC / OAX4600 OVM 配置
# ---------------------------------------------------------------------------
# 对应原始示例末尾的 npuc.arch('xNPU')；OAX4600 必须使用该目标。
TARGET_ARCH = "xNPU"

# ONNX 输入名是 input，但 NPUC ONNX 前端把输入特征图绑定为 data
# （与 uniface/scripts/config_liveness.py 一致；首次运行时打印确认）。
INPUT_NAME = "data"
INPUT_SHAPE = {INPUT_NAME: (1, 3, MODEL_IMG_SIZE, MODEL_IMG_SIZE)}
INPUT_SIZE = MODEL_IMG_SIZE

# 首层 IFM：无符号 Q8 原始像素（RGB 0~255，不标准化）。
IFM_QLEN = 8
IFM_SIGNED = False

# 初始约束：输入 UQ8；卷积/全连接权重 Q16。
INPUT_QFNODES_PATH = ROOT / "scripts_liveness" / "input_uq8.qfnodes"
INITIAL_QFOPS_PATH = ROOT / "scripts_liveness" / "initial_q8_weights.qfops"

# 唯一最终 qfnodes：校准导出后就地最小修补，二次 resolve_q 后以最终状态覆盖保存。
QFNODES_PATH = MODEL_OUTPUT_DIR / "minifasnet_v2se.qfnodes"

# 原生 OVM 交付件。
OVM_PATH = MODEL_OUTPUT_DIR / "minifasnet_v2se.ovm"
C_TEMPLATE_PATH = MODEL_OUTPUT_DIR / "minifasnet_v2se.c"
LOG_PATH = MODEL_OUTPUT_DIR / "minifasnet_v2se.compile.log"
MD5_PATH = MODEL_OUTPUT_DIR / "minifasnet_v2se.md5"

# 输出层 qfnodes 最小修补目标：key = 层号，value = {op, target_co_n, relax_bias}。
# 2026-12-28 将 GlobalAveragePool_32 改写为 3 级 AveragePool（4×4 s4 / 4×4 s4 / 2×2 s2）后
# 节点数 +2：输出前层由 77→79、输出层由 78→80。
# 混合校准集（live 200 NIR 座舱原图 + spoof 200 anti-spoof 攻击图）实测：
#   - 79 FULLYCONNECTED_BATCHNORM：co=q,16,-3,19（BN 输出 bno=q,16,1,15），无需放宽；
#   - 80 FULLYCONNECTED：导出 cw=q,16,-1,17、co/cb=q,16,0,16（±0.5），400 张校准图 ONNX
#     logits absmax live 4.0375 / spoof 7.7893；按规则 in.n+cw.n-co.n=16（in.n=15）把
#     cw 放宽到 q,16,3,13、co/cb/cbo 放宽到 q,16,4,12（±8），二次 resolve_q 后验证保留。
PATCH_TARGETS = {
    80: {"op": "FULLYCONNECTED", "target_co_n": 12, "relax_bias": True},
}

# 模拟器冒烟使用的原图（仓库自带人脸图）与现有 YuNet 检测器。
SIMULATOR_IMAGE = ROOT / "assets" / "docs" / "face.jpg"
YUNET_ONNX = Path(
    r"E:\ov4600_models\facial-provider\SwinFace\edge_faceid_db\yunet_n_640_opset9.onnx"
)
SWIN_FACE_DIR = r"E:\ov4600_models\facial-provider\SwinFace"
