# facenox（MiniFASNetV2-SE）静默活体第一阶段：合规 ONNX → 推理 → OAX4600 OVM

本仓库在 **facenox/face-antispoof-onnx** 上游仓库基础上改造，实现“FP32 权重 → 合规 ONNX → ONNX Runtime 推理/评估 → 128×128 RGB 校准集 → OAX4600（xNPU）OVM 阶段一”流水线。目录结构、脚本职责与中文文档风格对齐参考工程 `E:\ov4600_models\liveness_detection\uniface`。

## 1. 出处与许可证

| 项 | 值 |
|---|---|
| 上游仓库 | https://github.com/facenox/face-antispoof-onnx |
| 本地路径 | `E:\ov4600_models\liveness_detection\facenox`（由原 `faceonnx\face-antispoof-onnx` 克隆直接移动改名） |
| 保留的提交 | `2f8dd93 docs: update README to clarify Facenox development history` |
| 许可证 | Apache-2.0，原 `LICENSE` 未修改 |
| 上游 README | 原样保留为 `README_UPSTREAM.md` |
| 转换用权重 | `models/best/98.20/best_model.pth`（FP32，2,965,272 字节，SHA-256 `290ad61b...e795c02`） |

本次没有使用 `best_model_quantized.onnx` 作为转换源。

## 2. 模型契约（已从上游代码二次核实）

| 项 | 值 | 代码依据 |
|---|---|---|
| 模型 | MiniFASNetV2-SE（2 类） | `src/minifasv2/model.py` |
| 输入 | `[1,3,128,128]` float32 RGB；上游契约 /255 到 `[0,1]` | `src/inference/preprocess.py` |
| 输出 | `[1,2]` logits：class 0 = real，class 1 = spoof | `src/inference/inference.py` |
| 判定 | `is_real = (logit[0] - logit[1] >= threshold)` | `src/inference/inference.py:10-25` |
| 默认阈值 | logit 阈值 `0.0`（`demo.py --threshold 0.5` → `log(0.5/0.5)=0.0`） | `demo.py:315-327` |
| 裁剪 | **先 BGR→RGB**；bbox 外扩 1.5 倍，以长边补正方形，`BORDER_REFLECT_101` | `demo.py:169,256`、`src/inference/preprocess.py:47-95` |
| 缩放 | 放大 `INTER_LANCZOS4`、缩小 `INTER_AREA`；letterbox 补边 `BORDER_REFLECT_101` 到 128×128 | `src/inference/preprocess.py:8-30` |
| 通道 | 必须 RGB（BGR 会明显掉点） | 上游 demo 转换顺序 |

本仓库的 OVM 主用 ONNX 把 `/255` 折入首层卷积，输入域变为 **RGB 0~255**；后处理字段由 `postprocess_liveness()` 统一输出（`logits / probs / p_real / p_attack / logit_diff / class_id / is_real / is_attack / status / confidence / threshold`）。

## 3. 目录结构

```text
facenox/
├── README.md / README_UPSTREAM.md / LICENSE
├── upstream 源码（src/、models/、demo.py、scripts/export_onnx.py 等保持原样）
├── scripts/                         # 上游原有脚本（保持原样，未改动）
│   └── export_onnx.py / prepare_best_model.py / prepare_data.py / quantize_onnx.py / train.py
├── scripts_liveness/                # 本次新增脚本与 NPUC 初始约束文件
│   ├── config_liveness.py           # 路径、128×128 RGB、2 类阈值、NPUC 配置
│   ├── liveness_preprocess.py       # BGR→RGB、1.5 倍反射裁剪、letterbox 128、0~255/0~1
│   ├── liveness_postprocess.py      # 2 类 logits/diff 后处理
│   ├── infer_liveness.py            # --image / --liveness-onnx / --output-dir / --eval
│   ├── plot_confusion_matrix.py     # 由推理结果绘制混淆矩阵 PNG（推理含 live/spoof 时自动调用）
│   ├── inspect_onnx.py              # 算子、属性、SE/PRelu/BN/Gemm、合规检查
│   ├── export_and_fix_onnx.py       # FP32 pth → opset9 固定 batch1 → Gemm → /255 折入首层
│   ├── prepare_calibration.py       # uniface 同一批座舱原图 → 200 张 live 128×128 RGB（YuNet 1.5 倍裁剪）
│   ├── prepare_spoof_calibration.py # anti-spoof 三类攻击图 → 200 张 spoof 128×128 RGB（67/67/66）+ 原图备份
│   ├── run_ovm_stage1.py            # calibrate / generate / simulate / ppa / cgen
│   ├── verify_ovm_sim.py            # 多图 OVM 模拟器与 ONNX 一致性验证
│   └── input_uq8.qfnodes / initial_q8_weights.qfops
├── calibration/live/                # 200 张 128×128 RGB live 校准图（uniface 同一批座舱原图）
├── calibration/spoof/               # 200 张 128×128 RGB spoof 校准图（printouts 67 / cutout 67 / replay 66）
├── calibration_originals/live/      # 全量 1318 张 1600×1300 座舱原图（与 uniface/calibration_originals 字节一致，不入库）
├── calibration_originals/spoof/     # 581 张攻击原图（200 张校准备份 + 381 张未参与校准的推理用图，字节原样复制，不入库）
├── outputs/
│   ├── onnx/                        # 两个合规 ONNX、检查 MD（检查/验证 JSON 为调试中间产物，已清理，重跑可再生成）
│   ├── ovm/                         # minifasnet_v2se/ 原生交付件（过程 JSON 已清理，重跑可再生成）
│   └── stage_report/                # 01~04 阶段中文报告
└── logs/                            # 运行日志（不入库）
```

## 4. 环境与命令

Python：`C:\Users\admin\miniforge3\envs\cdk_1_7_4\python.exe`（Python 3.9.23、torch 1.9.0+cpu、onnxruntime 1.19.2、cv2 4.6.0、npuc 1.7.4）。未在全局环境安装任何包。

在 `E:\ov4600_models\liveness_detection\facenox` 下执行：

```powershell
# 1) 导出合规 ONNX（0~1 契约版 + 0~255 折入 /255 主用版）并做数值验证
python scripts_liveness\export_and_fix_onnx.py

# 2) 检查 ONNX 合规性
python scripts_liveness\inspect_onnx.py outputs\onnx\MiniFASNetV2SE_opset9_gemm_255fold.onnx `
  --json outputs\onnx\inspect_folded.json

# 3) 准备 128×128 RGB 校准集（live 200 + spoof 200 = 400 张）及对应原图备份
python scripts_liveness\prepare_calibration.py
python scripts_liveness\prepare_spoof_calibration.py

# 4) 单图/多图/目录推理 + 可视化
#    输入目录含 live/spoof 子目录时，自动在可视化目录父目录生成
#    outputs\confusion_matrix_<目录名>.png（calibration_originals -> outputs\confusion_matrix_calibration_originals.png）
python scripts_liveness\infer_liveness.py --image assets\docs\face.jpg `
  --output-dir outputs\vis --json outputs\infer_face.json

# 5) 评估：APCER/BPCER/ACER/AUC/混淆矩阵
python scripts_liveness\infer_liveness.py --eval "E:\ov4600_models\liveness_detection\uniface\test_pic\CelebA_Spoof-mini\val" `
  --eval-limit 100 --eval-seed 20261225

# 6) OAX4600 OVM 阶段一
python -u scripts_liveness\run_ovm_stage1.py --stages calibrate generate simulate ppa cgen

# 7) 多图 OVM 模拟器 vs ONNX 一致性
python scripts_liveness\verify_ovm_sim.py --per-class 200
```

## 5. 实测结果摘要

| 阶段 | 结果 |
|---|---|
| ONNX 导出/改写 | raw 算子 `Add×12, BatchNormalization×1, Conv×55, Flatten×1, GlobalAveragePool×3, MatMul×2, Mul×3, PRelu×33, Relu×3, Sigmoid×3`；2 个 MatMul → Gemm；`/255` 折入首层 Conv 权重（`Conv_0`, `[32,3,3,3]`）；`GlobalAveragePool_32`（输入 `64×32×32` >17）改写为 3 级 `AveragePool`（4×4 s4 / 4×4 s4 / 2×2 s2），等价全局均值并避免 NPUC SWFB 软件回退 |
| 数值一致性（8 组输入） | 契约版 vs 官方 ONNX max 7.15e-6；契约版 vs PyTorch max 6.68e-6；折入 /255 版(0~255 输入) vs 官方 ONNX max 7.15e-6；折入版 vs PyTorch max 5.26e-6；全部 argmax 8/8，均 <1e-5 |
| 合规检查 | opset 9、固定 `[1,3,128,128]`→`[1,2]`、无 MatMul；算子含 `AveragePool×3`（均为 optimal 配置）、`GlobalAveragePool×2`；唯一 issue：`Conv_111`（conv6_dw）kernel `[8,8]` > 5×5 |
| 推理示例 `assets/docs/face.jpg` | `real`，logit_diff=7.8342，p_real=0.9996；YuNet bbox 检出 1 张脸 |
| 评估（方案 A val 各 100 张） | AUC=0.8090；默认阈值 0.0：ACER=0.2800（APCER=0.0900，BPCER=0.4700，bal_acc=0.72）；阈值扫描最优：thr=-4.1262，ACER=0.2750；折入 /255 版与官方 ONNX 指标一致 |
| 校准集 | 400 张，live 200 / spoof 200（混合 1:1）：live 为 `uniface/calibration` 同批 200 张 1600×1300 座舱 NIR 原图（130 all91 + 70 train729）；spoof 从 `uniface/test_pic/anti-spoof` 抽取 `printouts` 67 + `cut-out-printouts` 67 + `replay` 66（seed=20261228，按 9 个视频/类分层轮询、YuNet det≥0.5，11 帧无脸跳过并补抽）。均按 facenox 口径 YuNet bbox → 1.5 倍反射裁剪 → letterbox 128 RGB；原图备份：`calibration_originals/live/` 全量 1318 张 + `calibration_originals/spoof/` 200 张校准图，另补入未参与校准的 381 张攻击原图（共 581 张，与源字节一致） |
| 原图推理评估（1899 张） | live 1318 + spoof 581（全部现有 anti-spoof 攻击帧：printouts 196 / cut-out-printouts 159 / replay 226）；默认阈值 0：混淆矩阵 `[[1088,230],[74,507]]`，Accuracy 83.99%、APCER 12.74%、BPCER 17.45%、ACER 15.09%、AUC 0.9097；其中未参与校准的 381 张 spoof 子集 APCER 15.75%（60/381），校准 200 张子集 APCER 7.00%（14/200）；30 张攻击帧 YuNet 未检出人脸，按 auto 回退整图 |
| OVM 阶段一 | 81 层 qfnodes；SE 分支（GlobalAveragePool×2/Mul/Sigmoid/Relu）与 PRelu/BN/Gemm/3 级 AveragePool 被 NPUC 接受；输出层 80 做最小修补（导出 `cw=q,16,-1,17`、`co/cb=q,16,0,16` → `cw=q,16,3,13`、`co/cb/cbo=q,16,4,12`，±8；400 张校准图 ONNX logits absmax：live 4.0375 / spoof 7.7893，均在 ±8 内）；最终剩余 44 个窄量程中间层未 patch；`SWFB=0`（全部 HW） |
| OVM 交付件 | `minifasnet_v2se.ovm` 1,137,928 字节，MD5 `ada6c59b7aa21deffd4dd8bf4b4ec900`；qfnodes MD5 `16388a725e9e2456de404eedfb61fd43`（2026-12-28 AveragePool 改写后重跑） |
| 模拟器输出 | 单帧：输出 `(1,2,1,1)`，恰好 2 通道，与 ONNX logits 最大绝对差 0.0479（argmax 一致）；全部 400 张校准图（live 200 + spoof 200）：形状 `[1,2,1,1]`，最大绝对差 0.1895（p50 0.0384、p95 0.1306），argmax 一致 397/400（live 198/200、spoof 199/200；3 个翻转均为阈值附近临界样本） |
| PPA | NPU 0.006401 s + SW 0.004100 s = 0.010501 s/帧（95.232 FPS）；0.372 GOPs/帧；7.639 MB/帧；2.836 mW@1FPS；81 节点（HW 82，SW/SIMD/SWFB 均 0，Post-process 节点 1） |

## 6. 已知限制与风险

1. **数据集许可与口径**：方案 A 使用 `uniface/test_pic/CelebA_Spoof-mini`（CelebA-Spoof 衍生，仅限非商用研究用途）。该子集只有 `train/val` 两个划分、无官方 test，且图片为 112×112 已裁剪人脸；本报告按“整图作为人脸区域 + 1.5 倍反射裁剪 + letterbox”处理，与“整图 + YuNet bbox + 1.5 倍”口径不同，**不能与 README 自报 98.2% 或此前官方 test 100+100 实测 85.9% 直接横比**。本次实测 AUC 0.809、默认阈值 ACER 0.280 仅代表该子集与当前口径。
2. **域差异**：评估集 CelebA-Spoof 为可见光 RGB 数据；校准集在 live（uniface 同一批 200 张座舱 NIR 灰度原图）之外，加入了 200 张 anti-spoof 手机拍摄的可见光 RGB 攻击图（printouts/cut-out-printouts/replay）。facenox ONNX 在 200 张 NIR live 上判 real 163/200（37 张误拒）、在 200 张 spoof 上判 spoof 186/200，说明域差异真实存在；不可将 RGB 评估结果外推到 NIR 部署，且 anti-spoof 攻击图不代表座舱真实攻击分布。
3. **校准集组成与余量（高风险）**：当前 400 张为 live:spoof = 1:1，但 live（NIR 座舱）与 spoof（手机可见光）来自不同域；spoof logits absmax 达 **7.789**，已接近输出层修补后的 ±8 上限（余量仅约 2.7%），若后续数据 logits 超过 ±8 需调大 `PATCH_TARGETS[80].target_co_n`。最终 qfnodes 仍有 44 个窄量程中间层未 patch，端到端在 400 张上 argmax 一致 397/400；后续有座舱真实 attack 数据后必须重跑 `prepare_spoof_calibration.py`、`run_ovm_stage1.py` 并复核层号/量程。
4. **NPUC 编译警告（未阻断，但需关注）**：
   - `Conv_111 is Not Optimal: Conv even-sized kernel is not supported: will be promoted to next odd-sized kernel`（conv6_dw 为 8×8 depthwise，提升为 9×9；仍在 HW 上执行）；
   - 原先的 `GlobalAveragePool_32 Not Optimal` 警告与 `SWFB=1` 已通过将 GAP_32 等价替换为 3 级 optimal AveragePool 消除（当前 `km_swfb=0`、`km_hw=82`）。
   - OVM 已生成，模拟器误差最大 0.1895（argmax 397/400 一致），但板端精度与延迟仍待实机确认。若精度不可接受，需另行评审替代方案（如拆分 8×8 kernel、调整网络或换模型），本轮未擅自改网络结构。
5. **输出层量化修补**：混合校准导出的第 80 层 `FULLYCONNECTED` 为 `cw=q,16,-1,17`、`co/cb=q,16,0,16`（±0.5），而 400 张校准图 ONNX logits absmax 为 live 4.0375 / spoof 7.7893；已按 `in.n+cw.n-co.n=16`（`in.n=15`）把 `cw` 放宽到 `q,16,3,13`、`co/cb/cbo` 放宽到 `q,16,4,12`（±8）并二次 `resolve_q` 验证保留（节点 +2 后输出前层 77→79、输出层 78→80）。若后续更换校准集或模型结构，需重新确认层号与量程。
6. **NPUC 多帧一次性 `ovm.sim`**：本机一次喂多帧会报 `Failed in cnn_load!`，`verify_ovm_sim.py` 改为逐帧调用单帧模拟；单帧 `run_ovm_stage1.py --stages simulate` 正常。
7. **未做**：座舱域微调训练、板端实机推理、量化前后精度标定（当前仅 ONNX FP32 与 OVM 模拟器对比）。预处理/后处理/裁剪/标签契约已按后续微调可复用方式独立封装。
