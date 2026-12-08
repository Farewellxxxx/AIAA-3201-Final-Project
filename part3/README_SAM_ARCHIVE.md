> **历史对照：原在线 SAM 版本。当前正式 Part 3 为[四步蒸馏＋GPU](README.md)。**

# Part 3 — UniDepthV2 boundary-aware geometric Flow Matching

最终模型是 **UniDepthV2 ViT-S → 训练集全局校准 → 冻结四步修复器 → SAM 辅助静态几何 FM**。
主模型 `fm_13`，NFE=1，强度=1。方法、结果、负结果和范围说明见 [Part 3 报告](../docs/part3.md)。
这里提交项目训练的轻量修复权重；不提交 UniDepth/SAM 权重、NYU 数据或全量预测缓存。

## 安装

Part 3 使用独立环境，避免更改 Parts 1/2 的环境。实测 Python 3.10.20。

```bash
python3.10 -m venv .venv-part3
source .venv-part3/bin/activate
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r part3/requirements.txt
```

CUDA wheel 要与实际显卡／驱动兼容；上面是本次 RTX 5060 Ti 环境。Part 3 推理／训练要求 CUDA。
`python part3/run.py legacy-check` 的物理／数值检查可在 CPU 运行。

复用 Part 2 下载的 NYU 和 UniDepth 代码／模型（根目录 `scripts/download.py` 使用 Python3.11+）：

```text
data/nyu/nyu_depth_v2_labeled.mat
data/nyu/splits.mat
third_party/UniDepth/
checkpoints/unidepth-v2-vits14/
```

本轮 UniDepth 源码 commit `8d8cfe4c7ee15297099983607febf0d4f32eb3d6`；
模型 `model.safetensors` SHA256 为 `93705cb3295dd7476b44911b8a55f5215bf74e8d5eccd27cecdb1b338270a648`。
SAM 依赖准备：

```bash
git clone https://github.com/facebookresearch/segment-anything.git third_party/segment-anything
git -C third_party/segment-anything checkout dca509fe793f601edb92606367a655c15ac00fdf
mkdir -p checkpoints
curl -L https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth -o checkpoints/sam_vit_b_01ec64.pth
```

SAM 权重 SHA256：`ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912`。
官方模型及数据依各自许可使用；本项目的后处理没有修改这些 foundation 权重。

## 初始化与单图推理

所有命令从仓库根目录运行。初始化将只读发布权重和配置复制到被 Git 忽略的运行目录，
不覆盖已有运行文件。要比较全新训练，请设置新的 `PART3_WORK_DIR`。

```bash
python part3/run.py init
python part3/run.py legacy-check
# RGB 应为480×640；先运行官方 UniDepthV2，再运行后处理。
python part3/run.py legacy-infer --rgb image.png --output outputs/part3/depth.npy
# 复用已经保存的原始米制深度，省去 UniDepthV2 前向。
python part3/run.py legacy-infer --rgb image.png --depth raw_unidepth.npy --output outputs/part3/depth.npy
# 可选：使用已有 SAM 分区，NPZ 中键名 sam_labels。
python part3/run.py legacy-infer --rgb image.png --depth raw_unidepth.npy --labels regions.npz --output outputs/part3/depth.npy
```

RGB、原始深度和分割必须来自相同图像、同样的像素排列。输出是 float32 米制深度。
可选 `--model continued_13`、`rollout_13`、`nosam_fm_13` 对比位移回归、无 FM 匹配、无 SAM。
`--source raw` 为同一 FM 直接作用于原始 UniDepth 的迁移模式；默认 `recurrent` 是最终方案。
固定权重、split、尺度与开发集选择分别在 `weights/` 和 `assets/`，权重 SHA256 见 manifest。

## NYU 量化复现

```bash
# 用本轮官方 RGB-only 路径生成全部1449张的原始 UniDepth 缓存。
python part3/predict_unidepth.py --split all
# 默认比较原始模型、校准、冻结基础模型、位移回归、FM、无匹配控制和无SAM。
python part3/run.py legacy-evaluate --save-predictions
# 只运行一小部分检查入口；不能当作654张测试结果。
python part3/run.py legacy-evaluate --models raw base fm_13 --limit 4 --output outputs/part3/smoke_eval
# 同一FM权重的直接原始深度迁移，禁止重新拟合测试尺度。
python part3/run.py legacy-evaluate --models raw fm_13 --source raw --output outputs/part3/transfer_raw
```

完整新评估输出在 `outputs/part3/evaluation/reproduced/`；`summary.json` 记录是否覆盖全部654张。
指标与原课程实现交叉检查。`--save-predictions` 会保存大量浮点数组，请预留空间。
仓库中的 `results/part3/` 是原实验记录，与新生成目录明确分开。

可通过环境变量复用已有资源：

| 变量 | 默认值 | 说明 |
|---|---|---|
| `NYU_DATA_DIR` | `data/nyu` | 包含MAT和splits.mat |
| `PART3_RAW_DIR` | `outputs/part3_raw` | `0000.npy` 或旧格式 `0000.npz`（键 `u`）；可显式指向已有Part2缓存 |
| `PART3_LABELS_DIR` | `outputs/part3/sam_labels` | 可选SAM分区缓存，NPZ键 `sam_labels` |
| `PART3_WORK_DIR` | `outputs/part3` | 新几何缓存、目标、权重副本和评估结果 |
| `PART3_BASE_WORK_DIR` | `outputs/part3_base` | 基础修复器重新训练输出 |
| `SAM_SOURCE` / `SAM_WEIGHT` | 上述SAM路径 | 外部SAM来源 |
| `UNIDEPTH_SOURCE` / `UNIDEPTH_CHECKPOINT` | 上述UniDepth路径 | 外部UniDepth来源 |

不要把不同模型、分辨率或预处理产生的原始缓存混在同一个目录。Part 3 数字来自本轮 Linux/RTX5060Ti
复现；Part 2 的 Windows/RTX4050 原始结果保留不变，略有数值差异。

## 重新训练

发布的冻结基础权重足以训练边界模块，无需重新训练 UniDepth/SAM。

```bash
# 建议使用全新输出目录，避免复用旧日志或几何缓存。
export PART3_WORK_DIR="$PWD/outputs/part3_retrain"
python part3/run.py init
python part3/run.py legacy-prepare
python part3/run.py legacy-teacher train
python part3/run.py legacy-train --updates 1500
python part3/run.py legacy-select
python part3/run.py legacy-evaluate --save-predictions
```

`prepare` 只读取 RGB、原始预测和分割；`teacher train` 才读取训练 GT。训练包含3个种子的
回归、继续回归、FM、无匹配控制及主种子的无SAM对照，不能用测试集重新选超参数。
`select` 仅用156张开发图冻结步数和强度。随机种子已固定，但不承诺不同硬件下逐位相同。

可选重新训练更早的基础修复器：

```bash
python part3/run.py base-train --steps 3000
```

其输出位于 `outputs/part3_base`；原来的递归模型在开发集选择了 step2000，最终使用4步、强度1。
默认边界训练继续读取发布的冻结基础权重；如要换用重训基础，请将选定的 `recurrent_13.pt`
复制到**新**边界运行目录的 `references/base_recurrent_13.pt`，并重新生成几何缓存和训练目标。
基础训练算法、损失和原配置也随仓库提供；没有隐含的测试集尺度拟合。

## 目录

```text
part3/run.py                 初始化、单图推理、训练、选择和测试入口
part3/predict_unidepth.py     官方UniDepthV2 RGB-only缓存生成
part3/boundary_transport/    最终静态几何FM和匹配对照
part3/base_training/         更早的基础深度修复器训练
part3/dynamic_feedback/      未采用动态反馈版的可选训练和评估代码
part3/assets/                固定split、尺度、配置和开发集选择
part3/weights/               项目训练的轻量权重及SHA256
results/part3/               原实验逐图CSV、统计、图和负结果
```

这部分是课程 Part 3 的代码与实验整理，不替代最终6–8页CVPR报告，也不改变Part1/2视频任务。

## 可选动态反馈对照（不是最终模型）

在完成静态几何缓存和训练目标准备后，可复现未采用的动态实验：

```bash
python part3/run.py dynamic-train --updates 1500
python part3/run.py dynamic-select
python part3/run.py dynamic-evaluate
```

它共享发布的位移回归初始化，比较静态扰动路径、动态线性路径、动态扰动路径和无匹配迭代控制，
三个种子。默认输出为 `outputs/part3_dynamic`，可用 `PART3_DYNAMIC_WORK_DIR` 改变。
动态结果并不支持替换主模型；没有把动态权重设为默认，也没有加入GRPO或DepthFM依赖。
