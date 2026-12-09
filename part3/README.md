# Part 3 正式模型：UniDepthV2＋四步蒸馏＋GPU

正式模型 **`four_13_gpu`**：RGB → UniDepthV2 → 固定训练集尺度 → 冻结四步修复器 →
小型SAM任务特征学生 → GPU几何 → 一次FM位移修正。
默认 `four_13.pt`、共享 `student.pt`、种子13、强度 **0.5**。
四步指基础修复器，FM只有一次速度评估。**正式推理不加载SAM、不需要分割标签。**

[方法与结果](../docs/part3.md) · [模型清单](assets/main_model.json) ·
[权重SHA256](weights/efficient/manifest.json) · [完整实验](../results/part3_efficient/README.md) ·
[原在线SAM历史入口](README_SAM_ARCHIVE.md)

## 安装

独立环境实测 Python3.10.20、PyTorch2.7.1+cu128、RTX5060Ti16GB。CUDA wheel需适合本机驱动。

```bash
python3.10 -m venv .venv-part3
source .venv-part3/bin/activate
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r part3/requirements.txt
```

项目训练的轻量权重已随Git提供。RGB完整推理还需Part2的 `third_party/UniDepth/` 和
`checkpoints/unidepth-v2-vits14/`；评分需 `data/nyu/nyu_depth_v2_labeled.mat`、`splits.mat`。
来源和校验值见 `resources.lock.json` 与历史入口。**仅重建训练教师或运行原SAM对照时才需SAM源码和权重。**

## 正式推理与评分

命令从仓库根运行，RGB与原始深度均为480×640，输出float32米制深度。

```bash
python part3/run.py init
python part3/run.py check
python part3/run.py check --gpu
python part3/run.py infer --rgb image.png --output outputs/part3_efficient/depth.npy
# 复用原始UniDepthV2深度；--depth与--raw等价。
python part3/run.py infer --rgb image.png --depth raw.npy --output outputs/part3_efficient/depth.npy
python part3/predict_unidepth.py --split test
# 默认raw、GPU基础深度和正式four_13；无SAM依赖。
python part3/run.py evaluate --save-predictions
python part3/run.py evaluate --models four_13 four_13_cpu four_37 four_73
# 4图仅检查入口，不能当作完整654图成绩。
python part3/run.py evaluate --limit 4 --output outputs/part3_efficient/smoke
# 默认在独立进程计时raw与正式GPU模型，包含完整RGB到深度流程。
python part3/run.py benchmark
```

初始化核验发布权重SHA256，只复制不存在的文件，不覆盖已有实验。
正式结果位于 `outputs/part3_efficient/evaluation/reproduced/`；发布记录在 `results/part3_efficient/`。
新运行应使用独立目录，避免混用重训权重、不同预处理或不同硬件的缓存。
`--save-predictions` 需要较多空间；JSON注明是否完整覆盖654张。
`--ids-file IDS.json` 可指定唯一的官方测试ID列表进行分片诊断。

## 重训正式分支

学生仅模仿639张训练图上的SAM任务特征，不直接用GT监督；位移目标和头训练使用训练GT。
基础修复器、UniDepth和SAM均冻结。SAM只在这里生成教师，不进入正式部署。

```bash
export PART3_WORK_DIR="$PWD/outputs/part3_teacher_retrain"
export PART3_EFFICIENT_WORK_DIR="$PWD/outputs/part3_efficient_retrain"
python part3/run.py init
python part3/predict_unidepth.py --split all
# 先按历史入口准备SAM；train-dev仅为795张官方训练/开发图。
python part3/run.py legacy-prepare --split train-dev
python part3/run.py teacher train
python part3/run.py prepare --kinds four
python part3/run.py train --kinds four --student-updates 3000 --head-updates 1500
python part3/run.py select --kinds four
python part3/run.py evaluate --models raw base four_13 four_37 four_73
```

学生训练3000次后共享冻结，头种子13/37/73各适配1500次。
24张固定开发图选检查点，完整156张开发图选强度，测试集不重新选择模型。
最近SAM距离缓存会自动补齐。不同硬件不保证逐位相同。

## 历史与实验对照

```bash
python part3/run.py legacy-infer --rgb image.png --depth raw.npy --output outputs/legacy.npy
python part3/run.py legacy-evaluate --models raw base fm_13
python part3/run.py legacy-check
# 单步不是正式模型，保留作速度/质量对照。
python part3/run.py infer --kind single --rgb image.png --depth raw.npy --output outputs/single.npy
python part3/run.py evaluate --models four_13 single_13
# 有SAM资源时测所有分支。
python part3/run.py benchmark --methods raw original nosam_original four_cpu four_gpu single_gpu
```

单步重训可使用 `prepare --kinds four single`、`prepare teachers`（仅训练图的单步位移目标）、
`train --kinds four single`、`select --kinds four single`。
原SAM训练使用 `legacy-prepare/legacy-teacher/legacy-train/legacy-select`。
原动态实验仍为 `dynamic-*`，基础修复训练为 `base-train`。
学校A6000七方法脚本已固定为 `legacy-evaluate`，不随正式默认切换而静默改变方法。

## 路径与报告版本

| 变量 | 默认值 | 用途 |
|---|---|---|
| `PART3_EFFICIENT_WORK_DIR` | `outputs/part3_efficient` | 正式权重副本、GPU基础缓存、新结果 |
| `PART3_WORK_DIR` | `outputs/part3` | 历史权重、SAM训练教师和历史结果 |
| `PART3_RAW_DIR` | `outputs/part3_raw` | 原始UniDepth NPY或旧NPZ键 `u` |
| `NYU_DATA_DIR` | `data/nyu` | 数据与划分 |
| `UNIDEPTH_SOURCE` / `UNIDEPTH_CHECKPOINT` | Part2路径 | 外部主干 |
| `SAM_SOURCE` / `SAM_WEIGHT` | 历史SAM路径 | 仅教师生成和原SAM对照 |

数据、全量缓存、foundation权重与驱动库不进入Git。
正式课程报告 [report/Project3_Final_Report.pdf](../report/Project3_Final_Report.pdf) 已统一更新为学校 RTX A6000 上的官方模型 `four_13_gpu` 全量实验结果；RTX 5060 Ti 开发期 21 页比较附录仅作为补充记录，详见 [报告版本](../report/README.md)。
