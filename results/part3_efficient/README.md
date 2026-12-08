# 正式 Part 3 四步蒸馏＋GPU：冻结发布记录

正式模型 `four_13_gpu` 对应源实验的 `four_13`（GPU）行。
`four_13_cpu`、`single_13`、`original_recomputed` 分别是CPU实现、单步和原SAM对照。

[方法](../../docs/part3.md) · [运行命令](../../part3/README.md) ·
[21页比较附录](figures/part3_efficient_refinement_results.pdf) ·
[模型清单](../../part3/assets/main_model.json)

| 文件 | 内容 |
|---|---|
| `test_summary.json`, `test_*.csv` | 654图全局、边界、保护区和位移指标 |
| `test_four_13.csv` | 正式主模型逐图结果 |
| `analysis.json` | 三个头种子及215场景、1000次bootstrap |
| `benchmark*.json` | 同一5060Ti的RGB到最终深度时间、参数、显存 |
| `checkpoint_audit.json` | 所选检查点和SHA256 |
| `course_protocol_check.json` | 原课程指标交叉核对 |
| `distillation_audit.json` | 开发集SAM特征模仿误差 |
| `base_precision_audit.json` | GPU统计导致的基础深度浮点差异 |
| `inference_parity.json` | 原实验无SAM推理复现 |
| `checks.json`, `final_verification.json` | 数值约束、原模型保留及原实验环境 |
| `figures/` | 流程、取舍、固定案例、完整比较附录 |

不混用5060Ti与A6000结果。三个头种子都出现Canny F1损失，不声称无损压缩。
这是冻结实验记录；新运行写入被Git忽略的 `outputs/part3_efficient/`。
