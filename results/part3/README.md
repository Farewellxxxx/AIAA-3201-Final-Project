> 本目录为原 SAM 版本历史结果；正式蒸馏模型见 [results/part3_efficient](../part3_efficient/README.md)。

# Part 3 recorded results — UniDepthV2

主方法和解读见 [docs/part3.md](../../docs/part3-sam-archive.md)，运行入口见 [part3/README.md](../../part3/README.md)。
这里保存既有实验记录；新的复现输出写到被忽略的 `outputs/`，不会覆盖这些发布记录。

| 文件 | 内容 |
|---|---|
| `test_summary.json` | 654张NYU的全局、局部、边界、保护区和位移诊断 |
| `selected_fm_13.csv` | 最终模型逐图结果，id为0基索引 |
| `test_base.csv` | 完全相同输入／协议的冻结基础模型 |
| `selected_*.csv` | 位移回归、继续回归、FM、无匹配控制、无SAM等种子结果 |
| `transfer_*.csv`, `transfer_summary.json` | 同一FM权重直接作用于raw/calibrated UniDepth的固定参数迁移 |
| `analysis.json` | 3个种子和215个场景的1000次bootstrap统计 |
| `checkpoint_audit.json` | 同初始化和所选检查点、SHA256 |
| `course_protocol_check.json` | 与原课程指标实现交叉检查 |
| `pipeline_benchmark.json` | 后处理时间／显存，明确排除UniDepth推理与I/O |
| `precision_audit.json` | 缓存FP16几何条件的开发集数值审计 |
| `figures/` | 方法图、边界对比、真实位移和背景虚化应用 |
| `dynamic_feedback/` | 未采用的动态反馈版本记录、对照和逐步曲线 |

不要把 JSON 中的测试批量执行时间当作包含预训练主干的端到端延迟。
静态FM相对基础模型有小幅边界提升；相对同表示的回归额外收益较小，不能归因于FM全部有效。
动态版本未超过旧版，不作为最终模型。报告既保留改善，也保留无改善的对照。
