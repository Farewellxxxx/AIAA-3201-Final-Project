# AI-Use Disclosure and Prompt List

In accordance with the AIAA 3201 Course AI Policy (*"Allowed and encouraged with proper citations and prompt list"*), this document records the scope of AI assistance and representative prompts used during the reproduction, reporting, and final verification phases of Project 3. External datasets, pretrained foundation models, and scientific methods are cited separately in the report bibliography and `THIRD_PARTY_NOTICES.md`.

## Team Ownership and Verification

All technical decisions, experimental protocols, and final deliverables were directed and verified by the authors (Wenhan Xu and Yongru Chen):
- Defined the Part 1–3 implementation scope, selected Direction C (mask-guided boundary transport) atop UniDepthV2 ViT-S, and developed/trained the Part 3 refinement weights prior to the unified school-node evaluation.
- Enforced the exact course evaluation protocols across Middlebury `trainQ`, all 654 official NYU Depth V2 test images (with zero test-set scale alignment), and the 70-frame official `davis_rollercoaster.mp4` sequence.
- Reviewed all controlled ablations, scene-level bootstrap intervals, negative/neutral findings (e.g., FM vs. matched displacement regression), computational cost trade-offs, and final submission artifacts.

## AI Tools and Scope of Assistance

- **OpenAI Codex:** Assisted with experiment planning, preparing the school RTX A6000 environment, running unified inference and paired ablations with the team's frozen checkpoints, writing evaluation/plotting/packaging scripts, and producing the initial English draft of the report.
- **Antigravity:** Assisted with auditing all deliverables against the Project 3 instruction PDF and course syllabus, unifying the repository `README.md`, polishing the English academic prose of the LaTeX manuscript (without altering any measured metrics, equations, or conclusions), and verifying the compiled 8-page CVPR PDF layout.

## Representative User Prompts

The representative excerpts below are recorded in their original language (Chinese), followed by concise English descriptions.

1. **School GPU setup & sanity check (OpenAI Codex):**
   “在学校 GPU 上把环境和 SAM 权重准备好，先拿 4 张 NYU 测试图跑通原始 UniDepthV2 和队友的方法。”
2. **Deliverable & protocol audit (Antigravity):**
   “对照 Project 3 的要求 PDF 核查仓库、报告和提交包，列出已完成项、未达标项及可改进之处，判断是否可以直接提交。”
3. **README cleanup & academic polishing (Antigravity):**
   “优化根目录 README.md，并对最终英文报告做学术语言润色（保持原有数据与页数要求不变），重新编译核查后推送到 GitHub。”

## English Descriptions

1. Prepare the school RTX A6000 environment and SAM weights, and validate untouched UniDepthV2 alongside the team's Part 3 method on four NYU test images.
2. Audit the repository, report, and submission archive against every requirement in the Project 3 instruction PDF to identify any gaps or weaknesses before submission.
3. Unify the root `README.md`, polish the academic English of the final CVPR report while preserving all experimental numbers and the 6–8 page limit, recompile, verify, and push to GitHub.


## Efficient-model promotion and unified A6000 final report (December 8–9, 2026)

The team selected the four-step distilled-feature + GPU variant (`four_13_gpu`) as the
official Part 3 implementation. OpenAI Codex assisted with task-feature distillation,
tensor-resident geometry, controlled accuracy/latency comparisons on RTX 5060 Ti,
portable CLI integration, checkpoint packaging, and regression checks. Antigravity
assisted with syncing the released distilled weights onto the school RTX A6000 node,
running the unified 654-image evaluation and isolated 6-method latency/memory benchmark
on the exact same cached A6000 raw UniDepthV2 predictions (including three-seed online-SAM
and distilled controls), rendering the 8-column qualitative figure with raw UniDepthV2
and edge overlays, integrating the new architecture figure, refactoring the CVPR report
tables/text within the 8-page limit, and repackaging `depth_results.zip`.

Representative instructions:
- “帮我把四步蒸馏+gpu这个模型上传到github作为正式的part3模型”
- “重构消融实验并补全图四加入原始 UniDepth 及 raw edges，替换为新的蒸馏 GPU 架构图，在学校 A6000 上统一重跑并更新最终报告和提交包”
