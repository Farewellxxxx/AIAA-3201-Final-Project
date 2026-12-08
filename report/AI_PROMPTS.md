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


## Efficient-model promotion (December8,2026)

The team selected the four-step distilled-feature + GPU variant as the official
Part3 implementation. OpenAI Codex assisted with task-feature distillation,
tensor-resident geometry, controlled accuracy/latency comparisons, portable CLI
integration, checkpoint packaging and regression checks. Published automatic
checks accompany the results; the authors retain responsibility for reviewing
course submissions. The existing school-run PDF remains a historical report.

Representative instruction: “帮我把四步蒸馏+gpu这个模型上传到github作为正式的part3模型”.
