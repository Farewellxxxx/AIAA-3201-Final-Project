# Report versions

`Project3_Final_Report.pdf` and its LaTeX sources (`main.tex` and included sections)
now describe our **distilled four-step GPU pipeline (Ours; CLI model `four_13_gpu`)** evaluated
end-to-end on the **unified school RTX A6000 node** alongside all five controlled PR #5
ablations (online-SAM reference, mask-free, unadapted head, CPU geometry, and
1-step base across three head seeds, plus archived online-SAM regression controls) as well
as Part 1 stereo and Part 1–2 video results.

- **Official method & commands:** [docs/part3.md](../docs/part3.md) · [part3/README.md](../part3/README.md)
- **Unified school RTX A6000 data:** [results/school_a6000/](../results/school_a6000/)
  (`nyu_efficient/`, `analysis_efficient/`, `efficiency_efficient/`, plus historical online-SAM records in `nyu/`, `analysis/`, `efficiency/`)
- **Team RTX 5060 Ti development comparison appendix (21 pages, supporting evidence only):**
  [results/part3_efficient/figures/part3_efficient_refinement_results.pdf](../results/part3_efficient/figures/part3_efficient_refinement_results.pdf)
