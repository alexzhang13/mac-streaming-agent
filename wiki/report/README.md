# TinyJarvis LaTeX Report (Overleaf-Style)

This directory is a self-contained Overleaf-compatible LaTeX project drafting the TinyJarvis research report.

## Structure

- `main.tex` — Root document (`pdfLaTeX`, standard TeX Live / Overleaf packages only).
- `references.bib` — BibTeX bibliography.
- `sections/`
  - `01_intro.tex` — Introduction (intentionally left empty for drafting).
  - `02_related_work.tex` — Related Work.
  - `03_design.tex` — Designing TinyJarvis (architecture + key profiling findings that shape the agent design).
  - `04_experiments.tex` — Main Experimental Evaluation (Experiments 1–6 adaptive study + Experiments 7–8 zero-alloc native Metal runtime & 3-regime sub-agent router benchmarked against Stock MLX, `llama.cpp 1.1.0`, and Ollama 0.40).
  - `04b_longhorizon_ablation.tex` — Long-horizon ablation against a full-context ReAct agent on the M5: EMemBench, ProAgentBench, Vending-Bench, the memory/decode profile, and a controlled context sweep (figures fig23–fig26; source in `experiments/benchmarks/streaming_suite/paper_*.py`).
  - `05_discussion.tex` — Discussion.
  - `06_conclusion.tex` — Limitations, Future Work, and Conclusion.
  - `07_appendix.tex` — Appendices A–D (zero-root telemetry & early profiling probes, environment & screen observation architecture, local Apple Vision OCR & sensing benchmarks, reproducibility guide).
- `figures/` — Self-contained PNG figures synced from `experiments/study/figures/`, `experiments/env/results/`, and `docs/diagrams/`.

## Uploading to Overleaf

1. (Optional) Refresh figures after re-running any experiment:
   ```bash
   bash wiki/report/sync_figures.sh
   ```
2. Zip the `wiki/report/` directory and upload it to Overleaf (`New Project -> Upload Project`), setting `main.tex` as the main document with compiler **pdfLaTeX**.
