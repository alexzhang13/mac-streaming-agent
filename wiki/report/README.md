# TinyJarvis LaTeX Report (Overleaf-Style)

This directory is a self-contained Overleaf-compatible LaTeX project drafting the **TinyJarvis** research paper (~6-page main body + consolidated Appendices A–F).

## Structure

- `main.tex` — Root document (`pdfLaTeX` / `tectonic`, standard TeX Live / Overleaf packages only).
- `references.bib` — BibTeX bibliography.
- `sections/`
  - `01_intro.tex` — **Section 1: Introduction**
  - `02_related_work.tex` — **Section 2: Related Work**
  - `03_streaming_rag.tex` — **Section 3: Long-Running Agents with StreamingLLM and RAG** (always-on multi-turn streaming framing, Figma architecture Figure 1, long-horizon multi-turn ablation table & figure vs. full-context ReAct)
  - `04_laptop_harness.tex` — **Section 4: Managing Harness Usage on the Laptop** (continuous-operation constraints & zero-root Apple IOKit telemetry, laptop OCR/environment abstraction with Figma Figure 3, five-strategy adaptive policy effectiveness & live dwell shares, and custom Metal / M5 NAX kernels for fixed-capacity KV caches)
  - `06_conclusion.tex` — **Section 5: Conclusion** (summary, limitations, outlook)
  - `07_appendix.tex` — **Appendices A–F** (extended long-horizon ablations & context sweep, M4 Pro contention Exps. 1–6, zero-root telemetry provenance & live dwell/fan-silence traces, custom Metal/NAX/3-regime runtime studies, desktop environment & Vision OCR Pareto benchmarks, and artifact reproducibility guide)
- `figures/` — Self-contained PNG figures, including Figma-authored architecture diagrams (`fig_arch_streaming_rag.png`, `fig_arch_laptop_env.png`) and experiment figures synced from `experiments/`.

## Building Locally or Uploading to Overleaf

1. Compile locally with `tectonic` (compiled PDF is gitignored):
   ```bash
   cd wiki/report && tectonic main.tex
   ```
2. Or zip `wiki/report/` and upload to Overleaf (`New Project -> Upload Project`), setting `main.tex` as the main document with compiler **pdfLaTeX**.
