#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
FIG_DIR="${REPO_ROOT}/wiki/report/figures"
mkdir -p "${FIG_DIR}"

# Main study figures (Exps 1-6)
cp "${REPO_ROOT}/experiments/study/figures/fig1_llm_baseline.png" "${FIG_DIR}/"
cp "${REPO_ROOT}/experiments/study/figures/fig2_interference_and_qos.png" "${FIG_DIR}/"
cp "${REPO_ROOT}/experiments/study/figures/fig3_pacing_pareto.png" "${FIG_DIR}/"
cp "${REPO_ROOT}/experiments/study/figures/fig4_memory_waterfall.png" "${FIG_DIR}/"
cp "${REPO_ROOT}/experiments/study/figures/fig5_thermal_mitigation.png" "${FIG_DIR}/"
cp "${REPO_ROOT}/experiments/study/figures/fig6_closed_loop_comparison.png" "${FIG_DIR}/"

# Environment flowchart & sensing benchmark figures (Appendices B-C)
cp "${REPO_ROOT}/docs/diagrams/env_pipeline_flowchart.png" "${FIG_DIR}/"
cp "${REPO_ROOT}/experiments/env/results/latency_breakdown.png" "${FIG_DIR}/env_latency_breakdown.png"
cp "${REPO_ROOT}/experiments/env/results/ocr_pareto.png" "${FIG_DIR}/env_ocr_pareto.png"
cp "${REPO_ROOT}/experiments/env/results/live_trace_efficiency.png" "${FIG_DIR}/env_live_trace_efficiency.png"

echo "Synced $(ls -1 "${FIG_DIR}"/*.png | wc -l | tr -d ' ') figures into ${FIG_DIR}"
