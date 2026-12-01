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

# Native zero-alloc Metal runtime & 3-regime SubAgentRouter figures (Exps 7-8)
cp "${REPO_ROOT}/experiments/metal_kernels/results/phase3_comparison.png" "${FIG_DIR}/fig7_native_metal_baselines.png"
cp "${REPO_ROOT}/experiments/metal_kernels/results/phase3_subagents_scaling.png" "${FIG_DIR}/fig8_subagent_router_scaling.png"

# Fixed-budget Ring KV & multimodal 4B+Vision trajectories (Exp 9)
cp "${REPO_ROOT}/experiments/metal_kernels/results/streaming_trajectory_8k_16k_32k.png" "${FIG_DIR}/fig9_fixed_kv_ring_trajectory.png"
cp "${REPO_ROOT}/experiments/benchmarks/results/e2e_4b_16k_stat/e2e_4b_16k_stat_trajectory.png" "${FIG_DIR}/fig10_e2e_4b_vision_16k_trajectory.png"

# 6-way BF16 ablation + Ollama/llama.cpp baselines (Exp 10)
cp "${REPO_ROOT}/experiments/benchmarks/results/bench_6way_bf16_16k/fig_6way_bf16_16k.png" "${FIG_DIR}/fig11_6way_bf16_16k.png"

# Long-horizon 60K multi-turn trajectory (Exp 11)
cp "${REPO_ROOT}/experiments/benchmarks/results/bench_60k_multiturn/fig_60k_multiturn.png" "${FIG_DIR}/fig12_60k_multiturn.png"

echo "Synced $(ls -1 "${FIG_DIR}"/*.png | wc -l | tr -d ' ') figures into ${FIG_DIR}"
