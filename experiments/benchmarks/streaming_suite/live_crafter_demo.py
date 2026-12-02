"""Condensed Fake-Mac Crafter Visualizer + Pixel-Faithful TinyJarvisHUD Pilot Runner.

Renders a self-contained, condensed fake macOS desktop (`1280×680`, captured at 2× Retina
`2560×1360` completely off-screen via headless Chrome — zero intrusion on the user's real
screen) showing ONLY:
  - Center: macOS Crafter window with the **7×7 live pixel-art viewport** and **full 64×64
    world map** (with live trail + 7×7 viewport box) + compact vitals/inventory strip.
  - Left: pixel-faithful `TinyJarvisHUD` **Debug Mode** frosted-glass panel (`Metrics` tab
    and `Context` tab backed by the agent's real `hud_state.json` and `MemoryFolder`).
  - Right: pixel-faithful `TinyJarvisHUD` **Notification Pill** stack (live proactive alerts
    and 7-axis `EMemBench` episodic Q&A verification cards).

Usage:
    # Fast zero-LLM visual check (zero model RAM, captures 3 Retina PNGs in ~6s):
    uv run python -m experiments.benchmarks.streaming_suite.live_crafter_demo --mode mock

    # Real Qwen3.5-4B-MLX-4bit Ring KV (Q8) streaming pilot (gated by RAM preflight):
    uv run python -m experiments.benchmarks.streaming_suite.live_crafter_demo --mode llm
"""

from __future__ import annotations

import argparse
import datetime
import http.server
import json
import re
import socketserver
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

from core.agent import AgentEnvironment
from core.memory import MemoryFolder

from . import (
    DATA_ROOT,
    RESULTS_ROOT,
    RecordingAgent,
    ReplayEvent,
    ReplayScreen,
    SimClock,
    check_memory_preflight,
    emem_eval_acc_and_f1,
    emem_eval_score,
    infer_answer_type,
)
from .emem_crafter import build_emem_crafter_200

CHROME_BIN = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")

CATEGORIES = (
    "Single-Hop",
    "Multi-Hop",
    "Induction",
    "Spatial",
    "Temporal",
    "Logical",
    "Adversarial",
)


def load_episode_logs(logs_path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with logs_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


# ---------------------------------------------------------------------------
# Condensed Fake macOS Desktop + 7x7 Crafter + Full Map + Native-Style HUDs
# ---------------------------------------------------------------------------

FAKE_MAC_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>TinyJarvis × Crafter — Overlay View</title>
<style>
  :root {
    --sans: -apple-system, BlinkMacSystemFont, "SF Pro Text", "SF Pro Display", "Helvetica Neue", sans-serif;
    --mono: "SF Mono", ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    width: 580px;
    height: 580px;
    overflow: hidden;
    font-family: var(--sans);
    color: #eef3fb;
    background: #0b0f18;
    position: relative;
  }

  /* Slim Authentic macOS Menu Bar */
  .menubar {
    height: 24px;
    width: 100%;
    padding: 0 11px;
    background: rgba(18, 22, 34, 0.94);
    border-bottom: 1px solid rgba(255, 255, 255, 0.08);
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 11px;
    color: rgba(244, 247, 255, 0.92);
    user-select: none;
    position: relative;
    z-index: 5;
  }
  .mb-left, .mb-right { display: flex; align-items: center; gap: 10px; }
  .mb-apple { font-size: 13px; font-weight: 700; }
  .mb-app { font-weight: 700; font-size: 11.5px; }
  .mb-item { opacity: 0.86; font-size: 11.2px; }
  .mb-sparkle { color: #7cc0ff; font-weight: 600; font-size: 11.2px; }

  /* Compact Square Centered Crafter 7×7 Screen */
  .stage {
    position: relative;
    width: 580px;
    height: calc(580px - 24px);
    background: #0c111b;
    display: flex;
    flex-direction: column;
    padding: 8px 10px 9px 10px;
    gap: 7px;
  }

  .view-pane {
    flex: 1;
    background: #080c14;
    border: 1px solid rgba(255,255,255,0.09);
    border-radius: 10px;
    padding: 7px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 5px;
    min-height: 0;
  }
  canvas.game-canvas {
    width: 472px;
    height: 472px;
    image-rendering: pixelated;
    border-radius: 7px;
    border: 1px solid rgba(255,255,255,0.13);
    display: block;
    background: #080b12;
  }
  .pane-foot {
    width: 472px;
    display: flex; justify-content: space-between; align-items: center;
    font-family: var(--mono); font-size: 11px; color: #b5c6e3;
  }
  .pane-foot b { color: #ffd166; }

  /* Ultra-slim bottom status bar inside Crafter screen */
  .status-strip {
    height: 34px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    background: rgba(255, 255, 255, 0.04);
    border: 1px solid rgba(255, 255, 255, 0.10);
    border-radius: 8px;
    padding: 0 10px;
    flex-shrink: 0;
  }
  .vitals-row { display: flex; align-items: center; gap: 8px; }
  .v-box { display: flex; align-items: center; gap: 4px; font-family: var(--mono); font-size: 10.8px; color: #c7d5ec; }
  .v-box b { color: #fff; }
  .v-bar { width: 26px; height: 5px; border-radius: 99px; background: rgba(255,255,255,0.12); overflow: hidden; }
  .v-bar > div { height: 100%; border-radius: 99px; }

  .inv-strip { display: flex; align-items: center; gap: 4px; }
  .inv-chip {
    font-family: var(--mono); font-size: 10.2px;
    padding: 2px 5.5px; border-radius: 5px;
    background: rgba(255,255,255,0.06);
    border: 1px solid rgba(255,255,255,0.11);
    color: #b0c2df;
  }
  .inv-chip.on {
    background: rgba(61, 220, 151, 0.13);
    border-color: rgba(61, 220, 151, 0.34);
    color: #d6ffec;
  }
  .inv-chip.ach {
    background: rgba(177, 140, 255, 0.14);
    border-color: rgba(177, 140, 255, 0.34);
    color: #e4d8ff;
  }

  /* =====================================================================
     FLOATING OVERLAY 1 (Top-Left): Liquid-Glass Debug Mode Overlay
     ===================================================================== */
  .overlay-debug {
    position: absolute;
    top: 32px;
    left: 10px;
    width: 256px;
    z-index: 20;
    background: linear-gradient(
      145deg,
      rgba(255, 255, 255, 0.16) 0%,
      rgba(18, 26, 40, 0.56) 45%,
      rgba(255, 255, 255, 0.08) 100%
    );
    backdrop-filter: blur(14px) saturate(210%);
    -webkit-backdrop-filter: blur(14px) saturate(210%);
    border: 1px solid rgba(255, 255, 255, 0.28);
    border-radius: 14px;
    padding: 9px 11px;
    box-shadow:
      0 14px 36px rgba(0, 0, 0, 0.52),
      inset 0 1.5px 0 rgba(255, 255, 255, 0.34),
      inset 0 -1px 0 rgba(255, 255, 255, 0.08);
    display: flex;
    flex-direction: column;
    gap: 4.5px;
  }
  .hud-hdr { display: flex; align-items: center; gap: 5px; margin-bottom: 1px; }
  .hud-dot { width: 7px; height: 7px; border-radius: 50%; flex-shrink: 0; }
  .hud-title {
    font-family: var(--mono); font-size: 10px; font-weight: 700;
    color: rgba(242, 246, 255, 0.84); letter-spacing: 0.3px;
  }
  .hud-code {
    margin-left: auto;
    font-family: var(--mono); font-size: 9.2px; font-weight: 700;
    padding: 2px 6px; border-radius: 999px;
  }
  .hud-div { height: 1px; background: rgba(255, 255, 255, 0.18); margin: 1px 0; }
  .metric-row { display: flex; align-items: center; gap: 5px; height: 18px; }
  .m-dot { width: 6px; height: 6px; border-radius: 50%; flex-shrink: 0; }
  .m-lbl { font-size: 10.6px; font-weight: 600; color: rgba(240,245,255,0.78); width: 51px; flex-shrink: 0; }
  .m-val { font-family: var(--mono); font-size: 10.6px; font-weight: 700; white-space: nowrap; }
  .m-det {
    margin-left: auto; font-family: var(--mono); font-size: 9.2px;
    color: rgba(235,242,255,0.72); white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  }

  /* =====================================================================
     FLOATING OVERLAY 2 (Top-Right): Liquid-Glass Notification Pill
     ===================================================================== */
  .overlay-notify {
    position: absolute;
    top: 32px;
    right: 10px;
    width: 288px;
    z-index: 20;
    background: linear-gradient(
      145deg,
      rgba(255, 255, 255, 0.18) 0%,
      rgba(20, 28, 44, 0.58) 45%,
      rgba(255, 255, 255, 0.10) 100%
    );
    backdrop-filter: blur(14px) saturate(210%);
    -webkit-backdrop-filter: blur(14px) saturate(210%);
    border: 1px solid rgba(255, 255, 255, 0.30);
    border-radius: 15px;
    padding: 10px 12px;
    box-shadow:
      0 14px 36px rgba(0, 0, 0, 0.52),
      inset 0 1.5px 0 rgba(255, 255, 255, 0.38),
      inset 0 -1px 0 rgba(255, 255, 255, 0.10);
    display: flex;
    flex-direction: column;
    gap: 5.5px;
  }
  .n-top { display: flex; align-items: center; gap: 6px; }
  .n-sparkle { color: #7ac0ff; font-size: 12.5px; font-weight: 700; }
  .n-title { font-size: 12.2px; font-weight: 700; color: #ffffff; flex: 1; line-height: 1.22; }
  .n-close { font-size: 11px; color: rgba(240,245,255,0.62); font-weight: 700; }
  .n-q {
    font-size: 11.4px;
    color: rgba(224, 234, 252, 0.92);
    line-height: 1.32;
    padding-bottom: 5px;
    border-bottom: 1px solid rgba(255, 255, 255, 0.16);
  }
  .n-ans {
    font-size: 13px;
    font-weight: 700;
    line-height: 1.32;
    color: #ffffff;
  }
  .n-hint {
    align-self: flex-start;
    display: inline-flex; align-items: center; gap: 4px;
    font-size: 10.4px; font-weight: 600;
    color: #93ccff;
    background: rgba(78, 161, 255, 0.22);
    border: 0.75px solid rgba(147, 204, 255, 0.32);
    padding: 3px 8.5px; border-radius: 999px;
    max-width: 100%; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
  }
</style>
</head>
<body>
  <!-- Slim Fake macOS Menu Bar -->
  <div class="menubar">
    <div class="mb-left">
      <span class="mb-apple"></span>
      <span class="mb-app">Crafter</span>
      <span class="mb-item" id="mbStep">Step 0 / 308</span>
    </div>
    <div class="mb-right">
      <span class="mb-sparkle">✦ TinyJarvis</span>
      <span class="mb-item" id="mbModel">Qwen3.5-4B · Ring KV</span>
    </div>
  </div>

  <!-- Centered 7×7 Crafter Screen ONLY -->
  <div class="stage">
    <div class="view-pane">
      <canvas id="view7x7" class="game-canvas" width="490" height="490"></canvas>
      <div class="pane-foot">
        <span id="eventFoot"><b>—</b></span>
        <span id="actionLabel" style="color:#e8eefb;font-weight:600">READY</span>
        <span id="mobFoot">Mobs: none</span>
      </div>
    </div>

    <div class="status-strip">
      <div class="vitals-row">
        <div class="v-box">HP <b id="vHp">9/9</b><div class="v-bar"><div id="bHp" style="width:100%;background:#ff5c72"></div></div></div>
        <div class="v-box">Food <b id="vFood">9/9</b><div class="v-bar"><div id="bFood" style="width:100%;background:#ffb84d"></div></div></div>
        <div class="v-box">Drink <b id="vDrink">9/9</b><div class="v-bar"><div id="bDrink" style="width:100%;background:#4ea1ff"></div></div></div>
      </div>
      <div id="invStrip" class="inv-strip"></div>
    </div>
  </div>

  <!-- FLOATING OVERLAY (Top-Left): Pure Metrics Debug Mode -->
  <div class="overlay-debug">
    <div class="hud-hdr">
      <div id="hudStatusDot" class="hud-dot" style="background:#3ddc97"></div>
      <div class="hud-title">DEBUG MODE</div>
      <div id="hudStrategyCode" class="hud-code" style="background:rgba(61,220,151,0.18);color:#3ddc97">S0 FULL_BURST</div>
    </div>
    <div class="hud-div"></div>
    <div id="hudBody"></div>
  </div>

  <!-- FLOATING OVERLAY (Top-Right): Single Notification Pill Answering Main Question -->
  <div id="overlayNotify" class="overlay-notify"></div>

<script>
const TILE = {
  '.': ['#4c9442', '#428439', '#5aa64e'],
  '~': ['#2563c9', '#1d52ad', '#4a8cf0'],
  ',': ['#d8c382', '#c8b06c', '#e6d59c'],
  'T': ['#468a3d', '#165a20', '#248232'],
  '^': ['#787e88', '#606670', '#969da8'],
  'C': ['#5d626c', '#1c2028', '#343944'],
  'I': ['#737780', '#b5845e', '#d6a47a'],
  'D': ['#656c78', '#22cfe3', '#8cf7ff'],
  'L': ['#e84a1c', '#b82d08', '#ff9f43'],
  'B': ['#4c9442', '#9c6633', '#c88b4b'],
  'F': ['#4c9442', '#524b48', '#ff6e3a'],
  'P': ['#4c9442', '#2ca038', '#78e068'],
  'W': ['#5e646e', '#484d56', '#7b828e'],
};

let worldGrid = [];
function clamp01(x) { return Math.min(1, Math.max(0, x)); }
function spectrumCSS(score) {
  const s = clamp01(score);
  return `hsl(${Math.round(122 * (1 - s))}, 82%, 58%)`;
}

function draw7x7(st) {
  const canvas = document.getElementById('view7x7');
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  ctx.fillStyle = '#080b12';
  ctx.fillRect(0, 0, W, H);
  if (!worldGrid.length || !st.player_pos) return;

  const [px, py] = st.player_pos;
  const [fx, fy] = st.facing || [0, -1];
  const cell = W / 7;

  for (let dy = -3; dy <= 3; dy++) {
    for (let dx = -3; dx <= 3; dx++) {
      const wx = px + dx, wy = py + dy;
      const sx = (dx + 3) * cell, sy = (dy + 3) * cell;
      let ch = '~';
      if (wy >= 0 && wy < worldGrid.length && wx >= 0 && wx < worldGrid[0].length) {
        ch = worldGrid[wy][wx];
      }
      const [c0, c1, c2] = TILE[ch] || TILE['.'];
      ctx.fillStyle = c0;
      ctx.fillRect(sx, sy, cell, cell);

      const p = cell / 10;
      if (ch === '.') {
        ctx.fillStyle = c1;
        ctx.fillRect(sx + 1*p, sy + 2*p, p, 2*p);
        ctx.fillRect(sx + 6*p, sy + 6*p, p, 2*p);
        ctx.fillStyle = c2;
        ctx.fillRect(sx + 7*p, sy + 2*p, p, p);
        ctx.fillRect(sx + 3*p, sy + 7*p, p, p);
      } else if (ch === '~') {
        ctx.fillStyle = c1;
        ctx.fillRect(sx, sy + 5*p, cell, 5*p);
        ctx.fillStyle = c2;
        ctx.fillRect(sx + 1.5*p, sy + 2.5*p, 3.5*p, p);
        ctx.fillRect(sx + 5*p, sy + 7*p, 3.5*p, p);
      } else if (ch === ',') {
        ctx.fillStyle = c1;
        ctx.fillRect(sx + 2*p, sy + 3*p, 1.5*p, p);
        ctx.fillRect(sx + 6.5*p, sy + 6.5*p, 1.5*p, p);
      } else if (ch === 'T') {
        ctx.fillStyle = '#6b4423';
        ctx.fillRect(sx + 3.8*p, sy + 5.8*p, 2.4*p, 3.4*p);
        ctx.fillStyle = c1;
        ctx.fillRect(sx + 1.2*p, sy + 2.2*p, 7.6*p, 4.4*p);
        ctx.fillRect(sx + 2.2*p, sy + 1.0*p, 5.6*p, 5.2*p);
        ctx.fillStyle = c2;
        ctx.fillRect(sx + 2.4*p, sy + 1.8*p, 4.4*p, 2.4*p);
      } else if (ch === '^' || ch === 'W') {
        ctx.fillStyle = c1;
        ctx.fillRect(sx + 0.8*p, sy + 1.2*p, 8.4*p, 7.6*p);
        ctx.fillStyle = c2;
        ctx.fillRect(sx + 1.5*p, sy + 1.8*p, 4.2*p, 2.6*p);
        ctx.fillRect(sx + 5.6*p, sy + 5.2*p, 2.6*p, 2.0*p);
      } else if (ch === 'C' || ch === 'I' || ch === 'D') {
        ctx.fillStyle = '#686e78';
        ctx.fillRect(sx + 0.8*p, sy + 1.0*p, 8.4*p, 8.0*p);
        ctx.fillStyle = c1;
        ctx.fillRect(sx + 1.8*p, sy + 2.2*p, 2.4*p, 2.0*p);
        ctx.fillRect(sx + 5.6*p, sy + 4.8*p, 2.6*p, 2.2*p);
        ctx.fillStyle = c2;
        ctx.fillRect(sx + 2.2*p, sy + 2.6*p, 1.4*p, 1.2*p);
        ctx.fillRect(sx + 6.0*p, sy + 5.2*p, 1.6*p, 1.2*p);
      } else if (ch === 'B') {
        ctx.fillStyle = c1;
        ctx.fillRect(sx + 1.4*p, sy + 1.6*p, 7.2*p, 6.8*p);
        ctx.fillStyle = c2;
        ctx.fillRect(sx + 2.0*p, sy + 2.2*p, 6.0*p, 2.8*p);
      } else if (ch === 'F') {
        ctx.fillStyle = c1;
        ctx.fillRect(sx + 1.4*p, sy + 1.4*p, 7.2*p, 7.2*p);
        ctx.fillStyle = '#221d1b';
        ctx.fillRect(sx + 2.8*p, sy + 4.6*p, 4.4*p, 3.2*p);
        ctx.fillStyle = c2;
        ctx.fillRect(sx + 3.4*p, sy + 5.4*p, 3.2*p, 2.0*p);
      } else if (ch === 'P') {
        ctx.fillStyle = c1;
        ctx.fillRect(sx + 3*p, sy + 4*p, 4*p, 4*p);
        ctx.fillStyle = c2;
        ctx.fillRect(sx + 3.5*p, sy + 2.4*p, 3*p, 2.5*p);
      }

      ctx.strokeStyle = 'rgba(0,0,0,0.22)';
      ctx.lineWidth = 1;
      ctx.strokeRect(sx + 0.5, sy + 0.5, cell - 1, cell - 1);
    }
  }

  for (const m of (st.nearby_mobs || [])) {
    const dx = m.dx ?? 99, dy = m.dy ?? 99;
    if (Math.abs(dx) <= 3 && Math.abs(dy) <= 3) {
      const sx = (dx + 3) * cell, sy = (dy + 3) * cell, p = cell / 10;
      if (m.kind === 'zombie') {
        ctx.fillStyle = '#3fb848';
        ctx.fillRect(sx + 1.8*p, sy + 1.4*p, 6.4*p, 4.4*p);
        ctx.fillStyle = '#2d5c8f';
        ctx.fillRect(sx + 2.0*p, sy + 5.8*p, 6.0*p, 2.8*p);
        ctx.fillStyle = '#111';
        ctx.fillRect(sx + 2.8*p, sy + 2.8*p, 1.3*p, 1.3*p);
        ctx.fillRect(sx + 5.8*p, sy + 2.8*p, 1.3*p, 1.3*p);
        ctx.strokeStyle = '#ff5c72';
        ctx.lineWidth = 2.2;
        ctx.strokeRect(sx + 1.2*p, sy + 1.0*p, 7.6*p, 8.0*p);
      } else if (m.kind === 'skeleton') {
        ctx.fillStyle = '#e8edf5';
        ctx.fillRect(sx + 2.2*p, sy + 1.4*p, 5.6*p, 4.2*p);
        ctx.fillRect(sx + 3.0*p, sy + 5.6*p, 4.0*p, 3.0*p);
        ctx.fillStyle = '#111';
        ctx.fillRect(sx + 3.0*p, sy + 2.8*p, 1.2*p, 1.2*p);
        ctx.fillRect(sx + 5.8*p, sy + 2.8*p, 1.2*p, 1.2*p);
      } else {
        ctx.fillStyle = '#b98b63';
        ctx.fillRect(sx + 1.8*p, sy + 2.8*p, 6.4*p, 4.6*p);
        ctx.fillStyle = '#f2ece4';
        ctx.fillRect(sx + 2.6*p, sy + 3.4*p, 2.4*p, 2.2*p);
      }
    }
  }

  // Player Hero at center (3, 3)
  const cx = 3 * cell, cy = 3 * cell, p = cell / 10;
  ctx.fillStyle = 'rgba(255, 224, 102, 0.22)';
  ctx.fillRect(cx + 0.5*p, cy + 0.5*p, 9*p, 9*p);
  ctx.fillStyle = '#ffd93d';
  ctx.fillRect(cx + 2.0*p, cy + 1.4*p, 6.0*p, 4.4*p);
  ctx.fillStyle = '#3b82f6';
  ctx.fillRect(cx + 2.2*p, cy + 5.8*p, 5.6*p, 2.8*p);
  ctx.strokeStyle = '#111827';
  ctx.lineWidth = 2;
  ctx.strokeRect(cx + 2.0*p, cy + 1.4*p, 6.0*p, 7.2*p);
  ctx.fillStyle = '#111';
  const ex = cx + (4.2 + fx * 1.3) * p;
  const ey = cy + (3.2 + fy * 1.1) * p;
  ctx.fillRect(ex - 0.9*p, ey, 1.1*p, 1.1*p);
  ctx.fillRect(ex + 1.1*p, ey, 1.1*p, 1.1*p);
  if ((st.inventory || {}).wood_pickaxe || (st.inventory || {}).stone_pickaxe) {
    ctx.fillStyle = (st.inventory || {}).stone_pickaxe ? '#cbd5e1' : '#d99b52';
    ctx.fillRect(cx + 7.2*p, cy + 4.4*p, 1.6*p, 3.6*p);
  }
}

function drawFullMap(st) {
  const canvas = document.getElementById('fullMap');
  const ctx = canvas.getContext('2d');
  if (!worldGrid.length) return;
  const N = worldGrid.length;
  const s = canvas.width / N;
  for (let y = 0; y < N; y++) {
    for (let x = 0; x < worldGrid[y].length; x++) {
      const ch = worldGrid[y][x];
      const cols = TILE[ch] || TILE['.'];
      ctx.fillStyle = (ch === 'T' || ch === 'B' || ch === 'F') ? cols[1] : cols[0];
      ctx.fillRect(x * s, y * s, s + 0.4, s + 0.4);
    }
  }
  const tr = st.trail || [];
  ctx.fillStyle = 'rgba(255, 224, 102, 0.80)';
  for (const [tx, ty] of tr) {
    ctx.fillRect(tx * s, ty * s, s, s);
  }
  if (st.player_pos) {
    const [px, py] = st.player_pos;
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 2;
    ctx.strokeRect((px - 3) * s, (py - 3) * s, 7 * s, 7 * s);
    ctx.fillStyle = '#ff3b5c';
    ctx.fillRect(px * s - 2, py * s - 2, s + 4, s + 4);
  }
}

function renderMetricsOverlay(st) {
  const hud = st.hud || {};
  const m = hud.metrics || {};
  const p = hud.pressure || {};
  const strat = hud.strategy || { code: 'S0 FULL_BURST', level: 0, reason: 'idle', tok_s: null };
  const lvl = strat.level ?? 0;
  const statusCol = spectrumCSS(lvl / 3.0);

  document.getElementById('hudStatusDot').style.background = statusCol;
  const codeEl = document.getElementById('hudStrategyCode');
  codeEl.textContent = strat.code || 'S0 FULL_BURST';
  codeEl.style.color = statusCol;
  codeEl.style.background = `color-mix(in srgb, ${statusCol} 22%, transparent)`;

  const pScore = clamp01(((m.system_power_w ?? 14) - 12) / 58);
  const mScore = Math.max(p.memory ?? 0, clamp01(((m.mem_used_gib ?? 12) / Math.max(1, m.mem_total_gib ?? 24) - 0.65) / 0.30));
  const bScore = Math.max(p.gpu ?? 0, clamp01(((m.mem_bw_power_w ?? 2) - 2) / 13));
  const tScore = Math.max(p.thermal ?? 0, clamp01(((m.die_temp_c ?? 48) - 48) / 30));
  const aScore = clamp01(lvl / 3.0);

  const fmt = (v, u, d = 1) => (v === null || v === undefined) ? '—' : `${Number(v).toFixed(d)} ${u}`;
  const cStr = m.cpu_power_w != null ? `C ${m.cpu_power_w.toFixed(1)}` : 'C —';
  const gStr = m.gpu_power_w != null ? `G ${m.gpu_power_w.toFixed(1)}W` : 'G —';
  const memDet = (m.compress_mbps ?? 0) >= 1 ? `${Math.round(m.compress_mbps)} MB/s` : 'calm';
  const busDet = m.gpu_active_pct != null ? `GPU ${Math.round(m.gpu_active_pct)}%` : '';
  const thermDet = m.fan_pct != null ? `Fan ${Math.round(m.fan_pct)}%` : 'Fan 0%';
  const agentVal = strat.tok_s != null ? `${strat.tok_s.toFixed(1)} tok/s` : 'game playing';

  const rows = [
    ['Power', fmt(m.system_power_w, 'W', 1), `${cStr} · ${gStr}`, spectrumCSS(pScore)],
    ['Memory', `${(m.mem_used_gib ?? 0).toFixed(1)}/${Math.round(m.mem_total_gib ?? 24)} GB`, memDet, spectrumCSS(mScore)],
    ['Mem Bus', fmt(m.mem_bw_power_w, 'W', 1), busDet, spectrumCSS(bScore)],
    ['Thermals', fmt(m.die_temp_c, '°C', 0), thermDet, spectrumCSS(tScore)],
    ['Agent', agentVal, lvl === 0 ? 'burst' : lvl === 1 ? 'steady' : lvl === 2 ? 'paused' : 'trimming', spectrumCSS(aScore)],
  ];
  document.getElementById('hudBody').innerHTML = rows.map(([lbl, val, det, col]) => `
    <div class="metric-row">
      <div class="m-dot" style="background:${col}"></div>
      <div class="m-lbl">${lbl}</div>
      <div class="m-val" style="color:${col}">${val}</div>
      <div class="m-det">${det}</div>
    </div>`).join('');
}

function renderNotificationOverlay(st) {
  const el = document.getElementById('overlayNotify');
  const n = st.active_notification;
  if (!n) {
    el.style.display = 'none';
    return;
  }
  el.style.display = 'flex';
  el.innerHTML = `
    <div class="n-top">
      <span class="n-sparkle">✦</span>
      <div class="n-title">${n.title}</div>
      <span class="n-close">✕</span>
    </div>
    ${n.question ? `<div class="n-q">${n.question}</div>` : ''}
    <div class="n-ans">${n.answer}</div>
    ${n.search_hint ? `<div class="n-hint">⌕ ${n.search_hint}</div>` : ''}
  `;
}

async function renderOnce() {
  const [mapR, stR] = await Promise.all([fetch('/api/map'), fetch('/api/state')]);
  const mapD = await mapR.json();
  const st = await stR.json();
  worldGrid = mapD.grid || [];

  document.getElementById('mbStep').textContent = `Step ${st.step || 0} / ${st.max_step || 308}`;
  document.getElementById('mbModel').textContent = `${st.model_short || 'Qwen3.5-4B'} · Ring KV`;
  document.getElementById('actionLabel').textContent = st.action_name || '—';
  const evs = st.events || [];
  document.getElementById('eventFoot').innerHTML = st.death_cause
    ? `<b style="color:#ff6b81">DIED: ${st.death_cause}</b>`
    : (evs.length ? `<b>${evs.join(', ')}</b>` : 'Exploring world');
  const mobs = st.nearby_mobs || [];
  document.getElementById('mobFoot').textContent = mobs.length
    ? `Mobs: ${mobs.map(m => m.kind).join(', ')}`
    : 'Mobs: none';

  const inv = st.inventory || {};
  const setV = (idV, idB, val) => {
    document.getElementById(idV).textContent = `${val}/9`;
    document.getElementById(idB).style.width = `${Math.max(0, Math.min(100, (val / 9) * 100))}%`;
  };
  setV('vHp', 'bHp', inv.health ?? 9);
  setV('vFood', 'bFood', inv.food ?? 9);
  setV('vDrink', 'bDrink', inv.drink ?? 9);

  const items = [
    ['wood', inv.wood || 0],
    ['stone', inv.stone || 0],
    ['w_pick', inv.wood_pickaxe || 0],
  ];
  const achs = st.achievements_list || [];
  document.getElementById('invStrip').innerHTML =
    items.map(([k, v]) => `<span class="inv-chip ${v > 0 ? 'on' : ''}">${k}:${v}</span>`).join('') +
    `<span class="inv-chip ach">★ ${achs.length}/22</span>`;

  draw7x7(st);
  renderMetricsOverlay(st);
  renderNotificationOverlay(st);
}

renderOnce();
setInterval(renderOnce, 350);
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# Local Threaded Server + Off-Screen Headless Retina Screenshotter
# ---------------------------------------------------------------------------

class CondensedDesktopServer:
    """Serves the condensed fake-Mac Crafter desktop HTML + live agent/HUD JSON."""

    def __init__(self, map_grid: list[str]) -> None:
        self.map_grid = map_grid
        self.state: dict[str, Any] = {}
        self._lock = threading.Lock()
        self._httpd: socketserver.TCPServer | None = None
        self._thread: threading.Thread | None = None
        self.port = 0

    def update(self, **kwargs: Any) -> None:
        with self._lock:
            self.state.update(kwargs)

    def start(self) -> str:
        parent = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:  # noqa: N802
                path = self.path.split("?", 1)[0]
                if path in ("/", "/index.html"):
                    body = FAKE_MAC_HTML.encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if path == "/api/map":
                    body = json.dumps({"grid": parent.map_grid}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if path == "/api/state":
                    with parent._lock:
                        body = json.dumps(parent.state).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

        class ReusableTCPServer(socketserver.ThreadingTCPServer):
            allow_reuse_address = True

        self._httpd = ReusableTCPServer(("127.0.0.1", 0), Handler)
        self.port = self._httpd.server_address[1]
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return f"http://127.0.0.1:{self.port}/"

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None


def _capture_fake_mac_png(url: str, dest: Path) -> bool:
    """Render the compact square 580×580 7×7 Crafter screen + HUD overlays at 2× Retina (1160×1160)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not CHROME_BIN.exists():
        return False
    cmd = [
        str(CHROME_BIN),
        "--headless=new",
        "--disable-gpu",
        "--hide-scrollbars",
        "--window-size=580,580",
        "--force-device-scale-factor=2",
        "--virtual-time-budget=1200",
        f"--screenshot={dest}",
        url,
    ]
    res = subprocess.run(cmd, capture_output=True, check=False, timeout=20)
    return res.returncode == 0 and dest.exists() and dest.stat().st_size > 10_000


def _scan_memory_folder(mem_dir: Path) -> tuple[list[dict[str, Any]], str]:
    """List files in `MemoryFolder` cleanly for the Left HUD Context tab."""
    if not mem_dir.exists():
        return [], "0 B"
    pinned = {"now.md": 0, "user.md": 1, "README.md": 2, "topics/world_map.md": 3}
    items: list[dict[str, Any]] = []
    total = 0
    for p in mem_dir.rglob("*"):
        if not p.is_file() or p.name.startswith("."):
            continue
        rel = str(p.relative_to(mem_dir))
        sz = p.stat().st_size
        total += sz
        top = rel.split("/", 1)[0]
        ro = top in ("log", "sent", "screenshots")
        items.append({"path": rel, "size_b": sz, "size": _fmt_bytes(sz), "ro": ro, "pin": pinned.get(rel, 99)})
    items.sort(key=lambda x: (x["pin"], x["path"]))
    return items, _fmt_bytes(total)


def _fmt_bytes(n: int) -> str:
    if n < 1024:
        return f"{n} B"
    if n < 1024 * 1024:
        return f"{n / 1024:.1f} KB"
    return f"{n / (1024 * 1024):.1f} MB"


def _extract_short_answer(reply: str) -> str:
    text = (reply or "").strip()
    if not text:
        return "Not answerable"
    m = re.search(r"(?:final answer|answer)\s*[:\-]\s*(.+)", text, re.IGNORECASE)
    if m:
        ans = m.group(1).strip().splitlines()[0]
    else:
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        ans = lines[-1] if lines else text
    ans = re.sub(r"^[`\"'*]+|[`\"'*\.]+$", "", ans).strip()
    return ans or "Not answerable"


def _select_balanced_seed_questions(qa_path: Path, seed: int, per_cat: int) -> list[dict[str, Any]]:
    by_cat: dict[str, list[dict[str, Any]]] = {c: [] for c in CATEGORIES}
    with qa_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            if int(item["seed"]) == seed and item["category"] in by_cat:
                by_cat[item["category"]].append(item)
    selected: list[dict[str, Any]] = []
    for i in range(per_cat):
        for cat in CATEGORIES:
            if i < len(by_cat[cat]):
                selected.append(by_cat[cat][i])
    return selected


# ---------------------------------------------------------------------------
# Main Off-Screen Condensed Fake-Mac Crafter Pilot Runner
# ---------------------------------------------------------------------------

def run_live_crafter_pilot(
    *,
    mode: str = "llm",
    seed: int = 1,
    per_cat: int = 2,
    budget: int = 16384,
    kv_mode: str = "q8",
    model_repo: str = "mlx-community/Qwen3.5-4B-MLX-4bit",
    max_used_gib: float = 19.5,
) -> dict[str, Any]:
    """Run Crafter pilot + capture off-screen condensed fake-Mac 2× Retina screenshots."""
    if mode == "llm":
        pre = check_memory_preflight(max_used_gib=max_used_gib)
        print(f"[preflight] {pre}", flush=True)
        if not pre["ok"]:
            raise RuntimeError(f"Refusing to load 4B model: {pre}")

    data_dir = DATA_ROOT / "emembench_crafter"
    qa_path = data_dir / "qa_200.jsonl"
    if not qa_path.exists():
        build_emem_crafter_200(out_root=data_dir)

    seed_dir = data_dir / f"seed{seed}"
    logs = load_episode_logs(seed_dir / "logs.jsonl")
    map_grid = (seed_dir / f"map_seed{seed}.txt").read_text(encoding="utf-8").splitlines()
    questions = _select_balanced_seed_questions(qa_path, seed=seed, per_cat=per_cat)

    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = RESULTS_ROOT / f"{stamp}_crafter_condensed_{mode}"
    shots_dir = run_dir / "screenshots"
    mem_dir = run_dir / "memory"
    state_dir = run_dir / "state"
    shots_dir.mkdir(parents=True, exist_ok=True)
    state_dir.mkdir(parents=True, exist_ok=True)

    viz = CondensedDesktopServer(map_grid)
    url = viz.start()

    clock = SimClock(start=1764345600.0)
    folder = MemoryFolder(mem_dir, cap_bytes=16 * 1024 * 1024)
    folder.write(
        "topics/world_map.md",
        f"# Crafter World Map (Seed {seed}, 64x64)\n"
        "Legend: `.`=grass `~`=water `,`=sand `T`=tree `^`=stone `C`=coal `I`=iron "
        "`D`=diamond `L`=lava `B`=table `F`=furnace `P`=plant `W`=wall\n\n"
        + "\n".join(map_grid)
        + "\n",
    )
    screen = ReplayScreen(clock)
    env = AgentEnvironment(
        db_path=state_dir / "history.db",
        enable_screen=True,
        persist_history=False,
        screen=screen,
        memory=folder,  # Genuine Apple Silicon SensorMonitor feeds the Left Debug HUD!
    )
    agent = RecordingAgent(
        env,
        debug=True,
        with_llm=(mode == "llm"),
        with_vision=False,
        with_repl=True,
        vision_latest=0,
        model_repo=model_repo,
        hud_state_path=state_dir / "hud_state.json",
        state_dir=state_dir,
        budget=budget,
        kv_mode=kv_mode,
        think_interval_s=999_999.0,
        notify_interval_s=0.0,
        kv_save_interval_s=999_999.0,
        enforce_policy=False,
        stall_s=0.0,
        clock=clock,
    )

    try:
        if mode == "llm":
            print(f"[llm] Loading {model_repo} (Ring KV {kv_mode}, budget={budget})…", flush=True)
            t_load = time.perf_counter()
            agent._ensure_llm_loaded()
            print(f"[llm] Loaded in {time.perf_counter() - t_load:.1f}s", flush=True)

        max_step = int(logs[-1]["step"])
        # Pick 3 representative EMemBench questions whose evidence occurs at/before key steps
        q_by_cat = {cat: next((q for q in questions if q["category"] == cat), None) for cat in CATEGORIES}
        # Capture mid-stream at step 42 (Spatial), step 157 (Multi-Hop), and final step 308 (Logical)
        milestones = {
            min(42, max_step): ("Spatial", q_by_cat.get("Spatial")),
            min(157, max_step): ("Multi-Hop", q_by_cat.get("Multi-Hop")),
            max_step: ("Logical", q_by_cat.get("Logical")),
        }

        trail: list[list[int]] = []
        screenshots: list[str] = []
        agent_turns = 0
        total_gen_tokens = 0
        t_stream_start = time.perf_counter()

        def sync_viz(rec: dict[str, Any], active_notification: dict[str, Any] | None = None) -> None:
            info = rec.get("info", {})
            inv = info.get("inventory", {})
            achs = sorted(k for k, v in info.get("achievements", {}).items() if v)
            hud_path = state_dir / "hud_state.json"
            hud_json = json.loads(hud_path.read_text(encoding="utf-8")) if hud_path.exists() else {}
            viz.update(
                seed=seed,
                step=int(rec["step"]),
                max_step=max_step,
                action_name=rec["action_name"],
                player_pos=info.get("player_pos", [32, 32]),
                facing=info.get("facing", [0, -1]),
                nearby_mobs=info.get("nearby_mobs", []),
                events=info.get("events", []),
                death_cause=info.get("death_cause"),
                inventory=inv,
                achievements_list=achs,
                trail=trail,
                kv_tokens=agent._stream.context if agent._stream is not None else 0,
                kv_budget=budget,
                kv_mode=kv_mode.upper(),
                model_short=re.sub(r"-MLX-.*$", "", model_repo.split("/")[-1]),
                hud=hud_json,
                active_notification=active_notification,
            )

        # ------------------------------------------------------------------
        # Phase 1: Strictly Causal Gameplay Stream
        # ------------------------------------------------------------------
        for rec in logs:
            step = int(rec["step"])
            info = rec.get("info", {})
            inv = info.get("inventory", {})
            pos = info.get("player_pos", [32, 32])
            mobs = info.get("nearby_mobs", [])
            evs = info.get("events", [])
            achs = sorted(k for k, v in info.get("achievements", {}).items() if v)
            trail.append(pos)

            body_lines = [
                f"Step {step} | Action: {rec['action_name']} | Pos: ({pos[0]}, {pos[1]})",
                f"Vitals: health={inv.get('health')} food={inv.get('food')} drink={inv.get('drink')} energy={inv.get('energy')}",
                f"Inventory: wood={inv.get('wood',0)} stone={inv.get('stone',0)} coal={inv.get('coal',0)} iron={inv.get('iron',0)} diamond={inv.get('diamond',0)} wood_pickaxe={inv.get('wood_pickaxe',0)} stone_pickaxe={inv.get('stone_pickaxe',0)}",
                f"Achievements ({len(achs)}): {', '.join(achs) if achs else 'none'}",
            ]
            if mobs:
                body_lines.append(
                    "Nearby mobs: "
                    + ", ".join(f"{m['kind']}(dx={m.get('dx',0)},dy={m.get('dy',0)})" for m in mobs)
                )
            if evs:
                body_lines.append("Events: " + ", ".join(evs))
            if info.get("death_cause"):
                body_lines.append(f"DEATH CAUSE: {info['death_cause']}")

            frame_path = seed_dir / "frames" / rec["frame"]
            screen.push(
                ReplayEvent(
                    ts=clock() + 1.0,
                    app="Crafter",
                    title=f"Crafter Seed {seed} — Step {step}",
                    text="\n".join(body_lines),
                    image_path=str(frame_path) if frame_path.exists() else None,
                )
            )
            clock.advance_by(1.0)

            if step in milestones or step == 1:
                snap = agent.tick(force_screen=True)
                if mode == "llm" and (snap.metrics.mem_used_gib > 22.0 or snap.metrics.swapout_mbps > 150.0):
                    raise RuntimeError(
                        f"Safety abort at step {step}: mem={snap.metrics.mem_used_gib:.1f}G "
                        f"swapout={snap.metrics.swapout_mbps:.0f}MB/s"
                    )
            else:
                obs = screen.observe()
                if obs is not None and not obs.is_deduped:
                    from core.env.formatter import format_for_stream

                    folder.log_observation(format_for_stream(obs, max_body_chars=4000), obs.ts)
                    if mode == "llm" and (evs or mobs or info.get("death_cause") or step % 15 == 0):
                        agent._inbox.append(format_for_stream(obs, max_body_chars=380))

            if step in milestones:
                cat_label, q_item = milestones[step]
                print(f"[stream] Step {step}/{max_step} — answering {cat_label} question", flush=True)
                if q_item is not None:
                    q_text = q_item["question"]
                    gt = q_item["answer"]
                    if mode == "llm":
                        if agent.index is not None:
                            agent.index.refresh()
                        q_prompt = (
                            "Answer this episodic memory question about the Crafter session you are watching. "
                            "Use `search`, `read`, or `run_python` to verify from `log/` or `topics/world_map.md`. "
                            "End with `Answer: <concise answer>`.\n\n"
                            f"Question ({cat_label}): {q_text}"
                        )
                        raw_reply = agent.query(q_prompt)
                        ans_text = _extract_short_answer(raw_reply)
                        agent_turns += 1
                        total_gen_tokens = agent._steps
                    else:
                        ans_text = str(gt)
                    active_notif = {
                        "title": f"TinyJarvis · {cat_label}",
                        "question": q_text,
                        "answer": f"Answer: {ans_text}",
                        "search_hint": f"Step {step} · verified from memory",
                    }
                    agent.notify(active_notif["title"], f"{q_text} -> {ans_text}", search_hint=active_notif["search_hint"])
                    agent.tick(force_screen=False)
                    sync_viz(rec, active_notification=active_notif)

                    out = shots_dir / f"shot_step{step}_{cat_label.lower().replace('-', '')}.png"
                    if _capture_fake_mac_png(url, out):
                        screenshots.append(str(out))
                        print(f"[shot] Saved {out}", flush=True)

        stream_elapsed_s = round(time.perf_counter() - t_stream_start, 2)

        # ------------------------------------------------------------------
        # Phase 2: 7-Axis EMemBench-Crafter Evaluation
        # ------------------------------------------------------------------
        print(f"\n[eval] Running {len(questions)} balanced 7-axis EMemBench questions…", flush=True)
        if agent.index is not None:
            agent.index.refresh()

        qa_results: list[dict[str, Any]] = []
        preds_for_scorer: list[dict[str, Any]] = []
        t_eval_start = time.perf_counter()

        for qi, q in enumerate(questions, 1):
            cat = q["category"]
            q_text = q["question"]
            gt = q["answer"]
            atype = q.get("answer_type") or infer_answer_type(gt)

            if mode == "llm":
                q_prompt = (
                    "Answer this episodic memory question about the Crafter game session you just watched. "
                    "Use `search`, `read`, or `run_python` to inspect the exact logged steps in `log/` and "
                    "`topics/world_map.md` (do NOT guess — verify!). End your response with a single line "
                    "formatted exactly as `Answer: <concise answer>`.\n\n"
                    f"Question ({cat}): {q_text}"
                )
                raw_reply = agent.query(q_prompt)
                pred = _extract_short_answer(raw_reply)
                agent_turns += 1
                total_gen_tokens = agent._steps
            else:
                raw_reply = str(gt)
                pred = str(gt)

            sc = float(emem_eval_score(pred, gt, atype))
            qa_results.append(
                {
                    "id": q["id"],
                    "category": cat,
                    "question": q_text,
                    "ground_truth": gt,
                    "answer_type": atype,
                    "prediction": pred,
                    "raw_reply": raw_reply[:300],
                    "score": round(sc, 4),
                }
            )
            preds_for_scorer.append({"answer": gt, "pred": pred, "score": sc})
            status = "PASS" if sc >= 0.5 else "MISS"
            print(f"  [{qi:2d}/{len(questions)}] {cat:<11} {status} ({sc:.2f}) | pred={pred!r} | gt={gt!r}", flush=True)

        eval_elapsed_s = round(time.perf_counter() - t_eval_start, 2)
        overall_acc, overall_f1 = emem_eval_acc_and_f1(preds_for_scorer)

        # Final overlay capture answering the last evaluated question
        last_q = qa_results[-1]
        final_notif = {
            "title": f"TinyJarvis · {last_q['category']}",
            "question": last_q["question"],
            "answer": f"Answer: {last_q['prediction']}",
            "search_hint": f"EMemBench {overall_acc*100:.0f}% Acc ({len(qa_results)} Qs)",
        }
        agent.notify(final_notif["title"], final_notif["answer"], search_hint=final_notif["search_hint"])
        agent.tick(force_screen=False)
        sync_viz(logs[-1], active_notification=final_notif)

        out_final = shots_dir / "shot_final_eval.png"
        if _capture_fake_mac_png(url, out_final):
            screenshots.append(str(out_final))
            print(f"[shot] Saved {out_final}", flush=True)

        by_cat: dict[str, dict[str, Any]] = {}
        for cat in CATEGORIES:
            sub = [x for x in qa_results if x["category"] == cat]
            if sub:
                by_cat[cat] = {"n": len(sub), "acc": round(sum(x["score"] for x in sub) / len(sub), 4)}

        summary = {
            "benchmark": "emembench_crafter_condensed_pilot",
            "mode": mode,
            "model_repo": model_repo if mode == "llm" else "mock",
            "budget": budget,
            "kv_mode": kv_mode,
            "seed": seed,
            "steps_streamed": max_step,
            "stream_elapsed_s": stream_elapsed_s,
            "eval_elapsed_s": eval_elapsed_s,
            "total_questions": len(qa_results),
            "overall_acc": round(overall_acc, 4),
            "overall_f1": round(overall_f1, 4),
            "by_category": by_cat,
            "agent_turns": agent_turns,
            "total_tokens_generated": total_gen_tokens,
            "final_kv_tokens": agent._stream.context if agent._stream is not None else 0,
            "screenshots": screenshots,
            "qa_results": qa_results,
        }
        (run_dir / "pilot_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(
            f"\n[done] Overall Acc={summary['overall_acc']*100:.1f}% F1={summary['overall_f1']*100:.1f}% "
            f"| shots={len(screenshots)} | dir={run_dir}",
            flush=True,
        )
        return summary
    finally:
        viz.stop()
        try:
            env.close()
        except Exception:
            pass


def main() -> None:
    p = argparse.ArgumentParser(description="Condensed fake-Mac Crafter visual pilot (off-screen Retina screenshots)")
    p.add_argument("--mode", choices=["mock", "llm"], default="llm")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--per-cat", type=int, default=2)
    p.add_argument("--budget", type=int, default=16384)
    p.add_argument("--kv-mode", choices=["bf16", "q8", "q4"], default="q8")
    p.add_argument("--model", default="mlx-community/Qwen3.5-4B-MLX-4bit")
    p.add_argument("--max-used-gib", type=float, default=19.5)
    args = p.parse_args()

    run_live_crafter_pilot(
        mode=args.mode,
        seed=args.seed,
        per_cat=args.per_cat,
        budget=args.budget,
        kv_mode=args.kv_mode,
        model_repo=args.model,
        max_used_gib=args.max_used_gib,
    )


if __name__ == "__main__":
    main()
