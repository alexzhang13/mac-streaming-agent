"""Compact Square/Vertical Light-Mode Notion Demo with Floating TinyJarvisHUD Overlays.

Renders a clean, off-screen `580×620` (2× Retina `1160×1240`) fake macOS Light-Mode Notion
window where the user is drafting the project's experiment setup, with:
  - Top-Left floating overlay: pure-metrics Light-Mode `DEBUG MODE` frosted-glass panel
    wired to live Apple Silicon `SensorMonitor()` telemetry from this MacBook.
  - Top-Right floating overlay: single Light-Mode `TinyJarvisHUD` notification pill
    proactively reminding the user to include the custom Metal kernel investigation
    ("You previously asked Cursor to get started on this.").

Usage:
    uv run python -m experiments.benchmarks.streaming_suite.render_notion_demo
"""

from __future__ import annotations

import datetime
import json
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from core.control import AdaptivePolicy
from core.monitor import SensorMonitor

from . import RESULTS_ROOT

CHROME_BIN = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")

NOTION_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Notion × TinyJarvis — Light-Mode Proactive Reminder</title>
<style>
  :root {
    --sans: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Inter", "Helvetica Neue", sans-serif;
    --mono: "SF Mono", ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    width: 580px;
    height: 620px;
    overflow: hidden;
    font-family: var(--sans);
    background: #ffffff;
    color: #37352f;
    position: relative;
  }

  /* Slim Light-Mode macOS Menu Bar */
  .menubar {
    height: 24px;
    width: 100%;
    padding: 0 11px;
    background: rgba(246, 247, 249, 0.96);
    border-bottom: 1px solid rgba(0, 0, 0, 0.08);
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 11px;
    color: #1f2329;
    position: relative;
    z-index: 5;
  }
  .mb-left, .mb-right { display: flex; align-items: center; gap: 10px; }
  .mb-apple { font-size: 13px; font-weight: 700; }
  .mb-app { font-weight: 700; font-size: 11.5px; }
  .mb-item { color: rgba(31, 35, 41, 0.76); font-size: 11.2px; }
  .mb-sparkle { color: #0b6bcb; font-weight: 600; font-size: 11.2px; }

  /* Light-Mode Notion Top Breadcrumb Bar */
  .notion-chrome {
    height: 34px;
    padding: 0 16px;
    background: #ffffff;
    border-bottom: 1px solid rgba(55, 53, 47, 0.08);
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 12px;
    color: rgba(55, 53, 47, 0.60);
  }
  .crumb { display: flex; align-items: center; gap: 6px; }
  .crumb b { color: #37352f; font-weight: 500; }
  .notion-actions { display: flex; align-items: center; gap: 11px; font-size: 11.6px; }

  /* Natural Notion Document Flow (bigger paper-legible text; overlays float right on top!) */
  .notion-page {
    padding: 15px 28px 16px 28px;
    height: calc(620px - 58px);
    background: #ffffff;
    display: flex;
    flex-direction: column;
    gap: 7.5px;
  }
  .doc-icon {
    font-size: 26px;
    line-height: 1;
    margin-bottom: -2px;
  }
  .doc-title {
    font-size: 25px;
    font-weight: 700;
    letter-spacing: -0.45px;
    color: #37352f;
    line-height: 1.18;
  }
  .doc-props {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    font-size: 12px;
    color: rgba(55, 53, 47, 0.58);
    padding-bottom: 6px;
    border-bottom: 1px solid rgba(55, 53, 47, 0.09);
  }
  .prop-tag {
    display: inline-flex; align-items: center; gap: 4px;
    background: rgba(55, 53, 47, 0.08);
    color: #37352f;
    padding: 2px 7px; border-radius: 4px;
    font-size: 11px;
    font-weight: 500;
  }
  .prop-tag.blue { background: rgba(35, 131, 226, 0.14); color: #0b6bcb; }
  .prop-tag.amber { background: rgba(217, 115, 13, 0.14); color: #b25e09; }

  .sec-h2 {
    font-size: 15.2px;
    font-weight: 600;
    color: #37352f;
    margin-top: 2px;
  }
  .todo-list {
    display: flex;
    flex-direction: column;
    gap: 6.5px;
  }
  .todo {
    display: flex;
    align-items: flex-start;
    gap: 8px;
    font-size: 13.4px;
    line-height: 1.38;
    color: #37352f;
  }
  .chk {
    width: 15px; height: 15px; margin-top: 2px; flex-shrink: 0;
    border-radius: 3.5px;
    border: 1.5px solid rgba(55, 53, 47, 0.36);
    display: inline-flex; align-items: center; justify-content: center;
    font-size: 10px; font-weight: 700;
  }
  .chk.done {
    background: #2383e2; border-color: #2383e2; color: #fff;
  }
  .todo.done-txt { color: rgba(55, 53, 47, 0.56); }
  .todo code {
    font-family: var(--mono); font-size: 11.6px;
    background: rgba(135, 131, 120, 0.15);
    color: #d94848;
    padding: 1px 5px; border-radius: 3px;
  }

  .callout {
    margin-top: 1px;
    background: #f7f6f3;
    border: 1px solid rgba(55, 53, 47, 0.09);
    border-radius: 7px;
    padding: 8.5px 11px;
    font-size: 12.8px;
    line-height: 1.40;
    color: rgba(55, 53, 47, 0.90);
    display: flex; gap: 8px;
  }
  .bullet-list {
    display: flex;
    flex-direction: column;
    gap: 5px;
    padding-left: 4px;
    font-size: 13px;
    line-height: 1.38;
    color: #37352f;
  }
  .typing-line {
    font-size: 13px;
    color: #37352f;
    display: flex; align-items: center; gap: 2px;
  }
  .caret {
    display: inline-block;
    width: 2px; height: 15px;
    background: #2383e2;
    border-radius: 1px;
  }

  /* =====================================================================
     FLOATING OVERLAY 1 (Top-Left): Liquid-Glass Light-Mode Debug Mode
     ===================================================================== */
  .overlay-debug {
    position: absolute;
    top: 32px;
    left: 10px;
    width: 256px;
    z-index: 20;
    background: linear-gradient(
      145deg,
      rgba(255, 255, 255, 0.58) 0%,
      rgba(232, 243, 255, 0.36) 52%,
      rgba(255, 255, 255, 0.50) 100%
    );
    backdrop-filter: blur(11px) saturate(220%);
    -webkit-backdrop-filter: blur(11px) saturate(220%);
    border: 1px solid rgba(255, 255, 255, 0.85);
    outline: 0.75px solid rgba(15, 23, 42, 0.14);
    border-radius: 15px;
    padding: 9px 11px;
    box-shadow:
      0 14px 34px rgba(15, 23, 42, 0.16),
      0 2px 6px rgba(15, 23, 42, 0.08),
      inset 0 2px 0 rgba(255, 255, 255, 0.96),
      inset 0 -1.5px 0 rgba(180, 210, 255, 0.35);
    display: flex;
    flex-direction: column;
    gap: 4.5px;
  }
  .hud-hdr { display: flex; align-items: center; gap: 5px; margin-bottom: 1px; }
  .hud-dot { width: 7px; height: 7px; border-radius: 50%; flex-shrink: 0; }
  .hud-title {
    font-family: var(--mono); font-size: 10px; font-weight: 700;
    color: rgba(20, 26, 36, 0.74); letter-spacing: 0.3px;
  }
  .hud-code {
    margin-left: auto;
    font-family: var(--mono); font-size: 9.2px; font-weight: 700;
    padding: 2px 6px; border-radius: 999px;
  }
  .hud-div { height: 1px; background: rgba(15, 23, 42, 0.11); margin: 1px 0; }
  .metric-row { display: flex; align-items: center; gap: 5px; height: 18px; }
  .m-dot { width: 6px; height: 6px; border-radius: 50%; flex-shrink: 0; }
  .m-lbl { font-size: 10.6px; font-weight: 600; color: rgba(20, 26, 36, 0.72); width: 51px; flex-shrink: 0; }
  .m-val { font-family: var(--mono); font-size: 10.6px; font-weight: 700; white-space: nowrap; }
  .m-det {
    margin-left: auto; font-family: var(--mono); font-size: 9.4px;
    color: rgba(20, 26, 36, 0.66); white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  }

  /* =====================================================================
     FLOATING OVERLAY 2 (Top-Right): Liquid-Glass Light-Mode Notification Pill
     ===================================================================== */
  .overlay-notify {
    position: absolute;
    top: 32px;
    right: 10px;
    width: 294px;
    z-index: 20;
    background: linear-gradient(
      145deg,
      rgba(255, 255, 255, 0.60) 0%,
      rgba(232, 243, 255, 0.38) 52%,
      rgba(255, 255, 255, 0.52) 100%
    );
    backdrop-filter: blur(11px) saturate(220%);
    -webkit-backdrop-filter: blur(11px) saturate(220%);
    border: 1px solid rgba(255, 255, 255, 0.88);
    outline: 0.75px solid rgba(15, 23, 42, 0.14);
    border-radius: 15px;
    padding: 10px 12px;
    box-shadow:
      0 14px 36px rgba(15, 23, 42, 0.17),
      0 2px 6px rgba(15, 23, 42, 0.08),
      inset 0 2px 0 rgba(255, 255, 255, 0.98),
      inset 0 -1.5px 0 rgba(180, 210, 255, 0.38);
    display: flex;
    flex-direction: column;
    gap: 6px;
  }
  .n-top { display: flex; align-items: center; gap: 6px; }
  .n-sparkle { color: #007aff; font-size: 12.5px; font-weight: 700; }
  .n-title { font-size: 12.4px; font-weight: 700; color: #16191f; flex: 1; line-height: 1.22; }
  .n-close { font-size: 11px; color: rgba(31, 35, 41, 0.48); font-weight: 700; }
  .n-body {
    font-size: 12px;
    line-height: 1.38;
    color: rgba(20, 24, 31, 0.92);
  }
  .n-hint {
    align-self: flex-start;
    display: inline-flex; align-items: center; gap: 4px;
    font-size: 10.4px; font-weight: 600;
    color: #0060cc;
    background: rgba(0, 122, 255, 0.13);
    border: 0.75px solid rgba(0, 122, 255, 0.22);
    padding: 3px 8.5px; border-radius: 999px;
    max-width: 100%; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
  }
</style>
</head>
<body>
  <!-- Slim Light-Mode macOS Menu Bar -->
  <div class="menubar">
    <div class="mb-left">
      <span class="mb-apple"></span>
      <span class="mb-app">Notion</span>
      <span class="mb-item">Experiment Setup</span>
    </div>
    <div class="mb-right">
      <span class="mb-sparkle">✦ TinyJarvis</span>
      <span class="mb-item">Qwen3.5-4B · Ring KV</span>
    </div>
  </div>

  <!-- Notion Top Breadcrumb Bar -->
  <div class="notion-chrome">
    <div class="crumb">mac-streaming-agent / <b>Experiment Setup</b></div>
    <div class="notion-actions"><span>Edited just now</span><span>Share</span><span>···</span></div>
  </div>

  <!-- Light-Mode Notion Document Body (starts directly below chrome; overlays float naturally over top!) -->
  <div class="notion-page">
    <div class="doc-icon">🧪</div>
    <div class="doc-title">Experiment Setup — Always-On Mac Agent</div>
    <div class="doc-props">
      <span>Hardware: <span class="prop-tag">M4 Pro · 24 GB</span></span>
      <span>Model: <span class="prop-tag blue">Qwen3.5-4B</span></span>
      <span>Status: <span class="prop-tag amber">Drafting</span></span>
    </div>

    <div class="sec-h2">1. Planned Evaluation Suite</div>
    <div class="todo-list">
      <div class="todo done-txt">
        <span class="chk done">✓</span>
        <span><b>Foreground Interference (Exp 1–6):</b> measure <code>fg_gpu</code>, <code>fg_membw</code>, <code>fg_cpu_ui</code>, SoC thermals &amp; energy under static vs. adaptive control.</span>
      </div>
      <div class="todo done-txt">
        <span class="chk done">✓</span>
        <span><b>Long-Horizon Streaming Benchmarks:</b> 200-task streams on <code>ProAgentBench</code>, <code>EMemBench-Crafter</code> (7 axes), and local <code>Vending-Bench</code>.</span>
      </div>
      <div class="todo">
        <span class="chk"></span>
        <span><b>Runtime Baselines:</b> compare MLX <code>SinkCache</code>, <code>Ollama</code>, and <code>llama.cpp</code> at 16K context on unified memory footprint &amp; tail latency.</span>
      </div>
      <div class="todo">
        <span class="chk"></span>
        <span><b>Memory &amp; Retrieval Ablations:</b> evaluate <code>MemoryFolder</code> + hybrid BM25/dense search vs. bounded Ring KV alone.</span>
      </div>
    </div>

    <div class="sec-h2">2. Hardware &amp; Reproducibility Guardrails</div>
    <div class="callout">
      <span>📌</span>
      <span>Keep all runs reproducible on a single 24 GB M4 Pro with pre-flight memory gating (&lt; 19.5 GiB), quiet GPU (&lt; 2 W), and zero cloud API calls.</span>
    </div>

    <div class="sec-h2">3. Next Steps Before Paper Freeze</div>
    <div class="bullet-list">
      <div>• Run interleaved <i>N</i>=20 attention trials and <i>R</i>=5 end-to-end 4B replicates.</div>
      <div>• Export final latency, peak dirty RAM, and DRAM bandwidth figures to <code>wiki/report/figures/</code>.</div>
      <div class="typing-line">• Finalize table of 16K streaming throughput and RAM variance<span class="caret"></span></div>
    </div>
  </div>

  <!-- FLOATING OVERLAY 1 (Top-Left): Light-Mode Pure Metrics Debug Mode -->
  <div class="overlay-debug">
    <div class="hud-hdr">
      <div id="hudStatusDot" class="hud-dot"></div>
      <div class="hud-title">DEBUG MODE</div>
      <div id="hudStrategyCode" class="hud-code"></div>
    </div>
    <div class="hud-div"></div>
    <div id="hudBody"></div>
  </div>

  <!-- FLOATING OVERLAY 2 (Top-Right): Proactive Reminder Pill -->
  <div class="overlay-notify">
    <div class="n-top">
      <span class="n-sparkle">✦</span>
      <div class="n-title">Missing from Experiment Setup</div>
      <span class="n-close">✕</span>
    </div>
    <div class="n-body">
      Don't forget to add the <b>custom Metal kernel investigation</b> (Ring-FA occupancy, Q8 vs. BF16 DRAM traffic &amp; 16K eviction stalls). You previously asked Cursor to get started on this.
    </div>
    <div class="n-hint">⌕ Try searching: Metal Ring-FA kernel ablation</div>
  </div>

<script>
const HUD = __HUD_JSON__;
function clamp01(x) { return Math.min(1, Math.max(0, x)); }
// Crisp Light-Mode Green -> Amber -> Red spectrum (darker lightness for sharp legibility on white glass)
function spectrumCSS(score) {
  return `hsl(${Math.round(128 * (1 - clamp01(score)))}, 78%, 40%)`;
}

(function renderHud() {
  const m = HUD.metrics || {};
  const p = HUD.pressure || {};
  const strat = HUD.strategy || { code: 'S0 FULL_BURST', level: 0, reason: 'idle' };
  const lvl = strat.level ?? 0;
  const col = spectrumCSS(lvl / 3.0);

  document.getElementById('hudStatusDot').style.background = col;
  const codeEl = document.getElementById('hudStrategyCode');
  codeEl.textContent = strat.code;
  codeEl.style.color = col;
  codeEl.style.background = `color-mix(in srgb, ${col} 16%, transparent)`;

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

  const rows = [
    ['Power', fmt(m.system_power_w, 'W', 1), `${cStr} · ${gStr}`, spectrumCSS(pScore)],
    ['Memory', `${(m.mem_used_gib ?? 0).toFixed(1)}/${Math.round(m.mem_total_gib ?? 24)} GB`, memDet, spectrumCSS(mScore)],
    ['Mem Bus', fmt(m.mem_bw_power_w, 'W', 1), busDet, spectrumCSS(bScore)],
    ['Thermals', fmt(m.die_temp_c, '°C', 0), thermDet, spectrumCSS(tScore)],
    ['Agent', 'writing notes', lvl === 0 ? 'burst' : lvl === 1 ? 'steady' : lvl === 2 ? 'paused' : 'trimming', spectrumCSS(aScore)],
  ];
  document.getElementById('hudBody').innerHTML = rows.map(([lbl, val, det, c]) => `
    <div class="metric-row">
      <div class="m-dot" style="background:${c}"></div>
      <div class="m-lbl">${lbl}</div>
      <div class="m-val" style="color:${c}">${val}</div>
      <div class="m-det">${det}</div>
    </div>`).join('');
})();
</script>
</body>
</html>
"""


def render_notion_demo(out_path: Path | None = None) -> Path:
    """Capture a 2× Retina (1160×1240) off-screen Light-Mode Notion + TinyJarvisHUD PNG."""
    mon = SensorMonitor()
    try:
        _ = mon.sample()
        time.sleep(0.35)
        snap = mon.sample()
        policy = AdaptivePolicy(mon.profile)
        dec = policy.evaluate(snap)
    finally:
        mon.close()

    hud_payload: dict[str, Any] = {
        "metrics": {
            "system_power_w": snap.system_power_w,
            "cpu_power_w": snap.cpu_power_w,
            "gpu_power_w": snap.gpu_power_w,
            "mem_used_gib": snap.mem_used_gib,
            "mem_total_gib": snap.mem_total_gib,
            "compress_mbps": snap.compress_mbps,
            "mem_bw_power_w": snap.mem_bw_power_w,
            "gpu_active_pct": snap.gpu_active_pct,
            "die_temp_c": snap.die_temp_c,
            "fan_pct": snap.fan_pct,
        },
        "pressure": dec.pressure.to_dict(),
        "strategy": {
            "code": dec.strategy.short_code,
            "level": int(dec.strategy.value),
            "reason": dec.reason,
        },
    }

    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    dest = out_path or (RESULTS_ROOT / f"{stamp}_notion_demo" / "shot_notion_metal_reminder_light.png")
    dest.parent.mkdir(parents=True, exist_ok=True)

    html = NOTION_HTML_TEMPLATE.replace("__HUD_JSON__", json.dumps(hud_payload))
    with tempfile.NamedTemporaryFile("w", suffix=".html", encoding="utf-8", delete=False) as tf:
        tf.write(html)
        html_path = Path(tf.name)

    try:
        cmd = [
            str(CHROME_BIN),
            "--headless=new",
            "--disable-gpu",
            "--hide-scrollbars",
            "--window-size=580,620",
            "--force-device-scale-factor=2",
            f"--screenshot={dest}",
            f"file://{html_path}",
        ]
        res = subprocess.run(cmd, capture_output=True, check=False, timeout=20)
        if res.returncode != 0 or not dest.exists():
            raise RuntimeError(f"Headless Chrome screenshot failed: {res.stderr.decode('utf-8', 'ignore')}")
    finally:
        html_path.unlink(missing_ok=True)

    print(f"[shot] Saved {dest}", flush=True)
    return dest


if __name__ == "__main__":
    render_notion_demo()
