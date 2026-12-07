"""Build the paper's Section 4 figures and table from the paper_systems campaigns.

Usage:
  uv run --with matplotlib python experiments/paper_final/make_s4.py \
      --factorial experiments/paper_systems/results/fact_v1 [--sweep experiments/paper_systems/results/sweep_v1] \
      --report ~/Projects/TinyML-Project-Final-Report

Writes:
  main_report/figures/fig_s4_harm.pdf      harm to each foreground workload, per agent mode (paired, 95% t-CI)
  main_report/figures/fig_s4_energy.pdf    duty-cycle sweep: agent throughput and energy per cycle (if --sweep)
  main_report/tables/tab_s4_policy.tex     per-mode summary: work done idle and busy, power, heat, reaction
  experiments/paper_final/out/s4_numbers.json   every number quoted in the text
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "paper_systems"))
from analyze import analyse, t_ci  # noqa: E402

LABEL = {
    "none": "No agent",
    "loaded_idle": "Model loaded, idle",
    "unthrottled": "Unthrottled",
    "qos_thread_bg": "macOS thread QoS: background",
    "darwin_bg": "macOS process background (taskpolicy -b)",
    "duty:0.05": "Static pacing, 5%",
    "duty:0.2": "Static pacing, 20%",
    "naive": "Pause when busy (naive)",
    "adaptive_v1": "Adaptive, own slowdown only",
    "adaptive": "TinyJarvis adaptive",
}
SHORT = {
    "none": "no agent",
    "loaded_idle": "model loaded, not running",
    "unthrottled": "agent at full speed",
    "qos_thread_bg": "full speed, macOS low-priority thread",
    "darwin_bg": "full speed, macOS background process",
    "duty:0.05": "fixed pacing, runs 5% of the time",
    "duty:0.2": "fixed pacing, runs 20% of the time",
    "naive": "pause whenever GPU or CPU is busy",
    "adaptive_v1": "our policy without per-app GPU time",
    "adaptive": "our adaptive policy",
}
ORDER = ["unthrottled", "qos_thread_bg", "darwin_bg", "loaded_idle", "duty:0.2", "duty:0.05", "naive", "adaptive_v1", "adaptive"]
FG_TITLE = {
    "frames": "60 Hz renderer:\nframes missed (pp)",
    "stream": "Memory-bound app:\nbandwidth lost (%)",
    "build": "Compiler build:\nslower (%)",
    "ui": "120 Hz UI thread:\nlate wake-ups (pp)",
}
BUSY = ["frames", "stream", "build", "ui"]


def tex(s: str) -> str:
    return s.replace("%", "\\%")


def per_mode(rows, key, mode, fg):
    return [r[key] for r in rows if r["mode"] == mode and r["fg"] == fg and r.get(key) is not None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--factorial", type=Path, required=True)
    ap.add_argument("--sweep", type=Path)
    ap.add_argument("--report", type=Path, default=Path.home() / "Projects/TinyML-Project-Final-Report")
    a = ap.parse_args()

    sys.path.insert(0, str(HERE))
    from style import C as SC, apply

    apply()
    import matplotlib.pyplot as plt

    res = analyse(a.factorial)
    rows = res["rows"]
    modes = [m for m in ORDER if any(r["mode"] == m for r in rows)]
    nums = {"factorial": str(a.factorial), "reps": max(r["rep"] for r in rows) + 1, "modes": {}}

    # ---------------- Figure 3 (Section 4.1): harm by agent state ----------------
    def colour(m):
        return SC["bad"] if m in ("unthrottled", "qos_thread_bg", "darwin_bg") else (
            SC["ours"] if m == "adaptive" else SC["ref"])

    def harm_fig(show, out_name, height):
        show = [m for m in show if m in modes]
        fig, axes = plt.subplots(1, 4, figsize=(7.0, height), sharey=True)
        ys = list(range(len(show)))[::-1]
        for ax, fg in zip(axes, BUSY):
            for y, m in zip(ys, show):
                v = per_mode(rows, "harm", m, fg)
                if not v:
                    continue
                mean, lo, hi = t_ci(v) if len(v) > 1 else (v[0], v[0], v[0])
                col = colour(m)
                ax.scatter(v, [y] * len(v), s=7, color=col, alpha=0.3, lw=0)
                ax.errorbar([mean], [y], xerr=[[mean - lo], [hi - mean]], fmt="o", color=col, capsize=0, lw=1.2)
                nums["modes"].setdefault(m, {})[f"harm_{fg}"] = dict(mean=mean, lo=lo, hi=hi, n=len(v), all=v)
            ax.axvline(0, color=SC["muted"], lw=0.6)
            ax.set_title(FG_TITLE[fg], fontsize=7.5, fontweight="normal")
            ax.grid(axis="x", color=SC["grid"], lw=0.5)
            ax.set_xlim(left=min(-5, ax.get_xlim()[0]))
        axes[0].set_yticks(ys, [SHORT[m] for m in show])
        for ax in axes[1:]:
            ax.tick_params(left=False)
        fig.supxlabel("harm to the user's work (higher is worse; 0 = same as with no agent)", fontsize=7, y=0.04)
        fig.tight_layout(w_pad=0.8)
        out = a.report / "main_report/figures" / out_name
        fig.savefig(out)
        print("wrote", out)

    # Figure 3: who gets the machine. Rows = ways of running the agent; panels = the user's three programs in their
    # own units, plus the agent's own work. Dashed line: the program alone. Dots: repetitions; bar: mean.
    ROWS3 = [("none", "no agent", SC["ref"]), ("loaded_idle", "model loaded, not running", "#9e9e9e"),
             ("unthrottled", "agent at full speed", SC["bad"]),
             ("qos_thread_bg", "full speed, macOS low-priority thread", "#e07b6f"),
             ("darwin_bg", "full speed, macOS background process", "#eea59b"),
             ("duty:0.2", "fixed pacing, runs 20% of the time", "#6d6d6d"),
             ("naive", "pause whenever GPU or CPU is busy", "#6d6d6d"),
             ("adaptive_v1", "our policy without per-app GPU time", "#6d6d6d"),
             ("adaptive", "our adaptive policy", SC["ours"])]
    ROWS3 = [r for r in ROWS3 if r[0] in modes + ["none"]]
    PANELS = [("frames", "miss_pct", "GPU renderer:\nframes missed (%)", "lower is better"),
              ("stream", "gb_s", "Memory-bound app:\nbandwidth (GB/s)", "higher is better"),
              ("build", "build_s", "Compile:\nbuild time (s)", "lower is better")]

    def raw(m, fg, key):
        return [r[key] for r in rows if r["mode"] == m and r["fg"] == fg and r.get(key) is not None]

    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.4), sharey=True, gridspec_kw=dict(wspace=0.12))
    ys = list(range(len(ROWS3)))[::-1]
    for ax, (fg, key, title, better) in zip(axes, PANELS):
        base = raw("none", fg, key)
        for y, (m, lab, col) in zip(ys, ROWS3):
            v = raw(m, fg, key)
            if not v:
                continue
            mu = st.fmean(v)
            ax.barh(y, mu, 0.62, color=col, alpha=0.85, zorder=2)
            ax.scatter(v, [y] * len(v), s=5, color="black", alpha=0.5, lw=0, zorder=3)
            ax.text(max(mu, max(v)), y, f"  {mu:.0f}" if mu >= 10 else f"  {mu:.1f}", va="center", ha="left", fontsize=6.2, zorder=4)
        if base:
            ax.axvline(st.fmean(base), color=SC["ref"], ls="--", lw=0.7, zorder=1)
        ax.set_title(title, fontsize=7.2, fontweight="normal")
        ax.set_xlabel(better, fontsize=6.3, color=SC["muted"])
        ax.grid(axis="x", color=SC["grid"], lw=0.5, zorder=0)
        ax.set_xlim(0, ax.get_xlim()[1] * 1.18)
    ax = axes[3]
    for y, (m, lab, col) in zip(ys, ROWS3):
        idle = [r["cycles"] / r["dur"] * 60 for r in rows if r["mode"] == m and r["fg"] == "idle" and r.get("cycles") is not None]
        busy = [r["cycles"] / r["dur"] * 60 for r in rows if r["mode"] == m and r["fg"] in ("frames", "stream", "build") and r.get("cycles") is not None]
        if idle:
            ax.barh(y + 0.17, st.fmean(idle), 0.32, color=col, alpha=0.35, zorder=2)
            ax.text(st.fmean(idle), y + 0.17, f" {st.fmean(idle):.0f}", va="center", fontsize=5.8, zorder=4)
        if busy:
            ax.barh(y - 0.17, st.fmean(busy), 0.32, color=col, alpha=0.9, zorder=2)
            ax.text(st.fmean(busy), y - 0.17, f" {st.fmean(busy):.0f}", va="center", fontsize=5.8, zorder=4)
    ax.set_title("The agent's work: notes per minute\n(light: user idle; dark: user busy)", fontsize=7.2, fontweight="normal")
    ax.set_xlabel("more is better", fontsize=6.3, color=SC["muted"])
    ax.grid(axis="x", color=SC["grid"], lw=0.5, zorder=0)
    ax.set_xlim(0, ax.get_xlim()[1] * 1.2)
    axes[0].set_yticks(ys, [r[1] for r in ROWS3])
    for a_ in axes[1:]:
        a_.tick_params(left=False)
    out = a.report / "main_report/figures/fig_s4_harm.pdf"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
    print("wrote", out)

    # ---------------- Table: per-mode summary ----------------
    def mean_of(key, m, fgs):
        v = [x for fg in fgs for x in per_mode(rows, key, m, fg)]
        return st.fmean(v) if v else None

    lines = []
    for m in ["none"] + modes:
        idle_cpm = mean_of("cycles", m, ["idle"])
        dur_idle = mean_of("dur", m, ["idle"])
        busy_cpm = [r["cycles"] / r["dur"] * 60 for r in rows if r["mode"] == m and r["fg"] in ("frames", "stream", "build")]
        e = dict(
            idle_cycles_per_min=(idle_cpm / dur_idle * 60) if idle_cpm is not None and dur_idle else None,
            busy_cycles_per_min=st.fmean(busy_cpm) if busy_cpm else None,
            idle_d_w=t_ci(per_mode(rows, "d_w", m, "idle")) if per_mode(rows, "d_w", m, "idle") else None,
            idle_sys_w=mean_of("sys_w", m, ["idle"]),
            idle_die_max=mean_of("die_max", m, ["idle"]),
            idle_fan_max=mean_of("fan_max", m, ["idle"]),
            die_max_all=max((r["die_max"] for r in rows if r["mode"] == m and r.get("die_max")), default=None),
            j_per_cycle=t_ci(per_mode(rows, "j_per_cycle", m, "idle")) if per_mode(rows, "j_per_cycle", m, "idle") else None,
            throttled_idle=mean_of("throttled_share", m, ["idle"]),
            os_therm_max=max((r["os_therm_max"] for r in rows if r["mode"] == m and r.get("os_therm_max") is not None), default=None),
            react_s=[r["react_s"] for r in rows if r["mode"] == m and r["fg"] in BUSY and r.get("react_s") is not None],
            dwell={k: mean_of(f"dwell_S{k}", m, BUSY) for k in range(5)},
            dwell_idle={k: mean_of(f"dwell_S{k}", m, ["idle"]) for k in range(5)},
        )
        nums["modes"].setdefault(m, {}).update(e)

        def f(x, fmt="{:.0f}"):
            if x is None:
                return "--"
            if fmt == "{:.0f}" and 0 < abs(x) < 9.5:
                return "{:.1f}".format(x)
            return fmt.format(x)

        harms = []
        for fg in BUSY:
            v = per_mode(rows, "harm", m, fg)
            harms.append(f(t_ci(v)[0], "{:+.0f}") if v else "--")
        if m == "none":
            harms = ["0"] * 4
        lines.append(f"{tex(SHORT[m])} & " + " & ".join(harms) + f" & {f(e['idle_cycles_per_min'])} & {f(e['busy_cycles_per_min'])}"
                     f" & {f(e['idle_sys_w'], '{:.1f}')} & {f(e['idle_die_max'])} & {f(e['idle_fan_max'])}"
                     f" & {f(st.median(e['react_s']) if e['react_s'] else None, '{:.1f}')} \\\\")
    tab = ("\\begin{tabular}{l rrrr rr rrr r}\n\\toprule\n"
           " & \\multicolumn{4}{c}{Harm to the user's work} & \\multicolumn{2}{c}{Notes per minute} & \\multicolumn{3}{c}{With the user idle} & \\\\\n"
           "\\cmidrule(lr){2-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-10}\n"
           "Agent & Frames & BW & Build & UI & idle & busy & W & die\\,$^\\circ$C & fan rpm & pause s \\\\\n\\midrule\n"
           + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    out_tab = a.report / "main_report/tables/tab_s4_policy.tex"
    out_tab.write_text(tab)
    print("wrote", out_tab)
    print(tab)

    # ---------------- Figure 5 (Section 4.4): work done when the user is idle vs frames dropped when the user renders
    POL = ["unthrottled", "qos_thread_bg", "darwin_bg", "duty:0.2", "duty:0.05", "naive", "adaptive_v1", "adaptive"]
    POL = [m for m in POL if m in modes]
    fig, ax = plt.subplots(figsize=(7.0, 2.3))
    key = []
    for n, m in enumerate(POL, 1):
        idle = [r["cycles"] / r["dur"] * 60 for r in rows if r["mode"] == m and r["fg"] == "idle" and r.get("cycles") is not None]
        v = [r["miss_pct"] for r in rows if r["mode"] == m and r["fg"] == "frames" and r.get("miss_pct") is not None]
        if not idle or not v:
            continue
        x, mean = st.fmean(idle), st.fmean(v)
        lo, hi = (t_ci(v)[1], t_ci(v)[2]) if len(v) > 1 else (mean, mean)
        col = colour(m)
        ax.errorbar([x], [mean], yerr=[[mean - lo], [hi - mean]], fmt="o", color=col, ms=9, capsize=0, lw=1.0, zorder=3)
        ax.text(x, mean, str(n), color="white", fontsize=6.5, ha="center", va="center", fontweight="bold", zorder=4)
        key.append((n, SHORT[m], col))
    base = [r["miss_pct"] for r in rows if r["mode"] == "none" and r["fg"] == "frames" and r.get("miss_pct") is not None]
    if base:
        ax.axhline(st.fmean(base), color=SC["ref"], ls="--", lw=0.7)
        ax.text(ax.get_xlim()[1], st.fmean(base) + 2, "renderer alone ", ha="right", fontsize=6.3, color=SC["ref"])
    ax.set_xlabel("notes the agent writes per minute while the user is idle (more is better)")
    ax.set_ylabel("extra frames missed (pp) while\nthe user renders (less is better)")
    ax.grid(color=SC["grid"], lw=0.5, zorder=0)
    ax.set_ylim(-8, 110)
    for k, (n, lab, col) in enumerate(key):
        fig.text(0.79, 0.86 - k * 0.095, f"{n}  {lab}", color=col, fontsize=6.6, va="center")
    fig.subplots_adjust(right=0.77)
    out = a.report / "main_report/figures/fig_s4_tradeoff.pdf"
    fig.savefig(out, bbox_inches="tight")
    print("wrote", out)

    # ---------------- Appendix table: full harm with paired 95% t-intervals ----------------
    full = []
    for m in modes:
        cells = []
        for fg in BUSY:
            v = per_mode(rows, "harm", m, fg)
            if not v:
                cells.append("--")
                continue
            mu, lo, hi = t_ci(v)
            fm = "{:+.1f}" if max(abs(lo), abs(hi)) < 10 else "{:+.0f}"
            cells.append(f"{fm.format(mu)} \\scriptsize[{fm.format(lo)}, {fm.format(hi)}]")
            nums.setdefault("harm_ci", {}).setdefault(m, {})[fg] = [mu, lo, hi, len(v)]
        full.append(f"{tex(SHORT[m])} & " + " & ".join(cells) + " \\\\")
    n_rep = len({r["rep"] for r in rows})
    tab_full = ("\\begin{table}[H]\n\\centering\n"
                f"\\caption{{\\red{{Harm to each foreground, mean and paired 95\\% $t$-interval over {n_rep} repetitions. "
                "Frames and UI: extra percentage points of missed frames or late wake-ups; bandwidth: \\% lost; build: \\% slower. "
                "An interval that contains 0 means no detectable harm.}}\n\\label{tab:s4-full}\n\\footnotesize\n"
                "\\resizebox{\\linewidth}{!}{\\begin{tabular}{l rrrr}\n\\toprule\n"
                "Agent & Renderer frames (pp) & Memory bandwidth (\\%) & Build time (\\%) & UI wake-ups (pp) \\\\\n\\midrule\n"
                + "\n".join(full) + "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n")
    out_full = a.report / "main_report/tables/tab_s4_full.tex"
    out_full.write_text(tab_full)
    print("wrote", out_full)

    # ---------------- Figure: duty sweep ----------------
    if a.sweep:
        sres = analyse(a.sweep)
        srows = sres["rows"]
        base = defaultdict(list)
        for r in srows:
            if r["mode"] == "none":
                base[r["rep"]].append(r["sys_w"])
        lv = defaultdict(lambda: defaultdict(list))
        for r in srows:
            if r["mode"] == "none" or r.get("sys_w") is None or not base.get(r["rep"]):
                continue
            dw = r["sys_w"] - st.fmean(base[r["rep"]])
            lv[r["mode"]]["cpm"].append(r["cycles"] / r["dur"] * 60)
            lv[r["mode"]]["dw"].append(dw)
            lv[r["mode"]]["jpc"].append(dw * r["dur"] / r["cycles"] if r["cycles"] else None)
            lv[r["mode"]]["pstate"].append(r.get("pstate"))
            lv[r["mode"]]["die"].append(r.get("die_max"))
            lv[r["mode"]]["fan"].append(r.get("fan_max"))
            lv[r["mode"]]["tok_s"].append(r["tok_s"])
        nums["sweep"] = {k: {kk: t_ci([x for x in vv if x is not None]) for kk, vv in v.items()} for k, v in lv.items()}
        duty = sorted([k for k in lv if k.startswith("duty:")], key=lambda k: float(k.split(":")[1]))
        xs = [float(k.split(":")[1]) * 100 for k in duty] + ([100.0] if "unthrottled" in lv else [])
        keys = duty + (["unthrottled"] if "unthrottled" in lv else [])
        fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.0))
        full = nums["sweep"]["unthrottled"]["cpm"][0] if "unthrottled" in nums["sweep"] else None
        panels = [("cpm", "notes per minute"), ("jpc", "extra energy per note (J)"), ("die", "max die temperature (°C)")]
        for ax, (k, yl) in zip(axes, panels):
            ms = [nums["sweep"][kk][k] for kk in keys]
            ax.errorbar(xs, [m[0] for m in ms], yerr=[[m[0] - m[1] for m in ms], [m[2] - m[0] for m in ms]], fmt="o-",
                        ms=3, color="#333333", capsize=1.5, lw=1, label="sleep after every step")
            if k == "cpm" and full:  # what pacing would give if work scaled with the duty cycle
                ax.plot([0, 100], [0, full], ":", color="#888888", lw=0.9, label="proportional to duty")
            if k == "jpc":
                ax.set_ylim(0, 120)  # below 20% duty a block holds a handful of notes: the estimate is noise
            for b, mk, lab in (("burst:2:8", "s", "bursts, 2 s on / 8 s off"), ("burst:5:20", "^", "bursts, 5 s on / 20 s off")):
                if b in nums["sweep"]:
                    v = nums["sweep"][b][k]
                    ax.errorbar([20], [v[0]], yerr=[[v[0] - v[1]], [v[2] - v[0]]], fmt=mk, ms=4, color="#c0392b",
                                capsize=1.5, label=lab)
            ax.set_xlabel("share of time running (%)")
            ax.set_ylabel(yl)
            ax.grid(color="#eeeeee", lw=0.5)
        axes[0].legend(fontsize=5.8, loc="upper left", frameon=False)
        fig.tight_layout(w_pad=1.0)
        out = a.report / "main_report/figures/fig_s4_energy.pdf"
        fig.savefig(out, bbox_inches="tight")
        print("wrote", out)

    (HERE / "out").mkdir(exist_ok=True)
    (HERE / "out/s4_numbers.json").write_text(json.dumps(nums, indent=1, default=str))
    print("wrote", HERE / "out/s4_numbers.json")


if __name__ == "__main__":
    main()
