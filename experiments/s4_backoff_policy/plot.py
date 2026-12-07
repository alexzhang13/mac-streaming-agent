"""Figures 2 and 4, Tables 3 and 5 from results/."""

import json
import math
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1]))
from style import C, apply  # noqa: E402
from benchmark.systems.analyze import t_ci  # noqa: E402

FACTORIAL = [("none", "No agent", C["ref"]), ("loaded_idle", "Agent loaded, idle", "#9e9e9e"),
             ("unthrottled", "Agent unthrottled", C["bad"]),
             ("qos_thread_bg", "OS priority: background thread", "#e07b6f"),
             ("darwin_bg", "OS priority: background process", "#eea59b"),
             ("duty:0.2", "Fixed throttle: 20% on", "#6d6d6d"), ("duty:0.05", "Fixed throttle: 5% on", "#6d6d6d"),
             ("naive", "Pause if machine busy", "#6d6d6d"),
             ("adaptive_v1", "TinyJarvis, no per-app GPU time", "#6d6d6d"), ("adaptive", "TinyJarvis (ours)", C["ours"])]
NAME = {m: n for m, n, _ in FACTORIAL}
BUSY = ["frames", "stream", "build", "ui"]
LATE_FPS = 0.6
ABLATION = [("none", "No agent"), ("unthrottled", "Unthrottled"), ("oracle", "Oracle pause"),
            ("adaptive", "TinyJarvis (ours)"), ("adaptive_v1", "No per-app GPU time"),
            ("adaptive_no_thermal", "No heat rule"), ("adaptive_no_hysteresis", "No slow recovery")]
ABLATION_COLS = [("harm_frames", "Late frames/s", "{:+.1f}"), ("harm_stream", "BW lost (\\%)", "{:+.0f}"),
                 ("harm_build", "Build (\\%)", "{:+.0f}"), ("idle_cyc_per_min", "Notes/min, idle", "{:.0f}"),
                 ("idle_d_w", "Extra W, idle", "{:+.0f}"), ("idle_die_max", "Die $^\\circ$C, idle", "{:.0f}"),
                 ("switches_per_min", "Switches/min", "{:.1f}"), ("react_s", "Pause (s)", "{:.1f}")]


def values(rows, key, mode, fg):
    v = [r[key] for r in rows if r["mode"] == mode and r["fg"] == fg and r.get(key) is not None]
    return [LATE_FPS * x for x in v] if fg == "frames" and key in ("harm", "miss_pct") else v


def fig_harm(rows, plt):
    rows3 = [r for r in FACTORIAL if r[0] != "duty:0.05"]
    panels = [("frames", "miss_pct", "GPU renderer:\nlate frames per second (of 60)", "lower is better"),
              ("stream", "gb_s", "Memory-bound app:\nbandwidth (GB/s)", "higher is better"),
              ("build", "build_s", "Compile:\nbuild time (s)", "lower is better")]
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.4), sharey=True, gridspec_kw=dict(wspace=0.12))
    ys = list(range(len(rows3)))[::-1]
    for ax, (fg, key, title, better) in zip(axes, panels):
        for y, (m, _, col) in zip(ys, rows3):
            v = values(rows, key, m, fg)
            mu = st.fmean(v)
            ax.barh(y, mu, 0.62, color=col, alpha=0.85, zorder=2)
            ax.scatter(v, [y] * len(v), s=5, color="black", alpha=0.5, lw=0, zorder=3)
            ax.text(max(mu, max(v)), y, f"  {mu:.0f}" if mu >= 10 else f"  {mu:.1f}", va="center", fontsize=6.2)
        ax.axvline(st.fmean(values(rows, key, "none", fg)), color=C["ref"], ls="--", lw=0.7)
        ax.set_title(title, fontsize=7.2, fontweight="normal")
        ax.set_xlabel(better, fontsize=6.3, color=C["muted"])
        ax.set_xlim(0, ax.get_xlim()[1] * 1.18)
    ax = axes[3]
    for y, (m, _, col) in zip(ys, rows3):
        for dy, fgs, alpha in ((0.17, ["idle"], 0.35), (-0.17, ["frames", "stream", "build"], 0.9)):
            v = [r["cycles"] / r["dur"] * 60 for r in rows if r["mode"] == m and r["fg"] in fgs and r.get("cycles") is not None]
            if v:
                ax.barh(y + dy, st.fmean(v), 0.32, color=col, alpha=alpha, zorder=2)
                ax.text(st.fmean(v), y + dy, f" {st.fmean(v):.0f}", va="center", fontsize=5.8)
    ax.set_title("The agent's work: notes per minute\n(light: user idle; dark: user busy)", fontsize=7.2, fontweight="normal")
    ax.set_xlabel("more is better", fontsize=6.3, color=C["muted"])
    ax.set_xlim(0, ax.get_xlim()[1] * 1.2)
    axes[0].set_yticks(ys, [r[1] for r in rows3])
    for a in axes[1:]:
        a.tick_params(left=False)
    fig.savefig(HERE / "fig_s4_harm.pdf")
    fig.savefig(HERE / "fig_s4_harm.png", dpi=200)


def tab_full(rows):
    lines, nums = [], {}
    for m in ["unthrottled", "qos_thread_bg", "darwin_bg", "loaded_idle", "duty:0.2", "duty:0.05", "naive",
              "adaptive_v1", "adaptive"]:
        name, cells = NAME[m], []
        for fg in BUSY:
            mu, lo, hi = t_ci(values(rows, "harm", m, fg))
            f = "{:+.1f}" if max(abs(lo), abs(hi)) < 10 else "{:+.0f}"
            cells.append(f"{f.format(mu)} \\scriptsize[{f.format(lo)}, {f.format(hi)}]")
            nums.setdefault(m, {})[fg] = [mu, lo, hi]
        lines.append(f"{name.replace('%', '\\%')} & " + " & ".join(cells) + " \\\\")
    (HERE / "tab_s4_full.tex").write_text(
        "\\begin{tabular}{l rrrr}\n\\toprule\n"
        "Agent & Renderer late frames/s & Memory bandwidth (\\%) & Build time (\\%) & UI wake-ups (pp) \\\\\n\\midrule\n"
        + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    return nums


def tab_ablation(ses):
    def cell(e, key, fmt):
        v = e.get(key)
        if v is None or (isinstance(v["mean"], float) and math.isnan(v["mean"])):
            return "--"
        s = fmt.format(v["mean"] * (LATE_FPS if key == "harm_frames" else 1))
        return s.replace("+0", "0").replace("-0", "0") if s.lstrip("+-") in ("0", "0.0") else s
    lines = [f"{name} & " + " & ".join(cell(ses["summary"][m], k, f) for k, _, f in ABLATION_COLS) + " \\\\"
             for m, name in ABLATION]
    (HERE / "tab_s4_ablation.tex").write_text(
        "\\begin{tabular}{l" + " r" * len(ABLATION_COLS) + "}\n\\toprule\n"
        "Agent & " + " & ".join(h for _, h, _ in ABLATION_COLS) + " \\\\\n\\midrule\n"
        + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")


def fig_timeline(tl, plt):
    style = {"unthrottled": ("unthrottled agent", C["bad"]), "react": ("ReAct, unthrottled", C["alt2"]),
             "adaptive": ("TinyJarvis (ours)", C["ours"])}
    shade = {"idle": ("", "#ffffff"), "frames": ("GPU renderer", "#f3e5f5"), "stream": ("memory-bound app", "#e3f2fd"),
             "build": ("compile", "#fff3e0")}
    fig, ax = plt.subplots(4, 1, figsize=(7.0, 2.45), sharex=True,
                           gridspec_kw=dict(height_ratios=[0.22, 1.0, 0.7, 0.95], hspace=0.62))
    for fg, s, e in tl["phases"]:
        for a in ax:
            a.axvspan(s, e, color=shade[fg][1], lw=0, zorder=0)
        ax[0].text((s + e) / 2, 0.5, shade[fg][0], ha="center", va="center", fontsize=6.8)
    for mode, m in tl["modes"].items():
        lab, col = style[mode]
        for xs, ys in m["experience"]:
            ax[1].plot(xs, ys, color=col, lw=1.0)
        ax[2].plot(range(len(m["tokens_per_s"])), m["tokens_per_s"], color=col, lw=1.0, label=lab)
        if "policy" in m:
            t, s, gpu = zip(*m["policy"])
            ax[3].step(t, s, where="post", color=col, lw=1.2)
            tw = ax[3].twinx()
            tw.plot(t, gpu, color=C["muted"], lw=0.7)
            tw.set_ylabel("other apps' GPU (%)", fontsize=6.8, color=C["muted"])
            tw.spines["right"].set_visible(True)
            tw.set_ylim(0, 100)
    ax[0].set_yticks([])
    ax[0].spines["left"].set_visible(False)
    ax[0].set_title("What the user is doing", fontsize=7.5)
    ax[1].set_ylabel("worse than\nalone (%)")
    ax[1].set_ylim(-5, 105)
    ax[1].set_title("The user's experience: renderer frames missed, memory-bound app's bandwidth lost", fontsize=7.5)
    ax[2].set_ylabel("tokens / s\n(5-s average)")
    ax[2].set_title("The agent's work", fontsize=7.5)
    fig.legend(*ax[2].get_legend_handles_labels(), loc="upper right", bbox_to_anchor=(0.995, 0.995), ncol=3, fontsize=6.5)
    ax[3].set_yticks(range(5), ["S0 full", "S1 20%", "S2 pause", "S3 free", "S4 unload"])
    ax[3].set_ylim(4.5, -0.5)
    build = next(s for fg, s, _ in tl["phases"] if fg == "build")
    ax[3].text(build + 4, 3.55, "paused: CPU rule (busy P-cores), then fan rule (fan stays fast)", fontsize=6.3,
               color=C["ours"], va="center")
    ax[3].set_title("Adaptive policy: mode, and other apps' GPU time (grey)", fontsize=7.5)
    ax[3].set_xlabel("seconds since the agent started")
    fig.savefig(HERE / "fig_s4_timeline.pdf")
    fig.savefig(HERE / "fig_s4_timeline.png", dpi=200)


def main():
    apply()
    import matplotlib.pyplot as plt
    res = HERE / "results"
    rows = json.loads((res / "factorial.json").read_text())
    ses = json.loads((res / "session.json").read_text())
    fig_harm(rows, plt)
    fig_timeline(json.loads((res / "timeline.json").read_text()), plt)
    nums = {"harm_ci": tab_full(rows)}
    tab_ablation(ses)
    for m, _, _ in FACTORIAL:
        idle = [r for r in rows if r["mode"] == m and r["fg"] == "idle"]
        nums.setdefault(m, {}).update(
            idle_sys_w=st.fmean(r["sys_w"] for r in idle),
            idle_die_max=st.fmean(r["die_max"] for r in idle if r.get("die_max") is not None),
            busy_notes_per_min=st.fmean(r["cycles"] / r["dur"] * 60 for r in rows if r["mode"] == m and r["fg"] in BUSY[:3]
                                        and r.get("cycles") is not None) if m != "none" else 0)
    (HERE / "numbers.json").write_text(json.dumps(nums, indent=1))
    print((HERE / "tab_s4_ablation.tex").read_text())


if __name__ == "__main__":
    main()
