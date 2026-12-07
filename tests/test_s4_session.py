"""make_s4_session.py on synthetic session logs with injected effects (experiments/paper_final/fake_session.py).
No model, GPU or benchmark is involved. Set FAKE_SESSION_ROOT to choose where the synthetic logs are written
(default: pytest's tmp_path)."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/paper_final"))
sys.path.insert(0, str(ROOT / "experiments/paper_systems"))

import fake_session as fake  # noqa: E402
import make_s4_session as s4  # noqa: E402
from analyze import t_ci  # noqa: E402


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    base = Path(os.environ.get("FAKE_SESSION_ROOT") or tmp_path_factory.mktemp("fake_session"))
    sess, e10 = fake.generate(base / "sess"), fake.generate_e10(base / "e10")
    report, out_json = base / "report", base / "s4_session_numbers.json"
    subprocess.run([sys.executable, str(ROOT / "experiments/paper_final/make_s4_session.py"), str(sess), "--e10", str(e10),
                    "--report", str(report), "--json", str(out_json)], check=True, cwd=ROOT, capture_output=True)
    nums = json.loads(out_json.read_text())
    tabs = report / "main_report/tables"
    return dict(nums=nums, s=nums["session"]["summary"], tab=(tabs / "tab_s4_ablation.tex").read_text(),
                full=(tabs / "tab_s4_ablation_full.tex").read_text(), e10=(tabs / "tab_s4_e10.tex").read_text())


def m(run, mode, key):
    return run["s"][mode][key]["mean"]


def test_harm_recovers_injected_effects(run):
    E = fake.EFFECTS
    for mode in ["unthrottled", "adaptive", "adaptive_v1", "adaptive_no_hysteresis"]:
        for fg in ["frames", "stream", "build", "launch"]:
            e = run["s"][mode][f"harm_{fg}"]
            assert e["all"] == pytest.approx(E[mode][fg], abs=1e-6), (mode, fg)
            mu, lo, hi = t_ci(E[mode][fg])
            assert (e["mean"], e["lo"], e["hi"]) == pytest.approx((mu, lo, hi)), (mode, fg)
    assert m(run, "unthrottled", "harm_frames") == pytest.approx(90)  # includes the skipped-frame accounting
    assert m(run, "adaptive", "harm_frames") == pytest.approx(1)
    for fg in ["frames", "stream", "build"]:
        assert m(run, "none", f"harm_{fg}") == 0


def test_build_against_pooled_none(run):
    b = fake.BASE["build_s"]
    pooled = sum(b) / len(b)
    want = [100 * (b[r] * (1 + fake.EFFECTS["unthrottled"]["build"][r] / 100) / pooled - 1) for r in range(2)]
    assert run["s"]["unthrottled"]["harm_build_pooled"]["all"] == pytest.approx(want)


def test_work_energy_heat(run):
    rec = fake.EFFECTS["adaptive"]["recover"]
    idle_s = sum(d for f, d in fake.SCRIPT if f == "idle")
    assert m(run, "unthrottled", "idle_cyc_per_min") == pytest.approx(30)
    assert m(run, "unthrottled", "busy_cyc_per_min") == pytest.approx(30)
    assert m(run, "unthrottled", "idle_tok_per_min") == pytest.approx(100 * 2 * 60)
    # two idle phases follow a busy one; adaptive stays paused for `recover` s in each
    assert m(run, "adaptive", "idle_cyc_per_min") == pytest.approx(24 * (idle_s - 2 * rec) / idle_s)
    assert m(run, "adaptive_no_hysteresis", "idle_cyc_per_min") == pytest.approx(24)
    assert m(run, "none", "idle_cyc_per_min") == 0
    assert m(run, "unthrottled", "idle_d_w") == pytest.approx(15)
    assert m(run, "adaptive", "idle_d_w") == pytest.approx(10)
    for mode in fake.MODES:  # the 99 °C cooldown sample before agent_go must not count
        assert m(run, mode, "die_max") == fake.EFFECTS[mode]["die"]
        assert m(run, mode, "fan_max") == fake.EFFECTS[mode]["fan"]


def test_policy_reaction_and_switches(run):
    block_min = sum(d for _, d in fake.SCRIPT) / 60
    assert m(run, "adaptive", "switches_per_min") == pytest.approx(7 / block_min)
    assert "switches_per_min" not in run["s"]["unthrottled"]
    assert m(run, "adaptive", "react_s") == pytest.approx(1.5)
    assert m(run, "adaptive_v1", "react_s") == pytest.approx(6.0)
    assert m(run, "adaptive", "recover_s") == pytest.approx(10.0)
    assert m(run, "adaptive_no_hysteresis", "recover_s") == pytest.approx(0.5)
    # stream and launch start while the agent is already paused: excluded from time-to-pause
    assert m(run, "adaptive", "already_paused") == 2
    assert m(run, "adaptive", "n_react") == 2


def test_launch_memory(run):
    assert m(run, "adaptive", "fp_before_gib") == pytest.approx(fake.FP_LOADED)
    assert m(run, "adaptive", "fp_min_gib") == pytest.approx(fake.FP_UNLOADED)
    assert m(run, "unthrottled", "fp_min_gib") == pytest.approx(fake.FP_LOADED)
    assert m(run, "unthrottled", "swap_growth_gib") == pytest.approx(0.8)
    assert m(run, "adaptive", "swap_growth_gib") == pytest.approx(0.05)
    assert m(run, "adaptive", "unloads") == 1


def test_tables(run):
    tab = run["tab"]
    assert "Adaptive (ours) & +1.0 & +1 & +2 & 16 & 70 & 3.0 & 1.5 \\\\" in tab
    assert "No GPU accounting & +30.0 & +20 & +10 & 16 & 75 & 3.0 & 6.0 \\\\" in tab
    assert "No slow recovery &" in tab
    assert "Unthrottled & +90.0 & +40 & +50 & 30 & 95 & -- & -- \\\\" in tab
    assert "No agent & 0.0 & 0 & 0 & 0 & 50 & -- & -- \\\\" in tab
    assert "No heat rule" not in tab  # not in the synthetic session
    assert "\\scriptsize[" not in tab and "\\scriptsize[+64.6, +115.4]" in run["full"]
    assert "Bandwidth lost (\\%)" in tab and "95\\% $t$-interval" in run["full"]
    assert tab.index("Adaptive (ours)") < tab.index("No GPU accounting") < tab.index("Unthrottled") < tab.index("No agent")


def test_e10_table(run):
    e = run["e10"]
    assert "Full context (ReAct), unthrottled & 50 & 100 & 15.0 & 34.0 \\\\" in e
    assert "Window + search + code, unthrottled & 75 & 100 & 3.5 & 4.7 \\\\" in e
    assert "Window + search + code, adaptive (ours) & 100 & 75 & 7.0 & 7.8 \\\\" in e
    assert run["nums"]["e10"]["table"]["adaptive"]["coverage"] == 0.75


def test_fg_metrics_and_escaping():
    w = s4.fg_metrics("webgl", [{"event": "start"}, {"n": 4, "missed": 1, "dt": [16, 17, 30, 16]},
                                {"n": 4, "missed": 3, "dt": [40, 30, 26, 16]}])
    assert w["miss_pct"] == pytest.approx(50)
    f = s4.fg_metrics("frames", [{"frame_ms": 30, "missed": True, "skipped": 2}, {"frame_ms": 8, "missed": False}])
    assert f["miss_pct"] == pytest.approx(75)  # (1 + 2) / (2 + 2)
    assert s4.tex("Static 5% duty_x") == "Static 5\\% duty\\_x"
