"""Decode speed over a 131K-token stream (fig_long_stream.pdf) and the Section 3.3 / Appendix D numbers."""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from style import C, WIDTH, apply  # noqa: E402

SERIES = [("ring_q8", "16K window, our kernels", C["ours"], "-"),
          ("ring_q8_stock", "16K window, stock MLX attention", C["alt2"], "--"),
          ("stock_bf16", "mlx-lm, full context (bf16)", C["ref"], "-"),
          ("stock_q8", "mlx-lm, full context (q8)", C["ref"], ":")]


def llama():
    pts = {}
    for line in (HERE / "results" / "llamacpp.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["n_gen"] and r["type_k"] == "q8_0":
            pts[r["n_depth"]] = r["avg_ts"]
    return sorted(pts.items())


def main():
    apply()
    import matplotlib.pyplot as plt
    sweep = {k: json.loads((HERE / "results" / f"{k}.json").read_text())["points"] for k, *_ in SERIES}
    fig, ax = plt.subplots(figsize=(WIDTH / 2, 2.2))
    for k, label, color, ls in SERIES:
        ax.plot([p["fed_tokens"] / 1000 for p in sweep[k]], [p["decode_tok_s"] for p in sweep[k]], ls, color=color, label=label)
    lp = llama()
    ax.plot([d / 1000 for d, _ in lp], [t for _, t in lp], "o-", color=C["bad"], label="llama.cpp, full context (q8)")
    ax.set_xlabel("tokens streamed (K)")
    ax.set_ylabel("decode (tok/s)")
    ax.set_ylim(0, 50)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1))
    fig.savefig(HERE / "fig_long_stream.pdf")
    fig.savefig(HERE / "fig_long_stream.png", dpi=200)

    def at(k, kt):
        return min(sweep[k], key=lambda p: abs(p["fed_tokens"] - kt * 1000))["decode_tok_s"]
    nums = {k: {f"{kt}K": at(k, kt) for kt in (3, 12, 19, 51, 116, 131)} for k, *_ in SERIES}
    nums["llamacpp_q8"] = {f"{d // 1024}K": t for d, t in lp}
    (HERE / "numbers.json").write_text(json.dumps(nums, indent=1))
    print(json.dumps(nums, indent=1))


if __name__ == "__main__":
    main()
