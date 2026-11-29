"""Download compact real long-context evaluation datasets (BABILong + LongMemEval-S 60-Q subset).

Keeps total disk usage under ~95 MB:
  - BABILong (`RMT-team/babilong`): qa1, qa2, qa3 at 4k, 16k, 32k (~62 MB total)
  - LongMemEval-S (`xiaowu0162/longmemeval-cleaned`): streams `longmemeval_s_cleaned.json`,
    extracts a deterministic stratified 60-question subset (10 per question_type, including
    abstention items), saves `longmemeval_s_60.json` (~30 MB), and deletes the 277 MB temp file.

Run with: `uv run python experiments/benchmarks/fetch_datasets.py`
"""

from __future__ import annotations

import json
import urllib.request
from collections import defaultdict
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"
BABILONG_DIR = DATA_DIR / "babilong"
LME_DIR = DATA_DIR / "longmemeval"
OOLONG_DIR = DATA_DIR / "oolong"

BABILONG_BASE = "https://huggingface.co/datasets/RMT-team/babilong/resolve/main/data"
LME_S_URL = "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json"
OOLONG_VAL7_URL = "https://huggingface.co/datasets/oolongbench/oolong-synth/resolve/main/data/validation-00007-of-00009.parquet"


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1000:
        print(f"  [cached] {dest.relative_to(DATA_DIR)} ({dest.stat().st_size / 1e6:.2f} MB)")
        return
    print(f"  [fetch ] {url} -> {dest.name} ...", flush=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dest)
    print(f"           done ({dest.stat().st_size / 1e6:.2f} MB)")


def fetch_babilong() -> None:
    print("1. Fetching BABILong (qa1..qa3 @ 4k, 16k, 32k)...")
    for task in ("qa1", "qa2", "qa3"):
        for length in ("4k", "16k", "32k"):
            url = f"{BABILONG_BASE}/{task}/{length}.json"
            dest = BABILONG_DIR / task / f"{length}.json"
            _download(url, dest)


def fetch_longmemeval_compact(per_type: int = 10) -> None:
    out_path = LME_DIR / "longmemeval_s_60.json"
    if out_path.exists() and out_path.stat().st_size > 100_000:
        print(f"2. [cached] {out_path.relative_to(DATA_DIR)} ({out_path.stat().st_size / 1e6:.2f} MB)")
        return

    print("2. Fetching LongMemEval-S (temporary 277 MB -> compact 60-Q stratified subset)...")
    tmp_full = LME_DIR / "_tmp_longmemeval_s_cleaned.json"
    try:
        _download(LME_S_URL, tmp_full)
        raw = json.loads(tmp_full.read_text(encoding="utf-8"))
        by_type: dict[str, list[dict]] = defaultdict(list)
        for item in raw:
            by_type[item["question_type"]].append(item)

        subset: list[dict] = []
        print("   Stratified breakdown:")
        for qtype in sorted(by_type):
            items = by_type[qtype]
            # Preserve a mix of regular and _abs (abstention) items if present
            abs_items = [x for x in items if str(x.get("question_id", "")).endswith("_abs")]
            reg_items = [x for x in items if not str(x.get("question_id", "")).endswith("_abs")]
            n_abs = min(2, len(abs_items))
            picked = reg_items[: per_type - n_abs] + abs_items[:n_abs]
            subset.extend(picked)
            print(f"     - {qtype:<26}: {len(picked)} picked ({n_abs} abstention) from {len(items)}")

        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(subset, ensure_ascii=False), encoding="utf-8")
        print(f"   Saved {len(subset)} items to {out_path.name} ({out_path.stat().st_size / 1e6:.2f} MB)")
    finally:
        if tmp_full.exists():
            tmp_full.unlink()
            print("   Deleted temporary 277 MB full file.")


def fetch_oolong_trec_256k() -> None:
    """Stream-extract all 50 OOLONG trec_coarse 256K rows (1.26 MB deduplicated JSON)."""
    out_path = OOLONG_DIR / "trec_coarse_256k.json"
    if out_path.exists() and out_path.stat().st_size > 100_000:
        print(f"3. [cached] {out_path.relative_to(DATA_DIR)} ({out_path.stat().st_size / 1e6:.2f} MB)")
        return
    import fsspec
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    print("3. Fetching OOLONG trec_coarse @ 256K (validation-00007 shard -> compact JSON)...")
    cols = [
        "id", "context_len", "dataset", "context_window_text", "question",
        "task_group", "task", "answer", "answer_type", "input_subset",
        "num_labels", "context_window_id",
    ]
    with fsspec.filesystem("https").open(OOLONG_VAL7_URL, "rb") as f:
        tbl = pq.ParquetFile(f).read(columns=cols)
    sub = tbl.filter(pc.and_(pc.equal(tbl["dataset"], "trec_coarse"), pc.equal(tbl["context_len"], 262144))).to_pylist()
    contexts: dict[str, str] = {}
    questions: list[dict] = []
    for r in sub:
        cid = str(r["context_window_id"])
        contexts.setdefault(cid, r["context_window_text"])
        questions.append({k: v for k, v in r.items() if k != "context_window_text"})
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"contexts": contexts, "questions": questions}, ensure_ascii=False), encoding="utf-8")
    print(f"   Saved {len(questions)} questions ({len(contexts)} unique 256K contexts) -> {out_path.name} ({out_path.stat().st_size / 1e6:.2f} MB)")


def main() -> int:
    fetch_babilong()
    fetch_longmemeval_compact(per_type=10)
    fetch_oolong_trec_256k()
    total_mb = sum(p.stat().st_size for p in DATA_DIR.rglob("*") if p.is_file()) / 1e6
    print(f"\nTotal disk used under {DATA_DIR}: {total_mb:.2f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
