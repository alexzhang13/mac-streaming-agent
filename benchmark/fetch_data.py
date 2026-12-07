"""Download and build every benchmark dataset into benchmark/data/."""

import json
import subprocess
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq

from benchmark.long_horizon.emem_crafter import build_emem_crafter_200
from benchmark.long_horizon.proagent_adapter import fetch_proagentbench_200

DATA = Path(__file__).resolve().parent / "data"
HF = "https://huggingface.co/datasets"
OOLONG_SHARDS = [3, 4, 8, 9, 11, 12, 16, 17, 20, 21, 24, 25, 29]
MAB_SPLITS = ["Accurate_Retrieval", "Conflict_Resolution", "Test_Time_Learning", "Long_Range_Understanding"]
MTEVAL = ["recollection_multi_cls", "recollection_single_cls",
          "recollection_multi_global-inst", "recollection_single_global-inst"]
TAU2_COMMIT = "65e418bb7cea9cbf546811ac9ec96e7f4468e6c4"


def get(url, dest):
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        print("download", url)
        urllib.request.urlretrieve(url, dest)
    return dest


def oolong():
    root = DATA / "oolong_synth"
    rows = []
    for i in OOLONG_SHARDS:
        rows += pq.read_table(get(f"{HF}/oolongbench/oolong-synth/resolve/main/data/test-{i:05d}-of-00041.parquet",
                                  root / f"test-{i:05d}.parquet")).to_pylist()
    windows, questions, seen = [], [], set()
    for r in rows:
        key = (r["dataset"], int(r["context_len"]), int(r["context_window_id"]))
        if key[1] not in (32768, 65536, 131072):
            continue
        if key not in seen:
            seen.add(key)
            windows.append(dict(dataset=key[0], context_len=key[1], context_window_id=key[2], text=r["context_window_text"]))
        questions.append(dict(id=int(r["id"]), context_len=key[1], dataset=key[0], question=r["question"],
                              task_group=r["task_group"], task=r["task"], answer=r["answer"],
                              answer_type=r["answer_type"], context_window_id=key[2]))
    (root / "windows.jsonl").write_text("".join(json.dumps(w) + "\n" for w in windows))
    (root / "questions.jsonl").write_text("".join(json.dumps(q) + "\n" for q in questions))


def mab():
    root = DATA / "memoryagentbench"
    out = []
    for split in MAB_SPLITS:
        path = get(f"{HF}/ai-hyz/MemoryAgentBench/resolve/main/data/{split}-00000-of-00001.parquet", root / f"{split}.parquet")
        for r in pq.read_table(path).to_pylist():
            src = r["metadata"]["source"]
            if split == "Accurate_Retrieval" and src not in ("eventqa_65536", "eventqa_131072"):
                continue
            if split == "Test_Time_Learning" and not src.startswith("icl_"):
                continue
            if split == "Long_Range_Understanding" and src != "detective_qa":
                continue
            out.append(dict(split=split, source=src, context=r["context"], questions=list(r["questions"]),
                            answers=[list(a) for a in r["answers"]]))
    (root / "mab.jsonl").write_text("".join(json.dumps(o) + "\n" for o in out))


def mteval():
    root = DATA / "mt_eval"
    for f in MTEVAL:
        get(f"{HF}/wckwan/MT-Eval/resolve/main/{f}.jsonl", root / f"{f}.jsonl")
    get("https://raw.githubusercontent.com/KwanWaiChung/MT-Eval/main/utils/global_inst.py", root / "global_inst.py")


def tau2():
    root = DATA / "tau2-bench"
    if not root.exists():
        subprocess.run(["git", "clone", "https://github.com/sierra-research/tau2-bench", str(root)], check=True)
    subprocess.run(["git", "checkout", "-q", TAU2_COMMIT], cwd=root, check=True)
    subprocess.run(["uv", "sync", "--python", "3.12"], cwd=root, check=True)


if __name__ == "__main__":
    fetch_proagentbench_200()
    build_emem_crafter_200()
    oolong()
    mab()
    mteval()
    tau2()
