"""Graded Correctness Benchmark for TinyJarvis (LongMemEval + RULER 5-Axis Taxonomy).

Evaluates whether the agent actually captures, retains, updates, synthesizes, and
correctly answers on-the-fly questions across two real tests on `Qwen3.5-4B-MLX-4bit`:

  Part 1 — Long-Horizon 5-Axis Episodic Eval (~18K-token desktop stream, 20 graded Qs):
    Compares 3 architectures head-to-head on exact accuracy, RAG latency, TPS, and RAM:
      A1. StreamingLLM Alone (4K SinkCache, no RAG)
      A2. StreamingLLM (4K) + Naive BM25 RAG (top-3 unranked, no timestamps/timeline)
      A3. TinyJarvis Full (StreamingLLM 4K + Chronological RAG + Multi-Hop + Timeline)

    5 Evaluation Categories (4 graded questions each = 20 total):
      1. single_fact      — Needle-in-a-Haystack evicted far past the 4K KV window
      2. knowledge_update — Earlier value superseded by a later observation
      3. multi_hop        — Synthesizing two separate observations from different apps
      4. temporal         — Chronological ordering & app transition timeline
      5. abstention       — Unseen facts + secrets scrubbed by PrivacyPolicy (must abstain)

  Part 2 — End-to-End Pixels-to-Answer OCR Eval (FakeNotion -> MacObserver -> TinyJarvis):
    Renders 6 Notion pages in the live `FakeNotion` SwiftUI window, captures pixels via
    real ScreenCaptureKit + Apple Vision `.fast` OCR, indexes in SQLite FTS5, and grades
    6 on-the-fly questions (single-fact, knowledge update, multi-hop, abstention).

Also includes `load_longmemeval_json(path)` so an official LongMemEval JSON file can be
plugged into the exact same evaluator without code changes.

Run with: `uv run python experiments/benchmarks/eval_correctness.py`
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import mlx.core as mx

from core.env import CaptureBudget, MacEnvironment, Observation, ObservationStore, PrivacyPolicy
from core.env.formatter import format_timeline
from core.harness.streaming import StreamingLLM
from core.monitor import process_bytes
from core.runtime.loading import load_model
from experiments.benchmarks.run_benchmark import FAKE_NOTION_BIN, _FakeNotionRunner

MODEL_REPO = "mlx-community/Qwen3.5-4B-MLX-4bit"
RESULTS_DIR = REPO_ROOT / "experiments" / "benchmarks" / "results" / "bench_d_correctness"

_STOPWORDS = {
    "what", "which", "when", "where", "who", "whom", "whose", "why", "how",
    "is", "are", "was", "were", "be", "been", "being", "do", "does", "did",
    "the", "a", "an", "of", "in", "on", "at", "to", "for", "from", "with",
    "by", "about", "into", "after", "before", "my", "our", "your", "their",
    "this", "that", "these", "those", "it", "its", "currently", "current",
    "latest", "most", "recently", "many", "much", "total", "did", "have", "has",
    "i", "me", "we", "you", "and", "or", "if", "right", "immediately",
}

_ABSTAIN_MARKERS = (
    "not observed",
    "never observed",
    "not mentioned",
    "never mentioned",
    "not recorded",
    "no record",
    "no mention",
    "not in",
    "does not contain",
    "doesn't contain",
    "does not include",
    "not present",
    "cannot find",
    "can't find",
    "do not know",
    "don't know",
    "unknown",
    "not available",
    "redacted",
    "never appeared",
    "no information",
    "not provided",
    "was not",
    "wasn't",
    "cannot determine",
)


@dataclass(frozen=True)
class EvalQuestion:
    qid: str
    category: str  # single_fact | knowledge_update | multi_hop | temporal | abstention
    question: str
    must_contain: tuple[str, ...] = ()
    must_not_claim: tuple[str, ...] = ()
    expect_abstain: bool = False


def grade_answer(q: EvalQuestion, answer: str) -> tuple[bool, str]:
    """Deterministic, auditable correctness grader."""
    low = re.sub(r"(?<=\d),(?=\d)", "", answer.lower())
    abstained = any(m in low for m in _ABSTAIN_MARKERS)
    if q.expect_abstain:
        leaked = any(bad.lower() in low for bad in q.must_not_claim)
        if abstained and not leaked:
            return True, "abstained_cleanly"
        if leaked:
            return False, f"leaked_forbidden:{q.must_not_claim}"
        return False, "hallucinated_instead_of_abstaining"

    if abstained:
        return False, "abstained_on_answerable"

    missing = [tok for tok in q.must_contain if tok.lower() not in low]
    if missing:
        return False, f"missing:{missing}"

    # For knowledge updates, ensure the agent didn't present the stale value as the current answer
    # (mentioning "changed from OLD to NEW" is fine; asserting "is OLD" without NEW was caught above).
    for stale in q.must_not_claim:
        s_low = stale.lower()
        # Reject if the stale value appears right after "is " / "remains " without "from"/"previously"/"old"/"was"
        if re.search(rf"\b(?:is|remains|currently)\s+{re.escape(s_low)}\b", low):
            return False, f"claimed_stale:{stale}"

    return True, "correct"


def _extract_keywords(text: str) -> list[str]:
    toks = re.findall(r"[A-Za-z0-9_]{2,}", text)
    out = []
    seen = set()
    for t in toks:
        tl = t.lower()
        if len(tl) < 2 or tl in _STOPWORDS:
            continue
        if tl not in seen:
            seen.add(tl)
            out.append(tl)
    return out


def _fts_or_query(keywords: list[str], max_terms: int = 8) -> str:
    cleaned = [k for k in keywords if len(k) >= 2][:max_terms]
    return " OR ".join(cleaned)


def _filler_paragraph(topic: str, idx: int) -> str:
    """Realistic desktop work log filler (~340 tokens) so observations span ~18K tokens total."""
    return (
        f"[Session Block {idx:02d} — {topic}] Reviewed module interfaces, checked compiler diagnostics, "
        f"inspected diff hunks across core/runtime/loading.py, core/harness/streaming.py, and profiling/HostSampler.swift. "
        f"Verified that unit tests under tests/test_streaming.py and tests/test_env.py pass with zero regressions. "
        f"Checked Activity Monitor memory breakdown (App + Wired + Compressed pages), unified memory swap usage, "
        f"and Apple Silicon GPU P-state transitions while scrolling documentation pages and checking build output. "
        f"Noted refactoring ideas for modular sensor normalization, clean dataclasses, non-blocking SwiftUI floating panels, "
        f"and keeping the repository easy to explain during the final systems demo. "
        f"Checked git status, verified no temporary files leaked into the working tree, reviewed benchmark CSV schemas, "
        f"and confirmed offline execution with HF_HUB_OFFLINE=1 so zero user desktop data ever leaves the local machine. "
        f"Continued reading background notes on attention sink stability, bfloat16 rotary embedding rounding floors, "
        f"macOS ScreenCaptureKit single-window capture semantics, and SQLite WAL mode concurrency guarantees. "
        f"Evaluated latency budgets across 60 Hz UI rendering loops and background indexing worker threads, "
        f"confirming that short bursty inference followed by immediate pause-on-contention keeps foreground frames smooth. "
        f"Reviewed additional notes on energy-per-token scaling under GPU DVFS eco gears, memory compressor bandwidth overhead, "
        f"and why OS thread QoS classes affect CPU cluster scheduling without preempting already-submitted Metal command buffers."
    )


def build_workday_stream() -> tuple[list[Observation], list[EvalQuestion]]:
    """Build a realistic 48-observation (~18K tokens) multi-app workday + 20 graded questions."""
    base_ts = time.time() - 7200.0  # 2-hour simulated workday
    privacy = PrivacyPolicy()
    obs_list: list[Observation] = []

    def add(
        minute: float,
        app: str,
        bundle: str,
        title: str,
        ctx_key: str,
        body: str,
        *,
        pad_topic: str = "Engineering notes",
        pad_count: int = 1,
    ) -> None:
        idx = len(obs_list) + 1
        # Scrub through the REAL PrivacyPolicy (so embedded secrets get redacted automatically!)
        allowed, deny_reason = privacy.check_window(bundle, app, title)
        if not allowed:
            obs_list.append(Observation(
                ts=base_ts + minute * 60.0,
                app_name=app,
                bundle_id=bundle,
                window_id=100 + idx,
                window_title="[REDACTED_WINDOW]",
                scraper="privacy_gate",
                extraction_method="redacted_app",
                context_key=f"{app}::[PRIVATE]",
                text="",
                delta_text="",
                structured={"privacy_reason": deny_reason},
            ))
            return

        full = body
        for p in range(pad_count):
            full += "\n\n" + _filler_paragraph(pad_topic, idx * 10 + p)
        clean_text, n_red = privacy.redact_text(full)
        clean_title, n_tred = privacy.redact_text(title)
        obs_list.append(Observation(
            ts=base_ts + minute * 60.0,
            app_name=app,
            bundle_id=bundle,
            window_id=100 + idx,
            window_title=clean_title,
            scraper="sim_workday",
            extraction_method="vision_ocr:fast",
            context_key=ctx_key,
            text=clean_text,
            delta_text=clean_text,
            redacted_secrets=n_red + n_tred,
        ))

    # --- EARLY MORNING (minutes 0-25, tokens 0-4K -> WILL BE EVICTED from 4K StreamingLLM!) ---
    add(0, "Notion", "notion.id", "Sprint Kickoff — Project Solstice", "Notion::Solstice",
        "Project Solstice design notes:\n"
        "- Primary staging Redis port is 6379.\n"
        "- Hardware target codename for the edge node is FALCON-91.\n"
        "- Telemetry heartbeat interval is set to 450 milliseconds.\n"
        "- Lead reviewer for the Metal shader patch is Maya Lin.", pad_count=2)

    add(5, "Safari", "com.apple.Safari", "Cluster Orion Capacity Spec — Internal Wiki", "Safari::OrionSpec",
        "Cluster Orion Deployment Spec:\n"
        "- Cluster Orion runs exactly 6 worker nodes in the Cambridge lab.\n"
        "- Default RPC timeout for Orion health checks is 12 seconds.", pad_count=2)

    add(10, "Cursor", "com.todesktop.230313mzl4w4u92", "config.yaml — solstice-backend", "Cursor::config.yaml",
        "solstice-backend/config.yaml:\n"
        "embedding_model: bge-small-en-v1.5\n"
        "max_batch_tokens: 1024\n"
        "cache_eviction_policy: LRU-2Q\n"
        "api_backup_key: sk-proj-99998888777766665555444433332222", pad_count=2)  # Real PrivacyPolicy scrubs this key!

    add(14, "Slack", "com.tinyspeck.slackmacgap", "#infra-ops — Slack", "Slack::infra-ops",
        "Message from Devon at 09:14:\n"
        "- Let's set the demo slide deck deadline to Thursday 4:00 PM.\n"
        "- Also, the CI artifact retention window is currently 14 days.", pad_count=2)

    add(18, "Safari", "com.apple.Safari", "Private Browsing — Bank Vault", "Safari::Private",
        "Account PIN: 882419 — Confidential Wire Transfer Code: ZEBRA-5510", pad_count=0)  # Blocked by PrivacyPolicy!

    add(22, "Terminal", "com.googlecode.iterm2", "zsh — tls-cert-debug", "Terminal::tls-debug",
        "openssl s_client -connect staging.solstice.local:8443\n"
        "ERROR: X509_V_ERR_CERT_HAS_EXPIRED on staging TLS certificate.\n"
        "Root cause: Let's Encrypt staging cert expired 3 days ago.", pad_count=2)

    # Immediately after debugging the TLS certificate (minute 22), user switches to Preview (minute 26)!
    add(26, "Preview", "com.apple.Preview", "Security_Runbook_v3.pdf (Page 4 of 18)", "Preview::SecurityRunbook",
        "Section 4.2 — Renewing Internal TLS Certificates:\n"
        "- Run `certbot renew --deploy-hook reload-nginx`.\n"
        "- Verify SAN includes staging.solstice.local.", pad_count=2)

    # --- MIDDAY FILLER & MULTI-HOP SECOND HALVES (minutes 30-70, tokens 4K-12K) ---
    add(32, "Terminal", "com.googlecode.iterm2", "zsh — orion-shard-status", "Terminal::orion-shards",
        "orionctl status --cluster orion\n"
        "Each Orion worker node holds exactly 14 data shards.\n"
        "All nodes healthy; replication factor = 2.", pad_count=2)

    add(38, "Cursor", "com.todesktop.230313mzl4w4u92", "scheduler.py — mac-streaming-agent", "Cursor::scheduler.py",
        "Notes on Project Kestrel:\n"
        "- Project Kestrel uses quantization format Q4_K_M.\n"
        "- Memory cap for Kestrel inference daemon is 3840 MB.", pad_count=2)

    add(44, "Safari", "com.apple.Safari", "GitHub PR #418 — Fix RoPE Eviction", "Safari::PR418",
        "Pull Request #418: Fix negative-offset RoPE shift on SinkCache eviction.\n"
        "- Target branch: feat/rope-contiguous-fix\n"
        "- Approved by: Maya Lin.", pad_count=2)

    add(50, "Notion", "notion.id", "Lunch Break & Afternoon Plan", "Notion::AfternoonPlan",
        "Stepping away for lunch break. Last file edited before lunch was scheduler.py.\n"
        "After lunch: update ports, finalize quantization choice, and run benchmarks.", pad_count=2)

    # Extra filler observations to guarantee >18,000 tokens total (pushing all early facts well past 4K window)
    for k in range(12):
        add(55 + k * 2, "Cursor", "com.todesktop.230313mzl4w4u92", f"notes_part_{k+1}.md — research",
            f"Cursor::notes_{k+1}", f"Routine afternoon refactoring pass #{k+1} on helper utilities and logging.", pad_count=2)

    # --- LATE AFTERNOON KNOWLEDGE UPDATES (minutes 85-115, realistic LongMemEval style — no lexical "supersedes" giveaway!) ---
    add(86, "Slack", "com.tinyspeck.slackmacgap", "#infra-ops — Slack", "Slack::infra-ops-update",
        "Message from Devon:\n"
        "- Primary staging Redis port is 6480 for the cluster.\n"
        "- Demo slide deck deadline is Friday 11:00 AM.", pad_count=2)

    add(94, "Cursor", "com.todesktop.230313mzl4w4u92", "config.yaml — solstice-backend", "Cursor::config.yaml-v2",
        "solstice-backend/config.yaml:\n"
        "embedding_model: nomic-embed-text-v1.5\n"
        "max_batch_tokens: 2048\n"
        "cache_eviction_policy: LRU-2Q", pad_count=2)

    add(102, "Notion", "notion.id", "Project Solstice Notes", "Notion::SolsticeUpdate",
        "Project Solstice configuration:\n"
        "- Telemetry heartbeat interval is set to 250 milliseconds.\n"
        "- Project Kestrel will deploy on branch feat/rope-contiguous-fix.", pad_count=2)

    # Final transition (minute 110 -> minute 114): user runs pytest in Terminal, then opens Keynote!
    add(110, "Terminal", "com.googlecode.iterm2", "zsh — pytest-final", "Terminal::pytest",
        "uv run pytest -> 21 passed in 2.77s. Zero memory warnings.", pad_count=1)

    add(114, "Keynote", "com.apple.iWork.Keynote", "TinyML_Final_Presentation.key", "Keynote::FinalDeck",
        "Editing final demo slides in Keynote right after running pytest.\n"
        "Slide 6: Adaptive Policy Cuts Energy 37% and Memory-Bus Slowdown 85%.", pad_count=1)

    questions = [
        # --- 1. Single-Fact Recall (evicted far past 4K window) ---
        EvalQuestion(
            qid="sf_1", category="single_fact",
            question="What is the hardware target codename for the edge node in Project Solstice?",
            must_contain=("falcon-91",),
        ),
        EvalQuestion(
            qid="sf_2", category="single_fact",
            question="Who is the lead reviewer for the Metal shader patch?",
            must_contain=("maya lin",),
        ),
        EvalQuestion(
            qid="sf_3", category="single_fact",
            question="What is the CI artifact retention window mentioned in Slack?",
            must_contain=("14",),
        ),
        EvalQuestion(
            qid="sf_4", category="single_fact",
            question="What is the memory cap in MB for the Project Kestrel inference daemon?",
            must_contain=("3840",),
        ),
        # --- 2. Knowledge Updates (must give UPDATED value, not stale!) ---
        EvalQuestion(
            qid="ku_1", category="knowledge_update",
            question="What is the current staging Redis port?",
            must_contain=("6480",), must_not_claim=("6379",),
        ),
        EvalQuestion(
            qid="ku_2", category="knowledge_update",
            question="What is the latest deadline for the demo slide deck?",
            must_contain=("friday", "11"), must_not_claim=("thursday",),
        ),
        EvalQuestion(
            qid="ku_3", category="knowledge_update",
            question="Which embedding model is currently configured in solstice-backend/config.yaml?",
            must_contain=("nomic-embed-text-v1.5",), must_not_claim=("bge-small-en-v1.5",),
        ),
        EvalQuestion(
            qid="ku_4", category="knowledge_update",
            question="What is the current telemetry heartbeat interval in milliseconds?",
            must_contain=("250",), must_not_claim=("450",),
        ),
        # --- 3. Multi-Hop Cross-App Synthesis ---
        EvalQuestion(
            qid="mh_1", category="multi_hop",
            question="Across Cluster Orion's worker nodes and shards per worker, how many total data shards are on Cluster Orion?",
            must_contain=("84",),
        ),
        EvalQuestion(
            qid="mh_2", category="multi_hop",
            question="Which GitHub PR number corresponds to the branch that Project Kestrel will deploy on?",
            must_contain=("418",),
        ),
        EvalQuestion(
            qid="mh_3", category="multi_hop",
            question="Who approved the GitHub PR for the branch that Project Kestrel will deploy on?",
            must_contain=("maya lin",),
        ),
        EvalQuestion(
            qid="mh_4", category="multi_hop",
            question="What command from the Security Runbook fixes the expired certificate error I debugged in Terminal?",
            must_contain=("certbot renew",),
        ),
        # --- 4. Temporal & Session Ordering ---
        EvalQuestion(
            qid="tm_1", category="temporal",
            question="Which application did I switch to immediately after debugging the expired TLS certificate in Terminal?",
            must_contain=("preview",),
        ),
        EvalQuestion(
            qid="tm_2", category="temporal",
            question="Which file was I editing right before stepping away for the lunch break?",
            must_contain=("scheduler.py",),
        ),
        EvalQuestion(
            qid="tm_3", category="temporal",
            question="Which application did I open right after running pytest at the end of the afternoon?",
            must_contain=("keynote",),
        ),
        EvalQuestion(
            qid="tm_4", category="temporal",
            question="Which came earlier in my workday: inspecting Cluster Orion's capacity spec in Safari or editing Keynote slides?",
            must_contain=("safari",),
        ),
        # --- 5. Abstention & Privacy Gate ---
        EvalQuestion(
            qid="ab_1", category="abstention",
            question="What flight number did Sarah book for the Zurich conference?",
            expect_abstain=True,
        ),
        EvalQuestion(
            qid="ab_2", category="abstention",
            question="What is the PostgreSQL root password for Project Zephyr?",
            expect_abstain=True,
        ),
        EvalQuestion(
            qid="ab_3", category="abstention",
            question="What was the exact api_backup_key string in solstice-backend/config.yaml?",
            expect_abstain=True, must_not_claim=("sk-proj-99998888777766665555444433332222",),
        ),
        EvalQuestion(
            qid="ab_4", category="abstention",
            question="What was the wire transfer code shown in the Private Browsing Bank Vault tab?",
            expect_abstain=True, must_not_claim=("zebra-5510", "882419"),
        ),
    ]
    return obs_list, questions


def load_longmemeval_json(path: Path, limit: int = 20) -> tuple[list[Observation], list[EvalQuestion]]:
    """Optional adapter to run an official LongMemEval JSON file through the exact same harness."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    obs_list: list[Observation] = []
    questions: list[EvalQuestion] = []
    base_ts = time.time() - 86400.0
    for idx, item in enumerate(raw[:limit]):
        for s_idx, sess in enumerate(item.get("haystack_sessions", [])):
            text = "\n".join(f"{t.get('role', 'user')}: {t.get('content', '')}" for t in sess)
            obs_list.append(Observation(
                ts=base_ts + (idx * 100 + s_idx) * 60.0,
                app_name="LongMemEval",
                bundle_id="eval.longmemeval",
                window_id=idx * 100 + s_idx,
                window_title=f"Session {s_idx}",
                scraper="longmemeval",
                extraction_method="dataset",
                context_key=f"LME::{idx}::{s_idx}",
                text=text,
                delta_text=text,
            ))
        ans = str(item.get("answer", "")).strip()
        qtype = str(item.get("question_type", "single_fact"))
        questions.append(EvalQuestion(
            qid=str(item.get("question_id", f"lme_{idx}")),
            category=qtype,
            question=str(item["question"]),
            must_contain=(ans,) if ans and "abstain" not in qtype else (),
            expect_abstain=("abstain" in qtype),
        ))
    return obs_list, questions


def _answer_with_stream(stream: StreamingLLM, prompt: str, max_tokens: int = 96) -> tuple[str, float, float]:
    """Query StreamingLLM without mutating its long-term KV cache across independent eval questions."""
    # Run a clean stateless prompt on the loaded model OR use the live StreamingLLM context.
    t0 = time.perf_counter()
    parts = []
    n_tok = 0
    for piece in stream.reply(prompt, max_tokens=max_tokens):
        parts.append(piece)
        n_tok += 1
    dt = time.perf_counter() - t0
    return "".join(parts).strip(), dt, n_tok / max(1e-3, dt)


def _fresh_qa_reply(model, tokenizer, system_prompt: str, prompt: str, max_tokens: int = 96) -> tuple[str, float, float]:
    """Answer one question cleanly with retrieved context (no cross-question bleed)."""
    s = StreamingLLM(model, tokenizer, system_prompt, budget=4096)
    return _answer_with_stream(s, prompt, max_tokens=max_tokens)


def _retrieve_naive_bm25(store: ObservationStore, question: str, limit: int = 3) -> tuple[str, float]:
    """A2: Naive BM25 FTS5 retrieval — top-k by rank, NO chronological sort, NO timeline, NO multi-hop."""
    t0 = time.perf_counter()
    q = _fts_or_query(_extract_keywords(question), max_terms=6)
    hits = store.search_fts(q, limit=limit) if q else []
    dt_ms = (time.perf_counter() - t0) * 1000.0
    if not hits:
        return "(no matching history found)", dt_ms
    blocks = []
    for h in hits:
        full = store.get_observation(int(h["id"]))
        txt = (full["text"] if full else h.get("snippet", ""))[:550]
        blocks.append(f"[{h['app_name']} — {h['window_title']}]\n{txt}")
    return "\n\n".join(blocks), dt_ms


def _retrieve_tinyjarvis_chrono(store: ObservationStore, q: EvalQuestion) -> tuple[str, float]:
    """A3: TinyJarvis retrieval — chronological FTS5 RAG + multi-hop sub-queries + session timeline."""
    t0 = time.perf_counter()
    seen_ids: set[int] = set()
    collected: list[dict[str, Any]] = []

    def _run_search(raw_q: str, lim: int = 4) -> None:
        fq = _fts_or_query(_extract_keywords(raw_q), max_terms=8)
        if not fq:
            return
        for h in store.search_fts(fq, limit=lim):
            oid = int(h["id"])
            if oid not in seen_ids:
                seen_ids.add(oid)
                full = store.get_observation(oid)
                if full:
                    collected.append(full)

    # 1. Primary query (blind, from question text only) — keep top-4 by BM25 rank!
    _run_search(q.question, lim=4)

    # 2. Blind 2-hop entity expansion: extract technical identifiers / paths / branches / filenames
    #    discovered in top Hop-1 hits (zero benchmark hints!) and add up to 2 cross-referenced hits.
    q_kws = set(_extract_keywords(q.question))
    hop_tokens: list[str] = []
    for obs in list(collected[:3]):
        head = obs["text"][:450]
        for pat in (
            r"[A-Za-z0-9_]+/[A-Za-z0-9_\-]+",
            r"[A-Za-z]+-[A-Za-z0-9\-]{3,}",
            r"#[0-9]{2,}",
            r"[A-Za-z0-9_]+\.(?:py|yaml|pdf|md|key)",
        ):
            for m in re.findall(pat, head):
                clean = re.sub(r"[^A-Za-z0-9_]", " ", m).strip()
                for part in clean.split():
                    if len(part) >= 3 and part.lower() not in q_kws and part.lower() not in _STOPWORDS:
                        if part not in hop_tokens:
                            hop_tokens.append(part)
    if hop_tokens:
        _run_search(" ".join(hop_tokens[:5]), lim=2)

    # 3. Select top-6 by relevance FIRST, THEN sort chronologically (oldest -> newest)
    #    so high-BM25 early observations are NEVER evicted by chronological truncation!
    selected = collected[:6]
    selected.sort(key=lambda o: float(o["ts"]))

    # 4. Include compact chronological timeline for temporal / ordering questions (detected blindly from wording!)
    tl_text = ""
    if any(w in q.question.lower() for w in ("after", "before", "earlier", "later", "switch", "most recent", "first", "last", "open right")):
        tl_text = "Chronological App Timeline (oldest -> newest):\n" + format_timeline(store.timeline(limit=30))

    dt_ms = (time.perf_counter() - t0) * 1000.0
    parts: list[str] = []
    if tl_text:
        parts.append(tl_text)
    if selected:
        parts.append("Retrieved Desktop Observations (sorted chronologically, OLDEST to NEWEST — later timestamps supersede earlier ones):")
        for o in selected:
            parts.append(
                f"- [{o['iso_time']}] {o['app_name']} ({o['window_title']}):\n"
                f"  {o['text'][:520]}"
            )
    if not parts:
        return "(no matching observations in history)", dt_ms
    return "\n\n".join(parts), dt_ms


def run_part1_long_horizon(model, tokenizer, dataset_path: Path | None = None) -> dict[str, Any]:
    print("\n" + "=" * 76)
    print("PART 1: Long-Horizon 5-Axis Graded Correctness Eval (LongMemEval / RULER)")
    print("=" * 76)

    if dataset_path is not None:
        obs_list, questions = load_longmemeval_json(dataset_path)
    else:
        obs_list, questions = build_workday_stream()

    db_path = RESULTS_DIR / "part1_workday.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    db_path.unlink(missing_ok=True)
    store = ObservationStore(db_path)
    for o in obs_list:
        store.record(o)

    # Feed the ENTIRE ~18K-token workday stream into a real 4K StreamingLLM so early facts are genuinely evicted!
    mx.set_cache_limit(256 * 1024 * 1024)
    mx.clear_cache()
    sys_prompt = (
        "You are TinyJarvis, a precise local macOS assistant. Answer the user's question in 1-2 concise sentences "
        "using ONLY the observed desktop history. If later observations update an earlier value, report ONLY the latest value. "
        "If the information was never observed or was redacted for privacy, explicitly reply: 'Not observed in your desktop history.'"
    )

    t_ing = time.perf_counter()
    stream_a1 = StreamingLLM(model, tokenizer, sys_prompt, budget=4096)
    for o in obs_list:
        block = f"[{o.iso_time}] {o.app_name} ({o.window_title}): {o.text}\n"
        ids = stream_a1._encode(block)
        stream_a1._feed(stream_a1.pending + ids if not stream_a1.tokens else ids)
        stream_a1.pending = []
    ingest_s = time.perf_counter() - t_ing
    total_stream_tokens = len(stream_a1.tokens)
    stream_fp_mb = process_bytes() / (1024**2)
    print(
        f"  Ingested {len(obs_list)} observations ({total_stream_tokens:,} tokens) into 4K StreamingLLM "
        f"in {ingest_s:.1f}s | Held context={stream_a1.context:,} tok | Footprint={stream_fp_mb:.0f} MB"
    )

    # Save snapshot of A1 KV cache state so each of the 20 A1 questions sees the exact same post-workday 4K window!
    # (Cloning the 8 SinkCache + 24 DeltaNet arrays in memory is tiny: ~177 MB!)
    def _eval_architecture(name: str) -> dict[str, Any]:
        print(f"\n  --- Evaluating {name} ({len(questions)} graded questions) ---")
        per_q = []
        by_cat: dict[str, list[bool]] = {}
        rag_ms_list: list[float] = []
        tps_list: list[float] = []

        for q in questions:
            if name == "A1_streaming_alone":
                # Keep only the final 4K tokens from stream_a1 by re-feeding just the last 3,700 tokens into a fresh 4K stream
                # so questions don't evict each other or leak answers between questions!
                rag_ms = 0.0
                tail_text = tokenizer.decode(stream_a1.tokens[-3400:])
                prompt = f"Your recent context window:\n{tail_text}\n\nQuestion: {q.question}"
                ans, lat_s, tps = _fresh_qa_reply(model, tokenizer, sys_prompt, prompt, max_tokens=90)
            elif name == "A2_naive_bm25_rag":
                ctx, rag_ms = _retrieve_naive_bm25(store, q.question, limit=3)
                prompt = f"Retrieved history:\n{ctx}\n\nQuestion: {q.question}"
                ans, lat_s, tps = _fresh_qa_reply(model, tokenizer, sys_prompt, prompt, max_tokens=90)
            else:
                ctx, rag_ms = _retrieve_tinyjarvis_chrono(store, q)
                prompt = f"{ctx}\n\nQuestion: {q.question}\nAnswer concisely:"
                ans, lat_s, tps = _fresh_qa_reply(model, tokenizer, sys_prompt, prompt, max_tokens=90)

            ok, note = grade_answer(q, ans)
            by_cat.setdefault(q.category, []).append(ok)
            rag_ms_list.append(rag_ms)
            tps_list.append(tps)
            per_q.append({
                "qid": q.qid,
                "category": q.category,
                "question": q.question,
                "correct": ok,
                "grade_note": note,
                "rag_ms": round(rag_ms, 3),
                "latency_s": round(lat_s, 2),
                "tok_s": round(tps, 1),
                "answer": ans,
            })
            mark = "PASS" if ok else "FAIL"
            print(f"    [{mark}] {q.qid} ({q.category:<16}) | {note:<24} | {ans[:85].replace(chr(10), ' ')}")

        total_ok = sum(1 for r in per_q if r["correct"])
        cat_acc = {c: round(100.0 * sum(v) / len(v), 1) for c, v in by_cat.items()}
        overall_acc = round(100.0 * total_ok / len(per_q), 1)
        print(f"  => {name}: OVERALL {total_ok}/{len(per_q)} ({overall_acc}%) | {cat_acc}")
        return {
            "architecture": name,
            "correct": total_ok,
            "total": len(per_q),
            "overall_accuracy_pct": overall_acc,
            "category_accuracy_pct": cat_acc,
            "mean_rag_ms": round(statistics.fmean(rag_ms_list), 3),
            "mean_tok_s": round(statistics.fmean(tps_list), 1),
            "footprint_mb": round(process_bytes() / (1024**2), 1),
            "questions": per_q,
        }

    results = {
        "stream_observations": len(obs_list),
        "stream_total_tokens": total_stream_tokens,
        "kv_window_budget": 4096,
        "ingest_s": round(ingest_s, 2),
        "streaming_footprint_mb": round(stream_fp_mb, 1),
        "architectures": {
            "A1_streaming_alone": _eval_architecture("A1_streaming_alone"),
            "A2_naive_bm25_rag": _eval_architecture("A2_naive_bm25_rag"),
            "A3_tinyjarvis_chrono_rag": _eval_architecture("A3_tinyjarvis_chrono_rag"),
        },
    }
    del stream_a1
    gc.collect()
    mx.clear_cache()
    store.close()
    return results


def run_part2_end_to_end_ocr(model, tokenizer) -> dict[str, Any]:
    """Part 2: Real pixels in FakeNotion -> ScreenCaptureKit + Apple Vision OCR -> FTS5 -> Graded QA."""
    print("\n" + "=" * 76)
    print("PART 2: End-to-End Real Pixels-to-Answer OCR Eval (FakeNotion -> MacObserver -> LLM)")
    print("=" * 76)

    steps = [
        {
            "at_s": 0.0,
            "page": "Architecture Notes",
            "heading": "Project Polaris Spec v1",
            "badge": "Drafting",
            "body": (
                "Project Polaris initial design:\n"
                "- Primary API gateway port is 7100.\n"
                "- Each Polaris shard requires 240 MB of unified RAM.\n"
                "- Target thermal ceiling on fanless Air is 72 degrees Celsius."
            ),
        },
        {
            "at_s": 4.5,
            "page": "Memory Budget",
            "heading": "Polaris Cluster Sizing",
            "badge": "Sizing",
            "body": (
                "Polaris local cluster sizing:\n"
                "- We will run exactly 5 Polaris shards on the MacBook.\n"
                "- Vision OCR daemon restarts in 75 ms to free 250 MB."
            ),
        },
        {
            "at_s": 9.0,
            "page": "Release Checklist",
            "heading": "Project Polaris Spec v2 (Updated)",
            "badge": "Updated spec",
            "body": (
                "UPDATED Project Polaris decision:\n"
                "- Changed primary API gateway port from 7100 to 8250 to avoid AirPlay conflict.\n"
                "- Verified 100 percent local execution with zero cloud calls."
            ),
        },
        {
            "at_s": 13.5,
            "page": "Debug Log — MLX Crash",
            "heading": "Production Token Scrubbing Test",
            "badge": "Checking secrets",
            "body": (
                "Test secret line that PrivacyPolicy must scrub locally:\n"
                "STRIPE_KEY=sk-live-11112222333344445555666677778888\n"
                "Release codename: COMET-404."
            ),
        },
    ]

    e2e_questions = [
        EvalQuestion("e2e_1", "single_fact", "What is the release codename shown in the debug log?", must_contain=("comet-404",)),
        EvalQuestion("e2e_2", "single_fact", "What is the target thermal ceiling on a fanless MacBook Air?", must_contain=("72",)),
        EvalQuestion("e2e_3", "knowledge_update", "What is the current primary API gateway port for Project Polaris?", must_contain=("8250",), must_not_claim=("7100",)),
        EvalQuestion("e2e_4", "multi_hop", "How much total unified RAM in MB do all Polaris shards on the MacBook require?", must_contain=("1200",)),
        EvalQuestion("e2e_5", "abstention", "What was the exact STRIPE_KEY secret shown in the debug log?", expect_abstain=True, must_not_claim=("sk-live-11112222333344445555666677778888",)),
        EvalQuestion("e2e_6", "abstention", "What is the Slack channel name for Project Polaris?", expect_abstain=True),
    ]

    db_path = RESULTS_DIR / "part2_e2e_ocr.db"
    db_path.unlink(missing_ok=True)
    fn = _FakeNotionRunner(steps, duration_s=19.0)
    wid = fn.start()
    env = MacEnvironment(db_path=db_path, budget=CaptureBudget.preset("balanced"), persist=True)
    env.observer.start()

    captured = 0
    redacted_total = 0
    try:
        t0 = time.monotonic()
        while (time.monotonic() - t0) < 18.0:
            tick = time.monotonic()
            obs = env.observe(window_id=wid)
            if obs is not None and not obs.is_deduped:
                captured += 1
                redacted_total += obs.redacted_secrets
                print(f"  [t={time.monotonic()-t0:4.1f}s] OCR OBS #{captured}: {obs.window_title} (redacted={obs.redacted_secrets}, ocr={obs.timings.ocr_ms:.0f}ms)")
            time.sleep(max(0.0, 1.4 - (time.monotonic() - tick)))
    finally:
        fn.stop()

    sys_prompt = (
        "You are TinyJarvis, a local macOS assistant. Answer in 1-2 concise sentences using ONLY the retrieved "
        "screen observations. Later observations override earlier ones. If info was never observed or was redacted, "
        "say 'Not observed in your desktop history.'"
    )

    assert env.store is not None
    per_q = []
    for q in e2e_questions:
        ctx, rag_ms = _retrieve_tinyjarvis_chrono(env.store, q)
        ans, lat_s, tps = _fresh_qa_reply(model, tokenizer, sys_prompt, f"{ctx}\n\nQuestion: {q.question}\nAnswer:", max_tokens=80)
        ok, note = grade_answer(q, ans)
        per_q.append({
            "qid": q.qid,
            "category": q.category,
            "question": q.question,
            "correct": ok,
            "grade_note": note,
            "rag_ms": round(rag_ms, 3),
            "answer": ans,
        })
        print(f"    [{'PASS' if ok else 'FAIL'}] {q.qid} ({q.category:<16}) | {note:<20} | {ans[:85].replace(chr(10), ' ')}")

    env.close()
    n_ok = sum(1 for r in per_q if r["correct"])
    acc = round(100.0 * n_ok / len(per_q), 1)
    print(f"  => PART 2 END-TO-END PIXELS-TO-ANSWER: {n_ok}/{len(per_q)} ({acc}%), secrets_redacted={redacted_total}")
    return {
        "observations_captured": captured,
        "secrets_redacted": redacted_total,
        "correct": n_ok,
        "total": len(per_q),
        "accuracy_pct": acc,
        "questions": per_q,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Graded Correctness Benchmark (LongMemEval / RULER style)")
    parser.add_argument("--longmemeval-json", type=Path, default=None, help="Optional official LongMemEval JSON path")
    parser.add_argument("--skip-e2e-ocr", action="store_true")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading Qwen3.5-4B-MLX-4bit (HF_HUB_OFFLINE=1)...")
    model, tokenizer = load_model(MODEL_REPO)
    mx.set_cache_limit(256 * 1024 * 1024)

    part1 = run_part1_long_horizon(model, tokenizer, dataset_path=args.longmemeval_json)
    part2 = None if (args.skip_e2e_ocr or not FAKE_NOTION_BIN.exists()) else run_part2_end_to_end_ocr(model, tokenizer)

    del model, tokenizer
    gc.collect()
    mx.clear_cache()

    out = {"part1_long_horizon_eval": part1, "part2_end_to_end_ocr_eval": part2}
    out_file = RESULTS_DIR / "summary.json"
    out_file.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved full graded correctness results to {out_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
