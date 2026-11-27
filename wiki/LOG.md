# Log

Append-only record of wiki changes, newest at the bottom. Format: `## [YYYY-MM-DD] kind | summary`, where kind is `ingest`, `explore`, `decide`, or `restructure`.

## [2026-11-26] restructure | Defined the wiki structure

Set up `project/`, `design/`, `concepts/`, and `sources/`, with the index and conventions in `ENTRY.md`. Added `AGENTS.md` at the repo root.

## [2026-11-26] ingest | TinyML project proposal

Ingested `TinyML_Project.pdf` as `sources/tinyml-project-proposal.md`. Its citations went to `sources/reading-list.md`; none has been read.

Seeded from the proposal and the user's project description:

- `project/vision.md`, `project/roadmap.md`, `project/decisions.md`, `project/open-questions.md`
- All ten pages under `design/`, as stubs
- `concepts/streaming-llm.md`, as a stub

Things to know about this seed:

- The exploration steps in the roadmap are an agent draft. The user has not listed their steps yet.
- The architecture sketch is an agent draft.
- Everything under an "Unverified" heading is agent background knowledge that was not checked against a source or the machine.
- The proposal and the user's description differ in a few places, recorded in `project/open-questions.md`.

## [2026-11-26] explore | Resource signals on this Mac

Added `profiling/`, a SwiftUI window that reads the signal list and can add CPU, memory, and GPU load. Checked the reads with `MacProfiler --once` and recorded them in `experiments/mac-profiler-sample.md`.

Updated `design/resource-monitoring.md` with what those calls returned, including two corrections: the swap file comes from `vm.swapusage`, and this GPU's public Metal counters do not include bandwidth. Roadmap step 3 is in progress. The development machine is noted in `project/open-questions.md`.

The rank in the window is a hypothesis. The sample does not say which signals predict interference.

## [2026-11-26] decide | Large allocations need an explicit yes

The user flagged the 30–60 GB Cursor memory use as extremely dangerous. Recorded it as D8 in `project/decisions.md` and in the hard constraints in `AGENTS.md`, so later agent sessions see it before loading a model.

## [2026-11-26] ingest | StreamingLLM reference implementation

Read the authors' code at `mit-han-lab/streaming-llm` and added `sources/streaming-llm-repo.md`. The paper is still unread.

Updated `concepts/streaming-llm.md`: the method, the four-token default, and cache-relative positions moved out of "Unverified" because the code confirms them. Added a comparison with `core/harness/streaming.py`. The cache policy matches. Positions do not: ours follow the stream, the reference's follow the cache. Qwen3.5-4B's Gated DeltaNet layers have no counterpart in the reference.

The harness itself, its measurements, and the loaders are not written up in the wiki yet.
