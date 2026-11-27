This is an agent-generated wiki organized and containing relevant information that we are studying for this overall project design.

## Structure

```
wiki/
  ENTRY.md      this page: index and conventions
  LOG.md        append-only record of wiki changes
  project/      what we are building, in what order, and what is undecided
  design/       one page per design area of the system
  concepts/     background on techniques and tools we depend on
  sources/      one page per external source we have ingested
  experiments/  one page per benchmark or profiling run (created with the first run)
```

The wiki is organized around the design areas of the system, because that is how the exploration proceeds. Each design page collects what we know, the candidate approaches, and the open questions for one area.

## Index

### Project

- [Vision](project/vision.md): what the agent does, the hard constraints, and what is out of scope.
- [Roadmap](project/roadmap.md): the exploration steps and their status, plus the proposal's three-week plan.
- [Decisions](project/decisions.md): choices that are settled, with the reason for each.
- [Open questions](project/open-questions.md): cross-cutting unknowns and places where the proposal and the current vision differ.

### Design

- [Architecture](design/architecture.md): how the design areas fit together.
- [Adaptive compute](design/adaptive-compute.md): the controller that decides how much compute and memory the agent may use.
- [Resource monitoring](design/resource-monitoring.md): reading the Mac's processes and load to find spare compute.
- [Inference runtime](design/inference-runtime.md): running quantized local models, and which models.
- [Agent harness](design/agent-harness.md): the always-on loop around the model, and its tools.
- [Memory and retrieval](design/memory-and-retrieval.md): durable notes and retrieval outside the context window.
- [Activity sensing](design/activity-sensing.md): how the agent learns what the user is doing.
- [User interaction](design/user-interaction.md): notifications, questions, and the user's controls.
- [Evaluation](design/evaluation.md): benchmarks, baselines, and how we measure interference.
- [Distributed inference](design/distributed-inference.md): the stretch goal of using several personal devices.

### Concepts

- [StreamingLLM](concepts/streaming-llm.md): attention sinks and the fixed-size KV cache that lets a model run indefinitely.

### Sources

- [TinyML project proposal](sources/tinyml-project-proposal.md): the course proposal this project started from.
- [StreamingLLM reference implementation](sources/streaming-llm-repo.md): what the authors' code does for eviction and positions.
- [Reading list](sources/reading-list.md): works the proposal cites that we have not read yet.

### Experiments

- [Mac profiler sample](experiments/mac-profiler-sample.md): one quiet reading of the signals in `profiling/`, on this M4 Pro.

## How to use this wiki

- **To answer a question**, find the page in the index, read it, and follow its "Related" links. Search `wiki/` for a term if the index does not point to it.
- **To ingest a source**, add a page under `sources/` that summarizes it, then update every design and concept page it bears on. Move its entry out of the reading list.
- **To record an exploration step**, update the design page for that area, add an `experiments/` page if something was measured, and update the step's status in the roadmap.
- **To record a decision**, add it to `project/decisions.md` and remove the matching open question.

## Conventions

**Front matter.** Every page except this one and the log starts with:

```yaml
---
title: Page title
type: project | design | concept | source | experiment
status: stub | draft | settled
updated: YYYY-MM-DD
---
```

`stub` means the page only frames the area. `draft` means it holds real findings that may still change. `settled` means the user has confirmed it.

**Provenance.** Each claim says where it comes from:

- A statement from the user is marked "(user, date)".
- A statement from a source links to its page under `sources/`.
- A measurement links to its page under `experiments/`.
- Anything from an agent's background knowledge that was not checked goes under a heading named "Unverified". Move an item out of that section once it has been checked, and say how.

**Design page layout.** Design pages use these sections, in order: a one-paragraph statement of what the area is responsible for, "What we know", "Unverified" (candidate approaches and background), "Open questions", and "Related". Leave out a section that would be empty.

**Links.** Use relative markdown links between pages. Every page is reachable from the index.

**Log.** Every wiki change gets an entry in [LOG.md](LOG.md), newest at the bottom, in the form `## [YYYY-MM-DD] kind | summary` where kind is `ingest`, `explore`, `decide`, or `restructure`.

**Experiments.** An experiment page records the machine, macOS version, model, quantization, exact command, and what else was running, alongside the results.
