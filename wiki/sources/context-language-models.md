---
title: Context Language Models
type: source
status: draft
updated: 2026-12-02
---

# Context Language Models

Source: Shao et al., [Context Language Models](https://arxiv.org/pdf/2609.37725), arXiv:2609.37725v1, September 2026. Read sections 1, 4.1 and 4.3 on 2026-12-02 in response to the user's suggestion.

The paper makes live context an editable file: model edits determine the next turn's input. This includes deletion, replacement and selective retention, beyond append-only retrieval or harness-chosen compaction. Its examples remove irrelevant retrieved passages and maintain compact working state.

Section 4.3 distinguishes ordinary prefix-cache reuse, requiring computation after the first changed position, from its suffix-reuse optimization. The latter deliberately retains surviving tokens' cached states from before the edit; it does not promise removal of every influence of deleted text.

## Relevance to TinyJarvis

User preference (2026-12-02): old notes should not be repeatedly injected; be willing to evict, inspired by CLM.

Applied to TinyJarvis on 2026-12-02: unconditional note reinjection was removed, prompts prioritize current observations, and durable files remain retrievable when relevant. Model-controlled context edits are a separate runtime extension. Existing ring eviction and file read/write tools do not implement CLM. Our hybrid recurrent state needs explicit consideration before claiming semantic forgetting after eviction. No model run or performance measurement was performed.
