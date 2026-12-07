Extract a small grounding ledger from SOURCE. This is a private preparation step, not a notification.
Output JSON only, no tools:
{"constraints":["exact source sentence"],"resolved":["exact source sentence"],"calculations":["arithmetic expression"]}

constraints: exact passages imposing limits, deadlines, dependencies, tentative estimates or exceptions.
resolved: exact passages showing a change was corrected, an action already done, or nothing remains.
calculations: up to 3 short expressions with source numbers, + - * / and parentheses only.
For workload, compute remaining work / measured rate AND remaining work / allowed time.
Do not calculate hypothetical/unmeasured examples as actual results.
Do not add facts, gender, roles or explanations. Copy source sentences exactly; use empty lists when absent.
