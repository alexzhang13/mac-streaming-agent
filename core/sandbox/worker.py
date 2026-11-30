"""The Python the agent's code runs in. Started inside the sandbox by `core.sandbox.repl`.

Standard library only: the interpreter is started with -I -S and cannot read the project.
It reads one JSON message per line on stdin and answers on stdout. Variables persist between
messages. `search` and `subagent` are answered by the parent process.
"""

import ast
import contextlib
import io
import json
import resource
import signal
import sys
import traceback

MAX_FILE_BYTES = 16 << 20
MAX_OUTPUT_CHARS = 20_000

_stdin, _stdout = sys.stdin, sys.stdout
sys.stdin = io.StringIO()  # the agent's code gets its own, empty, so it cannot read the protocol
signal.signal(signal.SIGXFSZ, signal.SIG_IGN)  # an oversized write fails with an error and does not kill us
resource.setrlimit(resource.RLIMIT_FSIZE, (MAX_FILE_BYTES, MAX_FILE_BYTES))


def _send(message):
    _stdout.write(json.dumps(message) + "\n")
    _stdout.flush()


def _ask_parent(name, **args):
    _send({"call": name, "args": args})
    reply = json.loads(_stdin.readline())
    if "error" in reply:
        raise RuntimeError(reply["error"])
    return reply["result"]


def search(query, k=5, mode="hybrid"):
    """The k best passages in the memory folder, as dicts with path, line, text and score."""
    return _ask_parent("search", query=str(query), k=int(k), mode=str(mode))


def timeline(limit=30):
    """Chronological list of recent log/journal entries (oldest -> newest)."""
    return _ask_parent("timeline", limit=int(limit))


def subagent(prompt, context=""):
    """Ask a fresh depth-1 copy of the model one question about `context`. Returns its answer as text."""
    return _ask_parent("subagent", prompt=str(prompt), context=str(context))


def subagents(tasks, max_tokens=300):
    """Run depth-1 sub-agent calls in a bounded MLX batch.

    `tasks` is a sequence of `(prompt, context)` tuples or `{"prompt": ..., "context": ...}` dicts.
    Returns a list of answer strings in the same order.
    """
    norm = []
    for item in tasks:
        if isinstance(item, dict):
            norm.append({"prompt": str(item.get("prompt", "")), "context": str(item.get("context", ""))})
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            norm.append({"prompt": str(item[0]), "context": str(item[1])})
        else:
            norm.append({"prompt": str(item), "context": ""})
    return _ask_parent("subagents", tasks=norm, max_tokens=int(max_tokens))


names = {
    "__name__": "__main__",
    "search": search,
    "timeline": timeline,
    "subagent": subagent,
    "subagents": subagents,
}
exec("import collections, datetime, json, math, os, re\nfrom pathlib import Path", names)
names["CONTEXT_DIR"] = names["Path"](sys.argv[1]) if len(sys.argv) > 1 else names["Path"](".")

for line in _stdin:
    out = io.StringIO()
    try:
        tree = ast.parse(json.loads(line)["code"], "<agent>")
        last = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            exec(compile(tree, "<agent>", "exec"), names)
            if last is not None:  # like a REPL, show the value of a final expression
                value = eval(compile(ast.Expression(last.value), "<agent>", "eval"), names)
                if value is not None:
                    print(repr(value))
    except BaseException:
        out.write(traceback.format_exc(limit=4))
    _send({"out": out.getvalue()[-MAX_OUTPUT_CHARS:]})
