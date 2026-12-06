"""The tools the model can call, and the parsing of its calls.

Calls use the format Qwen3.5's chat template teaches when it is given tools:

    <tool_call>
    <function=write>
    <parameter=path>
    now.md
    </parameter>
    </function>
    </tool_call>

Parameters are plain text between tags, so code and notes need no escaping.
"""

import re
from typing import Callable

from core.memory import FolderIndex, MemoryFolder
from core.memory.folder import IMAGE_SUFFIXES
from core.sandbox import SandboxedRepl

MAX_RESULT_CHARS = 2500  # a tool result is cut to this, so one call cannot fill the window


def _tool(name: str, description: str, required: list[str], **parameters: str) -> dict:
    properties = {key: {"type": "string", "description": text} for key, text in parameters.items()}
    schema = {"type": "object", "properties": properties, "required": required}
    return {"type": "function", "function": {"name": name, "description": description, "parameters": schema}}


TOOLS = [
    _tool(
        "search",
        "Hybrid BM25+embedding search over memory.",
        ["query"],
        query="Search query.",
        k="Max hits (default 5).",
    ),
    _tool(
        "read",
        "Read memory file or list dir.",
        ["path"],
        path="Relative path ('' lists root).",
        start="Start line (default 1).",
    ),
    _tool(
        "write",
        "Write memory file (log/, sent/, screenshots/ read-only).",
        ["path", "text"],
        path="Relative path.",
        text="File content.",
        mode="replace (default) or append.",
    ),
    _tool(
        "python",
        "Run stateful Python in memory dir (`CONTEXT_DIR` ro; `search`, `timeline`, `subagent`, `subagents` available).",
        ["code"],
        code="Python source.",
    ),
    _tool(
        "notify",
        "Show a useful, source-grounded HUD notification.",
        ["title", "body"],
        title="Short title.",
        body="1-2 standalone sentences.",
        search_hint="Optional user web search.",
        evidence="Exact 20+ character passage from Focus evidence supporting the consequence or decision. Required for live current-screen advice.",
        quote="Exact words copied from a `search` result under log/. Required when telling the user something found in memory.",
    ),
]

VIEW_IMAGE_TOOL = _tool(
    "view_image",
    "Inspect a screenshot in memory.",
    ["path"],
    path="Relative path under screenshots/.",
)


def tools_for(*, with_vision: bool = False, with_repl: bool = True) -> list[dict]:
    """Return the tool schema list, toggling `python` REPL and `view_image` cleanly."""
    base = [t for t in TOOLS if with_repl or t["function"]["name"] != "python"]
    return [*base, VIEW_IMAGE_TOOL] if with_vision else base

_CALL = re.compile(r"<function=([\w.-]+)>(.*?)(?:</function>|$)", re.DOTALL)
_PARAMETER = re.compile(r"<parameter=([\w.-]+)>\n?(.*?)\n?</parameter>", re.DOTALL)


def parse_calls(text: str) -> list[tuple[str, dict[str, str]]]:
    """The tool calls in a reply, in order, as (name, arguments)."""
    return [(name, dict(_PARAMETER.findall(body))) for name, body in _CALL.findall(text)]


def spoken(text: str) -> str:
    """A reply without its tool calls: what the model said in words."""
    return text.split("<tool_call>")[0].split("<function=")[0].strip()


class Toolbox:
    """Runs tool calls against the memory folder. Every result is text (plus optional queued images)."""

    def __init__(
        self,
        folder: MemoryFolder,
        index: FolderIndex,
        notify: Callable[..., str],
        subagent: Callable,
        *,
        vision_enabled: bool = False,
        repl_enabled: bool = True,
        subagents: Callable | None = None,
        context_dir: str | None = None,
    ):
        self.folder, self.index, self.notify = folder, index, notify
        self.vision_enabled = vision_enabled
        self.repl_enabled = repl_enabled
        self._pending_images: list[str] = []
        self.found: list[dict] = []  # the passages `search` has returned since the agent last cleared this
        self.repl: SandboxedRepl | None = None
        if repl_enabled:
            batched = subagents or (lambda tasks, max_tokens=300: [subagent(t["prompt"], t["context"]) for t in tasks])
            handlers = {
                "search": lambda query, k=5, mode="hybrid": self._hits(query, k, mode),
                "timeline": lambda limit=30: index.timeline(limit),
                "subagent": subagent,
                "subagents": batched,
            }
            extra_ro = (context_dir,) if context_dir is not None else ()
            self.repl = SandboxedRepl(
                folder.root,
                handlers,
                read_only=("log", "sent", "screenshots"),
                extra_read_only=extra_ro,
            )

    def take_images(self) -> list[str]:
        """Drain screenshot paths queued by `view_image` calls during the latest tool step."""
        imgs, self._pending_images = self._pending_images, []
        return imgs

    def run(self, name: str, args: dict[str, str]) -> str:
        try:
            out = getattr(self, f"_{name}", None)
            out = out(**args) if out else f"There is no tool named {name}."
        except Exception as error:  # the model reads the error and can try again
            out = f"{type(error).__name__}: {error}"
        root = str(self.folder.root)  # the model knows the folder by relative paths only
        out = out.replace(root + "/", "").replace(root, ".")
        if len(out) > MAX_RESULT_CHARS:
            out = f"{out[:MAX_RESULT_CHARS]}\n... [cut: {len(out)} characters in all]"
        return out

    def close(self):
        if self.repl is not None:
            self.repl.close()

    def _hits(self, query: str, k=5, mode: str = "hybrid") -> list[dict]:
        hits = self.index.search(query, int(k), mode, chronological=True)
        self.found += hits
        return hits

    def _search(self, query: str, k: str = "5") -> str:
        hits = self._hits(query, k)
        return "\n\n".join(f"{h['path']}:{h['line']}\n{h['text'][:600]}" for h in hits) or "Nothing found."

    def _read(self, path: str = "", start: str = "1") -> str:
        return self.folder.read(path, int(start))

    def _write(self, path: str, text: str, mode: str = "replace") -> str:
        return self.folder.write(path, text, append=mode.strip().lower() == "append")

    def _python(self, code: str) -> str:
        if not self.repl_enabled or self.repl is None:
            return "The python REPL tool is disabled on this run."
        out = self.repl.run(code)
        deleted = self.folder.trim()
        return out + (f"\n[memory folder was full; deleted {len(deleted)} old files]" if deleted else "")

    def _notify(self, title: str = "", body: str = "", search_hint: str = "", quote: str = "", evidence: str = "") -> str:
        if not body.strip():
            return 'Not sent: body is required. Retry notify(title="specific title", body="useful detail").'
        title = title.strip() or body.strip().splitlines()[0][:64]
        quoted = {"quote": quote.strip()} if quote.strip() else {}
        if evidence.strip():
            quoted["evidence"] = evidence.strip()
        return self.notify(title.strip(), body.strip(), search_hint.strip() or None, **quoted)

    def _view_image(self, path: str) -> str:
        if not self.vision_enabled:
            return "Vision is not enabled on this run (start with --with-vision to inspect screenshots)."
        resolved = self.folder.path(path)
        if not resolved.is_file():
            raise FileNotFoundError(f"there is no image at {str(path).strip()}")
        if resolved.suffix.lower() not in IMAGE_SUFFIXES:
            raise ValueError(f"{path} is not an image file (expected {', '.join(sorted(IMAGE_SUFFIXES))})")
        self._pending_images.append(str(resolved))
        rel = resolved.relative_to(self.folder.root)
        return f"Attached screenshot {rel} ({resolved.stat().st_size} bytes)."
