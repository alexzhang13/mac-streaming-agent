"""A ChatGPT-style terminal chat over StreamingLLM. Temporary: nothing is saved."""

import argparse
import queue
import threading
from contextlib import closing

from mlx.utils import tree_flatten
from rich.text import Text
from textual import on
from textual.app import App
from textual.containers import Container, Vertical, VerticalScroll
from textual.widget import Widget
from textual.widgets import Button, Input, Markdown, Static

from core.harness import StreamingLLM
from core.monitor import process_bytes
from core.prompts import load_prompt
from core.runtime import DEFAULT_MODEL, LOADERS, load_model

GREEN, GREY = "#19c37d", "#3a3a3a"
GREETING = "What can I help with?"


def history_bar(total: int, window, width: int) -> Text:
    """The whole token history as `width` cells, green where a cell holds tokens still in context."""
    bar = Text()
    for cell in range(width):
        start = cell * total // width
        end = max((cell + 1) * total // width, start + 1)
        live = any(start < hi and lo < end for lo, hi in window)
        bar.append("█", GREEN if live else GREY)
    return bar


def gb(n: int) -> str:
    return f"{n / 2**30:.2f} GB"


class HistoryBar(Widget):
    total, window = 0, ()

    def show(self, total, window):
        self.total, self.window = total, window
        self.refresh()

    def render(self):
        return history_bar(self.total, self.window, self.size.width)


class ChatApp(App):
    CSS_PATH = "chat.tcss"
    BINDINGS = [("ctrl+n", "new_chat", "New chat"), ("escape", "stop", "Stop")]

    def __init__(self, repo: str, loader: str, budget: int):
        super().__init__()
        self.repo, self.loader, self.budget = repo, loader, budget
        self.llm = None
        self.weights_bytes = 0
        self.progress = None  # (bytes loaded, bytes total) while the model loads
        self.stopping = False
        # All MLX work happens on this one thread, so the UI never blocks on the model.
        self.jobs = queue.Queue()
        threading.Thread(target=lambda: [job() for job in iter(self.jobs.get, None)], daemon=True).start()

    def compose(self):
        with Vertical(id="sidebar"):
            yield Static("StreamingLLM", id="brand")
            yield Button("New chat", id="new-chat")
            yield Static(id="stats")
        with Vertical(id="main"):
            yield Static(self.repo.split("/")[-1], id="model")
            with VerticalScroll(id="messages"):
                yield Static(GREETING, id="greeting")
            yield HistoryBar(id="bar")
            yield Static(f"full history   [{GREEN}]█[/] in context   [{GREY}]█[/] evicted", id="legend")
            yield Input(placeholder="Loading model…", id="composer", disabled=True)

    def on_mount(self):
        self.query_one("#messages").anchor()
        self.set_interval(0.25, self.show_stats)
        self.show_stats()
        self.on_model_thread(self.load)

    def on_model_thread(self, work, *args):
        def job():
            try:
                work(*args)
            except Exception as error:
                self.call_from_thread(self.notify, f"{type(error).__name__}: {error}", severity="error", timeout=60)

        self.jobs.put(job)

    def load(self):
        def progress(done, total):
            self.progress = (done, total)

        model, tokenizer = load_model(self.repo, self.loader, progress)
        self.weights_bytes = sum(p.nbytes for _, p in tree_flatten(model.parameters()))
        self.llm = StreamingLLM(model, tokenizer, load_prompt("chatbot"), self.budget)
        self.progress = None
        self.call_from_thread(self.set_ready, True)

    def set_ready(self, ready: bool):
        composer = self.query_one("#composer", Input)
        composer.placeholder = "Ask anything" if ready else "Esc to stop"
        composer.disabled = not ready
        if ready:
            composer.focus()

    @on(Input.Submitted)
    async def send(self, event: Input.Submitted):
        if not (text := event.value.strip()):
            return
        event.input.clear()
        self.set_ready(False)
        messages = self.query_one("#messages")
        await messages.remove_children("#greeting")
        reply = Markdown()
        await messages.mount(Container(Static(text, markup=False), classes="user"), reply)
        self.on_model_thread(self.generate, text, Markdown.get_stream(reply))

    def generate(self, text, stream):
        self.stopping = False
        try:
            with closing(self.llm.reply(text)) as reply:
                for chunk in reply:
                    if self.stopping:
                        break
                    self.call_from_thread(stream.write, chunk)
        finally:
            self.call_from_thread(stream.stop)
            self.call_from_thread(self.set_ready, True)

    def action_stop(self):
        self.stopping = True

    @on(Button.Pressed, "#new-chat")
    async def action_new_chat(self):
        if self.query_one("#composer").disabled:  # still loading, or mid-reply
            return
        messages = self.query_one("#messages")
        await messages.remove_children()
        await messages.mount(Static(GREETING, id="greeting"))
        self.on_model_thread(self.llm.reset)
        self.query_one("#composer").focus()

    def show_stats(self):
        llm = self.llm
        total, context = (len(llm.tokens), llm.context) if llm else (0, 0)
        self.query_one("#stats", Static).update(
            f"[b]Context[/b]\n{context:,} / {self.budget:,} tokens\n\n"
            f"[b]History[/b]\n{total:,} tokens\n{total - context:,} evicted\n\n"
            f"[b]Memory[/b]\n{gb(process_bytes())} RAM\n"
            f"{gb(self.weights_bytes)} weights\n{gb(llm.cache_bytes if llm else 0)} cache"
        )
        self.query_one(HistoryBar).show(total, llm.window if llm else ())
        if llm is None:
            done, size = self.progress or (0, 0)
            loaded = f" {gb(done)} of {gb(size)}" if size else ""
            self.query_one("#composer", Input).placeholder = f"Loading model…{loaded}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face repo of an MLX model")
    parser.add_argument("--loader", choices=LOADERS, default="download")
    parser.add_argument("--budget", type=int, default=8192, help="most tokens kept in context")
    args = parser.parse_args()
    ChatApp(args.model, args.loader, args.budget).run()
