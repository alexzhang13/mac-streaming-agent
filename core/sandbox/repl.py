"""A Python REPL for the agent, confined to its memory folder by the macOS sandbox.

The worker runs under `sandbox-exec` with a profile that denies everything by default. It can
read the Python runtime and the folder, write the folder except the parts the environment
owns, and nothing else: no network, no other files, no other programs, no new processes.
The kernel enforces this, so it holds whatever code the model writes.

What the sandbox cannot bound is enforced here, by killing the worker: wall-clock time per
call and memory. A killed worker is restarted on the next call, without its variables.
"""

import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Callable

from core.monitor.memory import process_bytes

WORKER = Path(__file__).with_name("worker.py").resolve()

PROFILE = """(version 1)
(deny default)
(allow process-exec (subpath "{runtime}"))
(allow signal (target self))
(allow sysctl-read)
(allow file-read-metadata)
(allow file-read*
  (literal "/") (literal "/dev/null") (literal "/dev/urandom") (literal "/dev/random")
  (subpath "/usr/lib") (subpath "/usr/share") (subpath "/System/Library")
  (subpath "/System/Volumes/Preboot/Cryptexes") (subpath "/private/var/db/dyld")
  (subpath "/private/var/db/timezone") (literal "/private/etc/localtime")
  (subpath "{runtime}") (subpath "{prefix}") (literal "{worker}") (subpath "{folder}"){extra_reads})
(allow file-write* (subpath "{folder}") (literal "/dev/null"))
{read_only}
"""


class SandboxedRepl:
    def __init__(
        self,
        folder: str | Path,
        handlers: dict[str, Callable] | None = None,
        *,
        read_only: tuple[str, ...] = (),
        extra_read_only: tuple[str | Path, ...] = (),
        timeout_s: float = 20.0,
        memory_limit_bytes: int = 256 << 20,
    ):
        self.folder = Path(folder).resolve()
        self.extra_read_only = tuple(Path(p).resolve() for p in extra_read_only)
        self.handlers = handlers or {}
        self.timeout_s, self.memory_limit_bytes = timeout_s, memory_limit_bytes
        extra_reads = "".join(f' (subpath "{p}")' for p in self.extra_read_only)
        self.profile = PROFILE.format(
            runtime=os.path.realpath(sys.base_prefix),
            prefix=sys.base_prefix,
            worker=WORKER,
            folder=self.folder,
            extra_reads=extra_reads,
            read_only="\n".join(f'(deny file-write* (subpath "{self.folder / name}"))' for name in read_only),
        )
        self.proc: subprocess.Popen | None = None
        self.lines: queue.Queue = queue.Queue()

    def run(self, code: str, timeout_s: float | None = None) -> str:
        """Run code in the worker and return what it printed, or what went wrong."""
        if self.proc is None or self.proc.poll() is not None:
            self._start()
        self.proc.stdin.write(json.dumps({"code": code}) + "\n")
        self.proc.stdin.flush()
        deadline = time.monotonic() + (timeout_s or self.timeout_s)
        while True:
            try:
                line = self.lines.get(timeout=0.05)
            except queue.Empty:
                if time.monotonic() > deadline:
                    return self._kill(f"stopped: ran longer than {timeout_s or self.timeout_s:.0f} s")
                if self._memory() > self.memory_limit_bytes:
                    return self._kill(f"stopped: used more than {self.memory_limit_bytes >> 20} MB of memory")
                continue
            if line is None:
                return self._kill("stopped: the sandbox process exited")
            try:
                message = json.loads(line)
            except ValueError:
                continue  # something the code wrote straight to the pipe
            if "out" in message:
                return message["out"].strip() or "(no output)"
            started = time.monotonic()
            try:
                reply = {"result": self.handlers[message["call"]](**message["args"])}
            except Exception as error:  # the code in the sandbox gets the error and can go on
                reply = {"error": f"{type(error).__name__}: {error}"}
            except BaseException:  # the agent is being stopped; the worker is waiting and cannot be reused
                self.close()
                raise
            deadline += time.monotonic() - started  # time spent on our side is not the code's
            self.proc.stdin.write(json.dumps(reply) + "\n")
            self.proc.stdin.flush()

    def close(self):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait()
        self.proc = None

    def _start(self):
        self.lines = queue.Queue()
        # -I -S: no site-packages, no environment variables, no user site. -u: unbuffered pipes.
        cmd = [
            "/usr/bin/sandbox-exec", "-p", self.profile,
            os.path.realpath(sys.executable), "-I", "-S", "-u", str(WORKER),
        ]
        if self.extra_read_only:
            cmd.append(str(self.extra_read_only[0]))
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            cwd=self.folder, env={}, text=True,
        )
        threading.Thread(target=self._read, args=(self.proc, self.lines), daemon=True).start()

    def _memory(self) -> int:
        try:
            return process_bytes(self.proc.pid)
        except OSError:  # it has just exited
            return 0

    @staticmethod
    def _read(proc, lines):
        for line in proc.stdout:
            lines.put(line)
        lines.put(None)

    def _kill(self, why: str) -> str:
        self.close()
        return f"{why}. The Python session was restarted and its variables are gone."
