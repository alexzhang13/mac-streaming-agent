"""How much RAM this process is using."""

import ctypes
import os

_libproc = ctypes.CDLL("/usr/lib/libproc.dylib")


def process_bytes(pid: int | None = None) -> int:
    usage = (ctypes.c_uint64 * 12)()
    if _libproc.proc_pid_rusage(pid or os.getpid(), 0, ctypes.byref(usage)) != 0:
        raise OSError("proc_pid_rusage failed")
    return usage[9]
