"""How much RAM this process is using."""

import ctypes
import os

_libproc = ctypes.CDLL("/usr/lib/libproc.dylib")


def process_bytes(pid: int | None = None) -> int:
    """A process's physical footprint, the number Activity Monitor calls Memory. Ours by default.

    It includes the unified memory MLX allocates for the GPU, which RSS does not.
    """
    usage = (ctypes.c_uint64 * 12)()  # struct rusage_info_v0: uuid[16], then ten uint64
    if _libproc.proc_pid_rusage(pid or os.getpid(), 0, ctypes.byref(usage)) != 0:
        raise OSError("proc_pid_rusage failed")
    return usage[9]  # ri_phys_footprint
