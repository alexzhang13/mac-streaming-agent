"""Zero-root Apple Silicon hardware telemetry and self-calibration.

Exposes the five core host metrics used by TinyJarvis's adaptive policy and debug HUD:
  1. Power      — total system watts (AppleSMC PSTR) + GPU watts (IOReport)
  2. Memory     — Activity Monitor used/total GiB, compression & swap-out MB/s, pressure
  3. Bandwidth  — DRAM + Memory Controller/Fabric watts (IOReport) + GPU active % & P-state
  4. Thermals   — peak SoC die temp (IOHID PMU tdie) + normalized fan % (AppleSMC)
  5. CPU/Agent  — P-core/E-core active %, battery state, and agent physical footprint

Every undocumented sensor channel degrades gracefully to `None` if unavailable on a
given Mac or macOS version, so the policy can always fall back cleanly to public Mach
and sysctl signals.
"""

from __future__ import annotations

import ctypes
import os
import struct
import subprocess
import time
from dataclasses import asdict, dataclass
from typing import Any

from core.monitor.memory import process_bytes

_PAGE_SIZE = os.sysconf("SC_PAGE_SIZE")
_HOST_VM_INFO64 = 4
_GIB = float(1024**3)
_MIB = float(1024**2)

_libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
_cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
_iokit = ctypes.CDLL("/System/Library/Frameworks/IOKit.framework/IOKit")
try:
    _ior = ctypes.CDLL("/usr/lib/libIOReport.dylib")
except OSError:
    _ior = None

# --- libc bindings ---
_libc.mach_host_self.restype = ctypes.c_uint
_libc.mach_task_self.restype = ctypes.c_uint
_libc.host_statistics64.argtypes = [
    ctypes.c_uint,
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_int32),
    ctypes.POINTER(ctypes.c_uint),
]
_libc.host_statistics64.restype = ctypes.c_int
_libc.sysctlbyname.argtypes = [
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_size_t),
    ctypes.c_void_p,
    ctypes.c_size_t,
]
_libc.sysctlbyname.restype = ctypes.c_int
_libc.proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
_libc.proc_pid_rusage.restype = ctypes.c_int

# --- CoreFoundation bindings ---
CFTypeRef = ctypes.c_void_p
CFStringRef = ctypes.c_void_p
CFDictionaryRef = ctypes.c_void_p
CFMutableDictionaryRef = ctypes.c_void_p
CFArrayRef = ctypes.c_void_p
CFNumberRef = ctypes.c_void_p

_cf.CFStringCreateWithCString.argtypes = [CFTypeRef, ctypes.c_char_p, ctypes.c_uint32]
_cf.CFStringCreateWithCString.restype = CFStringRef
_cf.CFNumberCreate.argtypes = [CFTypeRef, ctypes.c_int, ctypes.c_void_p]
_cf.CFNumberCreate.restype = CFNumberRef
_cf.CFDictionaryCreate.argtypes = [
    CFTypeRef,
    ctypes.POINTER(CFTypeRef),
    ctypes.POINTER(CFTypeRef),
    ctypes.c_long,
    CFTypeRef,
    CFTypeRef,
]
_cf.CFDictionaryCreate.restype = CFDictionaryRef
_cf.CFDictionaryGetValue.argtypes = [CFDictionaryRef, CFTypeRef]
_cf.CFDictionaryGetValue.restype = CFTypeRef
_cf.CFArrayGetCount.argtypes = [CFArrayRef]
_cf.CFArrayGetCount.restype = ctypes.c_long
_cf.CFArrayGetValueAtIndex.argtypes = [CFArrayRef, ctypes.c_long]
_cf.CFArrayGetValueAtIndex.restype = CFTypeRef
_cf.CFStringGetCString.argtypes = [CFStringRef, ctypes.c_char_p, ctypes.c_long, ctypes.c_uint32]
_cf.CFStringGetCString.restype = ctypes.c_bool
_cf.CFRelease.argtypes = [CFTypeRef]

# --- IOKit HID & SMC bindings ---
_iokit.IOHIDEventSystemClientCreate.argtypes = [CFTypeRef]
_iokit.IOHIDEventSystemClientCreate.restype = CFTypeRef
_iokit.IOHIDEventSystemClientSetMatching.argtypes = [CFTypeRef, CFDictionaryRef]
_iokit.IOHIDEventSystemClientCopyServices.argtypes = [CFTypeRef]
_iokit.IOHIDEventSystemClientCopyServices.restype = CFArrayRef
_iokit.IOHIDServiceClientCopyProperty.argtypes = [CFTypeRef, CFStringRef]
_iokit.IOHIDServiceClientCopyProperty.restype = CFTypeRef
_iokit.IOHIDServiceClientCopyEvent.argtypes = [CFTypeRef, ctypes.c_int64, ctypes.c_int32, ctypes.c_int64]
_iokit.IOHIDServiceClientCopyEvent.restype = CFTypeRef
_iokit.IOHIDEventGetFloatValue.argtypes = [CFTypeRef, ctypes.c_int32]
_iokit.IOHIDEventGetFloatValue.restype = ctypes.c_double

_iokit.IOServiceMatching.argtypes = [ctypes.c_char_p]
_iokit.IOServiceMatching.restype = ctypes.c_void_p
_iokit.IOServiceGetMatchingService.argtypes = [ctypes.c_uint, ctypes.c_void_p]
_iokit.IOServiceGetMatchingService.restype = ctypes.c_uint
_iokit.IORegistryEntryCreateIterator.argtypes = [ctypes.c_uint, ctypes.c_char_p, ctypes.c_uint, ctypes.POINTER(ctypes.c_uint)]
_iokit.IORegistryEntryCreateIterator.restype = ctypes.c_int
_iokit.IOIteratorNext.argtypes = [ctypes.c_uint]
_iokit.IOIteratorNext.restype = ctypes.c_uint
_iokit.IOObjectGetClass.argtypes = [ctypes.c_uint, ctypes.c_char_p]
_iokit.IOObjectGetClass.restype = ctypes.c_int
_iokit.IORegistryEntryCreateCFProperty.argtypes = [ctypes.c_uint, CFStringRef, CFTypeRef, ctypes.c_uint]
_iokit.IORegistryEntryCreateCFProperty.restype = CFTypeRef
_cf.CFNumberGetValue.argtypes = [CFNumberRef, ctypes.c_int, ctypes.c_void_p]
_cf.CFNumberGetValue.restype = ctypes.c_bool
_iokit.IOServiceOpen.argtypes = [ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.POINTER(ctypes.c_uint)]
_iokit.IOServiceOpen.restype = ctypes.c_int
_iokit.IOServiceClose.argtypes = [ctypes.c_uint]
_iokit.IOObjectRelease.argtypes = [ctypes.c_uint]
_iokit.IOConnectCallStructMethod.argtypes = [
    ctypes.c_uint,
    ctypes.c_uint,
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_size_t),
]
_iokit.IOConnectCallStructMethod.restype = ctypes.c_int

if _ior is not None:
    _ior.IOReportCopyChannelsInGroup.argtypes = [
        CFStringRef,
        CFStringRef,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
    ]
    _ior.IOReportCopyChannelsInGroup.restype = CFMutableDictionaryRef
    _ior.IOReportMergeChannels.argtypes = [CFMutableDictionaryRef, CFDictionaryRef, CFTypeRef]
    _ior.IOReportCreateSubscription.argtypes = [
        CFTypeRef,
        CFMutableDictionaryRef,
        ctypes.POINTER(CFMutableDictionaryRef),
        ctypes.c_uint64,
        CFTypeRef,
    ]
    _ior.IOReportCreateSubscription.restype = CFTypeRef
    _ior.IOReportCreateSamples.argtypes = [CFTypeRef, CFMutableDictionaryRef, CFTypeRef]
    _ior.IOReportCreateSamples.restype = CFDictionaryRef
    _ior.IOReportCreateSamplesDelta.argtypes = [CFDictionaryRef, CFDictionaryRef, CFTypeRef]
    _ior.IOReportCreateSamplesDelta.restype = CFDictionaryRef
    _ior.IOReportChannelGetGroup.argtypes = [CFDictionaryRef]
    _ior.IOReportChannelGetGroup.restype = CFStringRef
    _ior.IOReportChannelGetChannelName.argtypes = [CFDictionaryRef]
    _ior.IOReportChannelGetChannelName.restype = CFStringRef
    _ior.IOReportChannelGetUnitLabel.argtypes = [CFDictionaryRef]
    _ior.IOReportChannelGetUnitLabel.restype = CFStringRef
    _ior.IOReportChannelGetFormat.argtypes = [CFDictionaryRef]
    _ior.IOReportChannelGetFormat.restype = ctypes.c_int
    _ior.IOReportSimpleGetIntegerValue.argtypes = [CFDictionaryRef, ctypes.c_int32]
    _ior.IOReportSimpleGetIntegerValue.restype = ctypes.c_int64
    _ior.IOReportStateGetCount.argtypes = [CFDictionaryRef]
    _ior.IOReportStateGetCount.restype = ctypes.c_int32
    _ior.IOReportStateGetNameForIndex.argtypes = [CFDictionaryRef, ctypes.c_int32]
    _ior.IOReportStateGetNameForIndex.restype = CFStringRef
    _ior.IOReportStateGetResidency.argtypes = [CFDictionaryRef, ctypes.c_int32]
    _ior.IOReportStateGetResidency.restype = ctypes.c_uint64


def _cfstr(s: str) -> CFStringRef:
    return _cf.CFStringCreateWithCString(None, s.encode("utf-8"), 0x08000100)


def _from_cfstr(ref: CFStringRef) -> str:
    if not ref:
        return ""
    buf = ctypes.create_string_buffer(256)
    if _cf.CFStringGetCString(ref, buf, 256, 0x08000100):
        return buf.value.decode("utf-8", errors="replace")
    return ""


def _sysctl_u64(name: str, default: int = 0) -> int:
    val = ctypes.c_uint64(0)
    sz = ctypes.c_size_t(ctypes.sizeof(val))
    if _libc.sysctlbyname(name.encode("ascii"), ctypes.byref(val), ctypes.byref(sz), None, 0) != 0:
        return default
    return int(val.value)


def _sysctl_u32(name: str, default: int = 0) -> int:
    val = ctypes.c_uint32(0)
    sz = ctypes.c_size_t(ctypes.sizeof(val))
    if _libc.sysctlbyname(name.encode("ascii"), ctypes.byref(val), ctypes.byref(sz), None, 0) != 0:
        return default
    return int(val.value)


def _sysctl_str(name: str, default: str = "") -> str:
    sz = ctypes.c_size_t(0)
    raw = name.encode("ascii")
    if _libc.sysctlbyname(raw, None, ctypes.byref(sz), None, 0) != 0 or sz.value == 0:
        return default
    buf = ctypes.create_string_buffer(sz.value)
    if _libc.sysctlbyname(raw, buf, ctypes.byref(sz), None, 0) != 0:
        return default
    return buf.value.decode("utf-8", errors="replace").strip()


def _pid_footprint_mb(pid: int) -> float:
    if pid == os.getpid():
        return process_bytes() / _MIB
    usage = (ctypes.c_uint64 * 48)()
    if _libc.proc_pid_rusage(pid, 4, ctypes.byref(usage)) != 0:
        return 0.0
    return usage[9] / _MIB


class _VMStatistics64(ctypes.Structure):
    _fields_ = [
        ("free_count", ctypes.c_uint),
        ("active_count", ctypes.c_uint),
        ("inactive_count", ctypes.c_uint),
        ("wire_count", ctypes.c_uint),
        ("zero_fill_count", ctypes.c_uint64),
        ("reactivations", ctypes.c_uint64),
        ("pageins", ctypes.c_uint64),
        ("pageouts", ctypes.c_uint64),
        ("faults", ctypes.c_uint64),
        ("cow_faults", ctypes.c_uint64),
        ("lookups", ctypes.c_uint64),
        ("hits", ctypes.c_uint64),
        ("purges", ctypes.c_uint64),
        ("purgeable_count", ctypes.c_uint),
        ("speculative_count", ctypes.c_uint),
        ("decompressions", ctypes.c_uint64),
        ("compressions", ctypes.c_uint64),
        ("swapins", ctypes.c_uint64),
        ("swapouts", ctypes.c_uint64),
        ("compressor_page_count", ctypes.c_uint),
        ("throttled_count", ctypes.c_uint),
        ("external_page_count", ctypes.c_uint),
        ("internal_page_count", ctypes.c_uint),
        ("total_uncompressed_pages_in_compressor", ctypes.c_uint64),
    ]


class _SwapUsage(ctypes.Structure):
    _fields_ = [
        ("total", ctypes.c_uint64),
        ("avail", ctypes.c_uint64),
        ("used", ctypes.c_uint64),
        ("pagesize", ctypes.c_uint32),
        ("encrypted", ctypes.c_int),
    ]


class _SMCVers(ctypes.Structure):
    _fields_ = [
        ("major", ctypes.c_char),
        ("minor", ctypes.c_char),
        ("build", ctypes.c_char),
        ("reserved", ctypes.c_char),
        ("release", ctypes.c_uint16),
    ]


class _SMCLimit(ctypes.Structure):
    _fields_ = [
        ("version", ctypes.c_uint16),
        ("length", ctypes.c_uint16),
        ("cpuPLimit", ctypes.c_uint32),
        ("gpuPLimit", ctypes.c_uint32),
        ("memPLimit", ctypes.c_uint32),
    ]


class _SMCKeyInfo(ctypes.Structure):
    _fields_ = [
        ("dataSize", ctypes.c_uint32),
        ("dataType", ctypes.c_uint32),
        ("dataAttributes", ctypes.c_uint8),
    ]


class _SMCKeyData(ctypes.Structure):
    _fields_ = [
        ("key", ctypes.c_uint32),
        ("vers", _SMCVers),
        ("pLimitData", _SMCLimit),
        ("keyInfo", _SMCKeyInfo),
        ("result", ctypes.c_uint8),
        ("status", ctypes.c_uint8),
        ("data8", ctypes.c_uint8),
        ("data32", ctypes.c_uint32),
        ("bytes", ctypes.c_uint8 * 32),
    ]


def _fourcc(key: str) -> int:
    val = 0
    for b in key.encode("ascii"):
        val = (val << 8) | b
    return val


class _SMCReader:
    """Zero-root AppleSMC reader for total power (PSTR) and fan RPM (F0Ac/F0Mn/F0Mx)."""

    def __init__(self) -> None:
        self._svc = _iokit.IOServiceGetMatchingService(0, _iokit.IOServiceMatching(b"AppleSMC"))
        self._conn = ctypes.c_uint(0)
        self._ok = False
        self._key_info: dict[str, tuple[str, int]] = {}
        if self._svc:
            rc = _iokit.IOServiceOpen(self._svc, _libc.mach_task_self(), 0, ctypes.byref(self._conn))
            self._ok = rc == 0

    def read_number(self, key: str) -> float | None:
        if not self._ok:
            return None
        info = self._key_info.get(key)
        inp = _SMCKeyData()
        inp.key = _fourcc(key)
        if info is None:
            out = _SMCKeyData()
            inp.data8 = 9  # kSMCGetKeyInfo
            out_sz = ctypes.c_size_t(ctypes.sizeof(out))
            rc = _iokit.IOConnectCallStructMethod(
                self._conn, 2, ctypes.byref(inp), ctypes.sizeof(inp), ctypes.byref(out), ctypes.byref(out_sz)
            )
            if rc != 0 or out.result != 0:
                return None
            dtype = out.keyInfo.dataType.to_bytes(4, "big").decode("ascii", errors="replace")
            info = (dtype, int(out.keyInfo.dataSize))
            self._key_info[key] = info
        dtype, dsize = info
        inp.keyInfo.dataSize = dsize
        inp.data8 = 5  # kSMCReadKey
        out2 = _SMCKeyData()
        out_sz = ctypes.c_size_t(ctypes.sizeof(out2))
        rc = _iokit.IOConnectCallStructMethod(
            self._conn, 2, ctypes.byref(inp), ctypes.sizeof(inp), ctypes.byref(out2), ctypes.byref(out_sz)
        )
        if rc != 0 or out2.result != 0:
            return None
        raw = bytes(out2.bytes[:dsize])
        if dtype == "flt " and len(raw) == 4:
            return float(struct.unpack("<f", raw)[0])
        if dtype == "fpe2" and len(raw) == 2:
            return ((raw[0] << 8) | raw[1]) / 4.0
        if dtype in ("ui8 ", "ui16", "ui32"):
            return float(int.from_bytes(raw, "big"))
        return None

    def close(self) -> None:
        if self._ok:
            _iokit.IOServiceClose(self._conn)
            self._ok = False
        if self._svc:
            _iokit.IOObjectRelease(self._svc)
            self._svc = 0


class _HIDThermalReader:
    """Zero-root reader for Apple Silicon on-die PMU temperature sensors."""

    def __init__(self) -> None:
        self._client = _iokit.IOHIDEventSystemClientCreate(None)
        self._services = None
        self._die_svcs: list[CFTypeRef] = []
        if not self._client:
            return
        page = ctypes.c_int32(0xFF00)
        usage = ctypes.c_int32(5)
        k1, k2 = _cfstr("PrimaryUsagePage"), _cfstr("PrimaryUsage")
        v1 = _cf.CFNumberCreate(None, 3, ctypes.byref(page))
        v2 = _cf.CFNumberCreate(None, 3, ctypes.byref(usage))
        keys = (CFTypeRef * 2)(k1, k2)
        vals = (CFTypeRef * 2)(v1, v2)
        kcb = ctypes.c_void_p.in_dll(_cf, "kCFTypeDictionaryKeyCallBacks")
        vcb = ctypes.c_void_p.in_dll(_cf, "kCFTypeDictionaryValueCallBacks")
        matching = _cf.CFDictionaryCreate(None, keys, vals, 2, ctypes.byref(kcb), ctypes.byref(vcb))
        _iokit.IOHIDEventSystemClientSetMatching(self._client, matching)
        self._services = _iokit.IOHIDEventSystemClientCopyServices(self._client)
        prod_key = _cfstr("Product")
        if self._services:
            for i in range(_cf.CFArrayGetCount(self._services)):
                svc = _cf.CFArrayGetValueAtIndex(self._services, i)
                name_ref = _iokit.IOHIDServiceClientCopyProperty(svc, prod_key)
                name = _from_cfstr(name_ref)
                if name_ref:
                    _cf.CFRelease(name_ref)
                if name.startswith("PMU tdie") or name.startswith("PMU2 tdie"):
                    self._die_svcs.append(svc)
        for ref in (matching, k1, k2, v1, v2, prod_key):
            _cf.CFRelease(ref)

    def read_max_c(self) -> float | None:
        if not self._services or not self._die_svcs:
            return None
        vals: list[float] = []
        for svc in self._die_svcs:
            ev = _iokit.IOHIDServiceClientCopyEvent(svc, 15, 0, 0)
            if not ev:
                continue
            val = float(_iokit.IOHIDEventGetFloatValue(ev, 15 << 16))
            _cf.CFRelease(ev)
            if 5.0 <= val <= 130.0:
                vals.append(val)
        return max(vals) if vals else None

    def close(self) -> None:
        self._die_svcs.clear()
        if self._services:
            _cf.CFRelease(self._services)
            self._services = None
        if self._client:
            _cf.CFRelease(self._client)
            self._client = None


_DCS_BW_CHANNELS = {"AMCC RD+WR": "mem_bw_gbps", "AGX RD+WR": "gpu_bw_gbps",
                    "PACC0 RD+WR": "cpu_bw_gbps", "EACC0 RD+WR": "cpu_bw_gbps"}


class _GPUClientReader:
    """GPU time used by each process, from the IORegistry (no root).

    Every Metal client of the GPU is an `AGXDeviceUserClient` under the accelerator. Its "AppUsage" property
    lists the GPU time (ns) that client has used, and "IOUserClientCreator" names its process ("pid N, name").
    These entries are not registered services, so they are found by walking the accelerator's subtree rather
    than by class matching. Differencing two reads gives each process's share of GPU time, which separates
    the user's GPU demand from the agent's own. Activity Monitor's GPU column reads the same counters.
    """

    def __init__(self) -> None:
        self._accel = 0
        self._k_usage = _cfstr("AppUsage")
        self._k_creator = _cfstr("IOUserClientCreator")
        self._k_time = _cfstr("accumulatedGPUTime")
        try:
            self._accel = _iokit.IOServiceGetMatchingService(0, _iokit.IOServiceMatching(b"IOAccelerator"))
        except Exception:
            self._accel = 0
        self._prev: tuple[float, dict[int, int]] | None = None

    def _read(self) -> dict[int, int] | None:
        if not self._accel:
            return None
        it = ctypes.c_uint(0)
        if _iokit.IORegistryEntryCreateIterator(self._accel, b"IOService", 1, ctypes.byref(it)) != 0:
            return None
        out: dict[int, int] = {}
        cls = ctypes.create_string_buffer(128)
        val = ctypes.c_int64(0)
        try:
            while True:
                e = _iokit.IOIteratorNext(it.value)
                if not e:
                    break
                try:
                    _iokit.IOObjectGetClass(e, cls)
                    if cls.value != b"AGXDeviceUserClient":
                        continue
                    usage = _iokit.IORegistryEntryCreateCFProperty(e, self._k_usage, None, 0)
                    if not usage:
                        continue
                    creator = _iokit.IORegistryEntryCreateCFProperty(e, self._k_creator, None, 0)
                    try:
                        name = _from_cfstr(creator) if creator else ""
                        if not name.startswith("pid "):
                            continue
                        pid = int(name[4:].split(",", 1)[0])
                        total = 0
                        for i in range(_cf.CFArrayGetCount(usage)):
                            d = _cf.CFArrayGetValueAtIndex(usage, i)
                            num = _cf.CFDictionaryGetValue(d, self._k_time) if d else None
                            if num and _cf.CFNumberGetValue(num, 4, ctypes.byref(val)):  # kCFNumberSInt64Type
                                total += int(val.value)
                        out[pid] = out.get(pid, 0) + total
                    finally:
                        _cf.CFRelease(usage)
                        if creator:
                            _cf.CFRelease(creator)
                finally:
                    _iokit.IOObjectRelease(e)
        finally:
            _iokit.IOObjectRelease(it.value)
        return out

    def read(self, self_pid: int) -> tuple[float | None, float | None]:
        """(GPU % used by other processes, GPU % used by `self_pid`) since the previous call."""
        now = time.monotonic()
        cur = self._read()
        if cur is None:
            return None, None
        prev, self._prev = self._prev, (now, cur)
        if prev is None:
            return None, None
        dt_ns = max(1e6, (now - prev[0]) * 1e9)
        other = mine = 0
        for pid, ns in cur.items():
            d = ns - prev[1].get(pid, ns)  # a process first seen now counts from the next read
            if d <= 0:
                continue
            if pid == self_pid:
                mine += d
            else:
                other += d
        return min(100.0, 100.0 * other / dt_ns), min(100.0, 100.0 * mine / dt_ns)


class _IOReportReader:
    """Zero-root IOReport reader for subsystem Watts and GPU/CPU residency."""

    def __init__(self) -> None:
        self._ok = False
        self._sub = None
        self._sub_dict = CFMutableDictionaryRef()
        self._prev_sample = None
        self._prev_t: float | None = None
        self._ch_key = None
        if _ior is None:
            return
        try:
            self._ch_key = _cfstr("IOReportChannels")
            s_energy = _cfstr("Energy Model")
            s_gpu = _cfstr("GPU Stats")
            s_gpu_ps = _cfstr("GPU Performance States")
            s_cpu = _cfstr("CPU Stats")
            s_cpu_ps = _cfstr("CPU Core Performance States")
            ch = _ior.IOReportCopyChannelsInGroup(s_energy, None, 0, 0, 0)
            c2 = _ior.IOReportCopyChannelsInGroup(s_gpu, s_gpu_ps, 0, 0, 0)
            c3 = _ior.IOReportCopyChannelsInGroup(s_cpu, s_cpu_ps, 0, 0, 0)
            if c2:
                _ior.IOReportMergeChannels(ch, c2, None)
                _cf.CFRelease(c2)
            if c3:
                _ior.IOReportMergeChannels(ch, c3, None)
                _cf.CFRelease(c3)
            # Memory-controller bandwidth histograms (whole SoC, GPU, P- and E-cluster). Live on macOS 27.
            s_pmp, s_dcs = _cfstr("PMP"), _cfstr("DCS BW")
            c4 = _ior.IOReportCopyChannelsInGroup(s_pmp, s_dcs, 0, 0, 0)
            if c4:
                _ior.IOReportMergeChannels(ch, c4, None)
                _cf.CFRelease(c4)
            for ref in (s_energy, s_gpu, s_gpu_ps, s_cpu, s_cpu_ps, s_pmp, s_dcs):
                _cf.CFRelease(ref)
            self._sub = _ior.IOReportCreateSubscription(None, ch, ctypes.byref(self._sub_dict), 0, None)
            _cf.CFRelease(ch)
            self._ok = bool(self._sub)
        except Exception:
            self._ok = False

    def read(self) -> dict[str, float | None]:
        out: dict[str, float | None] = {
            "cpu_power_w": None,
            "gpu_power_w": None,
            "dram_power_w": None,
            "mem_ctrl_power_w": None,
            "gpu_active_pct": None,
            "gpu_pstate": None,
            "pcpu_active_pct": None,
            "ecpu_active_pct": None,
            "mem_bw_gbps": None,
            "gpu_bw_gbps": None,
            "cpu_bw_gbps": None,
        }
        if not self._ok or _ior is None:
            return out
        now = time.perf_counter()
        cur = _ior.IOReportCreateSamples(self._sub, self._sub_dict, None)
        if not cur:
            return out
        if self._prev_sample is None or self._prev_t is None or (now - self._prev_t) < 0.04:
            if self._prev_sample is not None:
                _cf.CFRelease(self._prev_sample)
            self._prev_sample = cur
            self._prev_t = now
            return out

        dt = now - self._prev_t
        delta = _ior.IOReportCreateSamplesDelta(self._prev_sample, cur, None)
        _cf.CFRelease(self._prev_sample)
        self._prev_sample = cur
        self._prev_t = now
        if not delta:
            return out

        arr = _cf.CFDictionaryGetValue(delta, self._ch_key)
        if not arr:
            _cf.CFRelease(delta)
            return out

        unit_scale = {"nJ": 1e-9, "uJ": 1e-6, "mJ": 1e-3, "J": 1.0}
        amcc_w = 0.0
        dcs_w = 0.0
        ecpu_vals: list[float] = []
        pcpu_vals: list[float] = []

        for i in range(_cf.CFArrayGetCount(arr)):
            ch = _cf.CFArrayGetValueAtIndex(arr, i)
            grp = _from_cfstr(_ior.IOReportChannelGetGroup(ch))
            name = _from_cfstr(_ior.IOReportChannelGetChannelName(ch))
            fmt = _ior.IOReportChannelGetFormat(ch)
            if grp == "PMP" and name in _DCS_BW_CHANNELS:
                # Histogram of time spent in bandwidth buckets named like "12 GB/s": report the residency-weighted mean.
                total = weighted = 0.0
                for j in range(_ior.IOReportStateGetCount(ch)):
                    label = _from_cfstr(_ior.IOReportStateGetNameForIndex(ch, j)).strip()
                    res = _ior.IOReportStateGetResidency(ch, j)
                    try:
                        gb = float(label.replace("GB/s", "").strip())
                    except ValueError:
                        continue
                    total += res
                    weighted += gb * res
                if total > 0:
                    key = _DCS_BW_CHANNELS[name]
                    out[key] = (out[key] or 0.0) + weighted / total
                continue
            if grp == "Energy Model" and name in ("CPU Energy", "GPU", "GPU Energy", "DRAM", "AMCC", "DCS"):
                unit = _from_cfstr(_ior.IOReportChannelGetUnitLabel(ch)).strip()
                val = _ior.IOReportSimpleGetIntegerValue(ch, 0)
                w = max(0.0, val * unit_scale.get(unit, 0.0) / dt)
                if name == "CPU Energy":
                    out["cpu_power_w"] = w
                elif name in ("GPU", "GPU Energy"):
                    # "GPU" (mJ) froze on macOS 27.2.1; "GPU Energy" (nJ) is the same quantity and still live.
                    out["gpu_power_w"] = max(out["gpu_power_w"] or 0.0, w)
                elif name == "DRAM":
                    out["dram_power_w"] = w
                elif name == "AMCC":
                    amcc_w = w
                elif name == "DCS":
                    dcs_w = w
            elif fmt == 2:
                cnt = _ior.IOReportStateGetCount(ch)
                if name == "GPUPH":
                    total = idle = active_weighted = active_res = active_idx = 0
                    for j in range(cnt):
                        st = _from_cfstr(_ior.IOReportStateGetNameForIndex(ch, j))
                        res = _ior.IOReportStateGetResidency(ch, j)
                        total += res
                        if st in ("OFF", "IDLE", "DOWN"):
                            idle += res
                        else:
                            active_idx += 1
                            active_res += res
                            active_weighted += active_idx * res
                    if total > 0:
                        out["gpu_active_pct"] = 100.0 * (total - idle) / total
                        out["gpu_pstate"] = (active_weighted / active_res) if active_res > 0 else 0.0
                elif name.startswith("ECPU") or name.startswith("PCPU"):
                    total = idle = 0
                    for j in range(cnt):
                        st = _from_cfstr(_ior.IOReportStateGetNameForIndex(ch, j))
                        res = _ior.IOReportStateGetResidency(ch, j)
                        total += res
                        if st in ("OFF", "IDLE", "DOWN"):
                            idle += res
                    if total > 0:
                        pct = 100.0 * (total - idle) / total
                        (ecpu_vals if name.startswith("ECPU") else pcpu_vals).append(pct)

        if amcc_w > 0.0 or dcs_w > 0.0:
            out["mem_ctrl_power_w"] = amcc_w + dcs_w
        if ecpu_vals:
            out["ecpu_active_pct"] = sum(ecpu_vals) / len(ecpu_vals)
        if pcpu_vals:
            out["pcpu_active_pct"] = sum(pcpu_vals) / len(pcpu_vals)
        _cf.CFRelease(delta)
        return out

    def close(self) -> None:
        if self._prev_sample is not None:
            _cf.CFRelease(self._prev_sample)
            self._prev_sample = None
        if self._ch_key is not None:
            _cf.CFRelease(self._ch_key)
            self._ch_key = None
        self._ok = False


def _read_battery_status() -> tuple[bool, int | None]:
    """Return (on_battery, battery_pct) via pmset -g batt (zero-popup, cached)."""
    try:
        out = subprocess.check_output(["pmset", "-g", "batt"], text=True, timeout=1.0)
    except Exception:
        return (False, None)
    on_batt = "Battery Power" in out
    pct: int | None = None
    for tok in out.split():
        if tok.endswith("%;") or tok.endswith("%"):
            digits = tok.rstrip("%;")
            if digits.isdigit():
                pct = int(digits)
                break
    return (on_batt, pct)


@dataclass(frozen=True)
class HardwareProfile:
    """Self-calibrated host hardware capabilities discovered once at startup."""

    chip: str
    total_ram_gib: float
    p_cores: int
    e_cores: int
    has_fan: bool
    fan_min_rpm: float
    fan_max_rpm: float


@dataclass(frozen=True)
class SystemMetrics:
    """Normalized snapshot of the 5 core host resource signals."""

    ts: float
    # 1. Power
    system_power_w: float | None = None
    gpu_power_w: float | None = None
    cpu_power_w: float | None = None
    # 2. Memory
    mem_used_gib: float = 0.0
    mem_total_gib: float = 0.0
    compress_mbps: float = 0.0
    swapout_mbps: float = 0.0
    swap_used_gib: float = 0.0
    pressure_level: int = 1  # 1=Normal, 2=Warning, 4=Critical
    agent_footprint_mb: float = 0.0
    # 3. Bandwidth & GPU
    mem_bw_power_w: float | None = None  # DRAM + AMCC/DCS memory fabric Watts
    mem_bw_gbps: float | None = None  # memory-controller traffic, all clients (IOReport PMP "DCS BW")
    gpu_bw_gbps: float | None = None  # GPU share of it
    cpu_bw_gbps: float | None = None  # P- plus E-cluster share of it
    gpu_active_pct: float | None = None
    gpu_pstate: float | None = None
    gpu_other_pct: float | None = None  # GPU time used by processes other than the agent, % of wall time
    gpu_self_pct: float | None = None  # GPU time used by the agent's own process
    # 4. Thermals & Acoustics
    die_temp_c: float | None = None
    fan_rpm: float | None = None
    fan_pct: float | None = None  # 0..100 normalized to [F0Mn, F0Mx], None if fanless
    # 5. CPU & Power Source
    pcpu_active_pct: float | None = None
    ecpu_active_pct: float | None = None
    on_battery: bool = False
    battery_pct: int | None = None

    @property
    def mem_headroom_gib(self) -> float:
        return max(0.0, self.mem_total_gib - self.mem_used_gib)

    def format_for_agent(self, strategy_name: str | None = None, tok_s: float | None = None) -> str:
        """Compact one-line telemetry block that can be injected into the LLM context."""
        parts = [
            f"pwr={self.system_power_w:.1f}W" if self.system_power_w is not None else "pwr=n/a",
            f"cpu={self.cpu_power_w:.1f}W" if self.cpu_power_w is not None else "cpu=n/a",
            f"mem={self.mem_used_gib:.1f}/{self.mem_total_gib:.0f}GB(comp={self.compress_mbps:.0f}MB/s)",
            f"bw={self.mem_bw_power_w:.1f}W" if self.mem_bw_power_w is not None else "bw=n/a",
            f"gpu={self.gpu_active_pct:.0f}%" if self.gpu_active_pct is not None else "gpu=n/a",
            f"temp={self.die_temp_c:.0f}C" if self.die_temp_c is not None else "temp=n/a",
        ]
        if self.fan_pct is not None:
            parts.append(f"fan={self.fan_pct:.0f}%")
        if self.on_battery:
            parts.append(f"batt={self.battery_pct}%" if self.battery_pct is not None else "batt")
        if strategy_name:
            parts.append(f"strategy={strategy_name}")
        if tok_s is not None:
            parts.append(f"tps={tok_s:.1f}")
        return "[SYS " + " | ".join(parts) + "]"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["mem_headroom_gib"] = round(self.mem_headroom_gib, 3)
        return d


class SensorMonitor:
    """Zero-root Mac sensor sampler with automatic hardware profile discovery."""

    def __init__(self) -> None:
        self._smc = _SMCReader()
        self._hid = _HIDThermalReader()
        self._ior = _IOReportReader()
        self._gpuc = _GPUClientReader()
        self.profile = self._discover_hardware()
        self._prev_vm: tuple[float, int, int] | None = None
        self._batt_cache: tuple[float, bool, int | None] = (0.0, False, None)
        # Prime delta-based IOReport and Mach VM counters.
        self._ior.read()
        self._gpuc.read(os.getpid())
        self._read_vm()

    def _discover_hardware(self) -> HardwareProfile:
        total_ram = _sysctl_u64("hw.memsize", 16 * int(_GIB)) / _GIB
        p_cores = _sysctl_u32("hw.perflevel0.physicalcpu", 4)
        e_cores = _sysctl_u32("hw.perflevel1.physicalcpu", 4)
        chip = _sysctl_str("machdep.cpu.brand_string", "Apple Silicon")
        fnum = self._smc.read_number("FNum")
        has_fan = bool(fnum is not None and fnum >= 1.0)
        fmin = self._smc.read_number("F0Mn") if has_fan else None
        fmax = self._smc.read_number("F0Mx") if has_fan else None
        return HardwareProfile(
            chip=chip,
            total_ram_gib=round(total_ram, 2),
            p_cores=p_cores,
            e_cores=e_cores,
            has_fan=has_fan,
            fan_min_rpm=fmin if fmin is not None else 1200.0,
            fan_max_rpm=fmax if fmax is not None else 5500.0,
        )

    def _read_vm(self) -> tuple[float, float, float, float, int]:
        vm = _VMStatistics64()
        count = ctypes.c_uint(ctypes.sizeof(vm) // 4)
        _libc.host_statistics64(
            _libc.mach_host_self(),
            _HOST_VM_INFO64,
            ctypes.cast(ctypes.byref(vm), ctypes.POINTER(ctypes.c_int32)),
            ctypes.byref(count),
        )
        app_pages = max(0, vm.internal_page_count - vm.purgeable_count)
        used_gib = (app_pages + vm.wire_count + vm.compressor_page_count) * _PAGE_SIZE / _GIB

        now = time.monotonic()
        comp_mbps = 0.0
        swapout_mbps = 0.0
        if self._prev_vm is not None:
            dt = max(1e-3, now - self._prev_vm[0])
            comp_mbps = max(0, vm.compressions - self._prev_vm[1]) * _PAGE_SIZE / _MIB / dt
            swapout_mbps = max(0, vm.swapouts - self._prev_vm[2]) * _PAGE_SIZE / _MIB / dt
        self._prev_vm = (now, int(vm.compressions), int(vm.swapouts))

        swap = _SwapUsage()
        sz = ctypes.c_size_t(ctypes.sizeof(swap))
        swap_gib = 0.0
        if _libc.sysctlbyname(b"vm.swapusage", ctypes.byref(swap), ctypes.byref(sz), None, 0) == 0:
            swap_gib = swap.used / _GIB

        pressure = _sysctl_u32("kern.memorystatus_vm_pressure_level", 1)
        return used_gib, comp_mbps, swapout_mbps, swap_gib, pressure

    def sample(self, *, agent_pid: int | None = None) -> SystemMetrics:
        """Read one fresh telemetry snapshot (~1.5-3 ms, zero root)."""
        now = time.time()
        used_gib, comp_mbps, swapout_mbps, swap_gib, pressure = self._read_vm()
        ior = self._ior.read()

        sys_w = self._smc.read_number("PSTR")
        die_c = self._hid.read_max_c()
        fan_rpm = self._smc.read_number("F0Ac") if self.profile.has_fan else None
        fan_pct: float | None = None
        if fan_rpm is not None and self.profile.has_fan:
            span = max(1.0, self.profile.fan_max_rpm - self.profile.fan_min_rpm)
            fan_pct = 0.0 if fan_rpm <= self.profile.fan_min_rpm + 30.0 else min(
                100.0, max(0.0, 100.0 * (fan_rpm - self.profile.fan_min_rpm) / span)
            )

        dram_w = ior["dram_power_w"]
        ctrl_w = ior["mem_ctrl_power_w"]
        bw_w = (dram_w or 0.0) + (ctrl_w or 0.0) if (dram_w is not None or ctrl_w is not None) else None

        # Refresh battery status at most every 5 seconds.
        if (now - self._batt_cache[0]) >= 5.0:
            on_batt, batt_pct = _read_battery_status()
            self._batt_cache = (now, on_batt, batt_pct)
        _, on_batt, batt_pct = self._batt_cache

        pid = agent_pid if agent_pid is not None else os.getpid()
        gpu_other, gpu_self = self._gpuc.read(pid)
        return SystemMetrics(
            ts=now,
            system_power_w=round(sys_w, 2) if sys_w is not None else None,
            gpu_power_w=round(ior["gpu_power_w"], 2) if ior["gpu_power_w"] is not None else None,
            cpu_power_w=round(ior["cpu_power_w"], 2) if ior["cpu_power_w"] is not None else None,
            mem_used_gib=round(used_gib, 3),
            mem_total_gib=self.profile.total_ram_gib,
            compress_mbps=round(comp_mbps, 1),
            swapout_mbps=round(swapout_mbps, 1),
            swap_used_gib=round(swap_gib, 3),
            pressure_level=pressure,
            agent_footprint_mb=round(_pid_footprint_mb(pid), 1),
            mem_bw_power_w=round(bw_w, 2) if bw_w is not None else None,
            mem_bw_gbps=round(ior["mem_bw_gbps"], 2) if ior["mem_bw_gbps"] is not None else None,
            gpu_bw_gbps=round(ior["gpu_bw_gbps"], 2) if ior["gpu_bw_gbps"] is not None else None,
            cpu_bw_gbps=round(ior["cpu_bw_gbps"], 2) if ior["cpu_bw_gbps"] is not None else None,
            gpu_active_pct=round(ior["gpu_active_pct"], 1) if ior["gpu_active_pct"] is not None else None,
            gpu_pstate=round(ior["gpu_pstate"], 2) if ior["gpu_pstate"] is not None else None,
            gpu_other_pct=round(gpu_other, 1) if gpu_other is not None else None,
            gpu_self_pct=round(gpu_self, 1) if gpu_self is not None else None,
            die_temp_c=round(die_c, 1) if die_c is not None else None,
            fan_rpm=round(fan_rpm, 0) if fan_rpm is not None else None,
            fan_pct=round(fan_pct, 1) if fan_pct is not None else None,
            pcpu_active_pct=round(ior["pcpu_active_pct"], 1) if ior["pcpu_active_pct"] is not None else None,
            ecpu_active_pct=round(ior["ecpu_active_pct"], 1) if ior["ecpu_active_pct"] is not None else None,
            on_battery=on_batt,
            battery_pct=batt_pct,
        )

    def close(self) -> None:
        self._smc.close()
        self._hid.close()
        self._ior.close()

    def __enter__(self) -> "SensorMonitor":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()
