"""Non-root Apple Silicon hardware, VM, thermal, and power telemetry + failsafe.

Combines:
- Mach host_statistics64 (Activity Monitor memory breakdown, compression/swap rates)
- sysctl (vm.swapusage, kern.memorystatus_vm_pressure_level, loadavg)
- proc_pid_rusage (physical footprint for any PID)
- libIOReport.dylib (CPU/GPU/DRAM/AMCC+DCS/ANE power in W, GPU active % & weighted
  P-state, E-core and P-core active %)
- IOHIDEventSystemClient (14 on-die PMU temperature sensors in deg C, battery temp)
- AppleSMC via IOKit (fan0/fan1 RPM, PSTR total system power in W)

Zero root required. Typical read time is ~1.5-3 ms.
"""

from __future__ import annotations

import ctypes
import os
import struct
import subprocess
import time
from dataclasses import asdict, dataclass

_libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
_cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
_iokit = ctypes.CDLL("/System/Library/Frameworks/IOKit.framework/IOKit")
_ior = ctypes.CDLL("/usr/lib/libIOReport.dylib")

PAGE = os.sysconf("SC_PAGE_SIZE")
HOST_VM_INFO64 = 4
PROCESSOR_CPU_LOAD_INFO = 2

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
_libc.host_processor_info.argtypes = [
    ctypes.c_uint,
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint),
    ctypes.POINTER(ctypes.POINTER(ctypes.c_int32)),
    ctypes.POINTER(ctypes.c_uint),
]
_libc.host_processor_info.restype = ctypes.c_int
_libc.vm_deallocate.argtypes = [ctypes.c_uint, ctypes.c_uint64, ctypes.c_uint64]
_libc.vm_deallocate.restype = ctypes.c_int
_libc.getloadavg.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_int]
_libc.getloadavg.restype = ctypes.c_int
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
_iokit.IOHIDServiceClientCopyEvent.argtypes = [
    CFTypeRef,
    ctypes.c_int64,
    ctypes.c_int32,
    ctypes.c_int64,
]
_iokit.IOHIDServiceClientCopyEvent.restype = CFTypeRef
_iokit.IOHIDEventGetFloatValue.argtypes = [CFTypeRef, ctypes.c_int32]
_iokit.IOHIDEventGetFloatValue.restype = ctypes.c_double

_iokit.IOServiceMatching.argtypes = [ctypes.c_char_p]
_iokit.IOServiceMatching.restype = ctypes.c_void_p
_iokit.IOServiceGetMatchingService.argtypes = [ctypes.c_uint, ctypes.c_void_p]
_iokit.IOServiceGetMatchingService.restype = ctypes.c_uint
_iokit.IOServiceOpen.argtypes = [
    ctypes.c_uint,
    ctypes.c_uint,
    ctypes.c_uint,
    ctypes.POINTER(ctypes.c_uint),
]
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

# --- IOReport bindings ---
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
_ior.IOReportChannelGetSubGroup.argtypes = [CFDictionaryRef]
_ior.IOReportChannelGetSubGroup.restype = CFStringRef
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


def _fourcc(s: str) -> int:
    v = 0
    for ch in s.encode("ascii"):
        v = (v << 8) | ch
    return v


class _SMCReader:
    def __init__(self) -> None:
        self._svc = _iokit.IOServiceGetMatchingService(0, _iokit.IOServiceMatching(b"AppleSMC"))
        self._conn = ctypes.c_uint(0)
        self._ok = False
        self._key_info: dict[str, tuple[str, int]] = {}
        if self._svc:
            rc = _iokit.IOServiceOpen(self._svc, _libc.mach_task_self(), 0, ctypes.byref(self._conn))
            self._ok = rc == 0

    def read_float(self, key: str) -> float | None:
        if not self._ok:
            return None
        info = self._key_info.get(key)
        inp = _SMCKeyData()
        inp.key = _fourcc(key)
        if info is None:
            out = _SMCKeyData()
            inp.data8 = 9  # kSMCGetKeyInfo
            out_sz = ctypes.c_size_t(ctypes.sizeof(out))
            r = _iokit.IOConnectCallStructMethod(
                self._conn, 2, ctypes.byref(inp), ctypes.sizeof(inp), ctypes.byref(out), ctypes.byref(out_sz)
            )
            if r != 0 or out.result != 0:
                return None
            dtype = out.keyInfo.dataType.to_bytes(4, "big").decode("ascii", errors="replace")
            info = (dtype, int(out.keyInfo.dataSize))
            self._key_info[key] = info
        dtype, dsize = info
        inp.keyInfo.dataSize = dsize
        inp.data8 = 5  # kSMCReadKey
        out2 = _SMCKeyData()
        out_sz = ctypes.c_size_t(ctypes.sizeof(out2))
        r = _iokit.IOConnectCallStructMethod(
            self._conn, 2, ctypes.byref(inp), ctypes.sizeof(inp), ctypes.byref(out2), ctypes.byref(out_sz)
        )
        if r != 0 or out2.result != 0:
            return None
        raw = bytes(out2.bytes[:dsize])
        if dtype == "flt " and len(raw) == 4:
            return float(struct.unpack("<f", raw)[0])
        if dtype == "fpe2" and len(raw) == 2:
            return ((raw[0] << 8) | raw[1]) / 4.0
        return None

    def close(self) -> None:
        if self._ok:
            _iokit.IOServiceClose(self._conn)
            self._ok = False
        if self._svc:
            _iokit.IOObjectRelease(self._svc)
            self._svc = 0


class _HIDThermalReader:
    """Reads Apple Silicon on-die PMU temperatures + battery temp via IOHIDEventSystemClient."""

    def __init__(self) -> None:
        self._client = _iokit.IOHIDEventSystemClientCreate(None)
        self._services = None
        self._die_svcs: list[CFTypeRef] = []
        self._batt_svc: CFTypeRef | None = None
        if self._client:
            page = ctypes.c_int32(0xFF00)
            usage = ctypes.c_int32(5)
            k1, k2 = _cfstr("PrimaryUsagePage"), _cfstr("PrimaryUsage")
            v1 = _cf.CFNumberCreate(None, 3, ctypes.byref(page))
            v2 = _cf.CFNumberCreate(None, 3, ctypes.byref(usage))
            keys = (CFTypeRef * 2)(k1, k2)
            vals = (CFTypeRef * 2)(v1, v2)
            kcb = ctypes.c_void_p.in_dll(_cf, "kCFTypeDictionaryKeyCallBacks")
            vcb = ctypes.c_void_p.in_dll(_cf, "kCFTypeDictionaryValueCallBacks")
            matching = _cf.CFDictionaryCreate(
                None, keys, vals, 2, ctypes.byref(kcb), ctypes.byref(vcb)
            )
            _iokit.IOHIDEventSystemClientSetMatching(self._client, matching)
            self._services = _iokit.IOHIDEventSystemClientCopyServices(self._client)
            prod_key = _cfstr("Product")
            if self._services:
                n = _cf.CFArrayGetCount(self._services)
                for i in range(n):
                    svc = _cf.CFArrayGetValueAtIndex(self._services, i)
                    name_ref = _iokit.IOHIDServiceClientCopyProperty(svc, prod_key)
                    name = _from_cfstr(name_ref)
                    if name_ref:
                        _cf.CFRelease(name_ref)
                    if name.startswith("PMU tdie"):
                        self._die_svcs.append(svc)
                    elif name == "gas gauge battery":
                        self._batt_svc = svc
            for ref in (matching, k1, k2, v1, v2, prod_key):
                _cf.CFRelease(ref)

    def read(self) -> tuple[float | None, float | None, float | None]:
        """Returns (die_temp_mean_c, die_temp_max_c, battery_temp_c)."""
        if not self._services:
            return (None, None, None)
        die_vals: list[float] = []
        for svc in self._die_svcs:
            ev = _iokit.IOHIDServiceClientCopyEvent(svc, 15, 0, 0)
            if not ev:
                continue
            val = float(_iokit.IOHIDEventGetFloatValue(ev, 15 << 16))
            _cf.CFRelease(ev)
            if 5.0 <= val <= 130.0:
                die_vals.append(val)
        batt_temp: float | None = None
        if self._batt_svc:
            ev = _iokit.IOHIDServiceClientCopyEvent(self._batt_svc, 15, 0, 0)
            if ev:
                val = float(_iokit.IOHIDEventGetFloatValue(ev, 15 << 16))
                _cf.CFRelease(ev)
                if 5.0 <= val <= 90.0:
                    batt_temp = val
        if not die_vals:
            return (None, None, batt_temp)
        return (sum(die_vals) / len(die_vals), max(die_vals), batt_temp)

    def close(self) -> None:
        self._die_svcs.clear()
        self._batt_svc = None
        if self._services:
            _cf.CFRelease(self._services)
            self._services = None
        if self._client:
            _cf.CFRelease(self._client)
            self._client = None


class _IOReportReader:
    """Reads CPU/GPU/DRAM/AMCC+DCS/ANE power (W) and GPU/CPU P-state residency via IOReport."""

    def __init__(self) -> None:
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
        for ref in (s_energy, s_gpu, s_gpu_ps, s_cpu, s_cpu_ps):
            _cf.CFRelease(ref)

        self._sub_dict = CFMutableDictionaryRef()
        self._sub = _ior.IOReportCreateSubscription(None, ch, ctypes.byref(self._sub_dict), 0, None)
        _cf.CFRelease(ch)
        self._prev_sample = None
        self._prev_t: float | None = None

    def read(self) -> dict[str, float | None]:
        now = time.perf_counter()
        cur = _ior.IOReportCreateSamples(self._sub, self._sub_dict, None)
        out: dict[str, float | None] = {
            "cpu_power_w": None,
            "gpu_power_w": None,
            "dram_power_w": None,
            "mem_ctrl_power_w": None,
            "ane_power_w": None,
            "gpu_active_pct": None,
            "gpu_pstate_weighted": None,
            "ecpu_active_pct": None,
            "pcpu_active_pct": None,
        }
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

        n = _cf.CFArrayGetCount(arr)
        for i in range(n):
            ch = _cf.CFArrayGetValueAtIndex(arr, i)
            grp = _from_cfstr(_ior.IOReportChannelGetGroup(ch))
            name = _from_cfstr(_ior.IOReportChannelGetChannelName(ch))
            fmt = _ior.IOReportChannelGetFormat(ch)
            if grp == "Energy Model":
                if name in ("CPU Energy", "GPU", "DRAM", "AMCC", "DCS", "ANE"):
                    unit = _from_cfstr(_ior.IOReportChannelGetUnitLabel(ch)).strip()
                    scale = unit_scale.get(unit, 0.0)
                    val = _ior.IOReportSimpleGetIntegerValue(ch, 0)
                    w = max(0.0, val * scale / dt)
                    if name == "CPU Energy":
                        out["cpu_power_w"] = w
                    elif name == "GPU":
                        out["gpu_power_w"] = w
                    elif name == "DRAM":
                        out["dram_power_w"] = w
                    elif name == "AMCC":
                        amcc_w = w
                    elif name == "DCS":
                        dcs_w = w
                    elif name == "ANE":
                        out["ane_power_w"] = w
            elif fmt == 2:
                if name == "GPUPH":
                    cnt = _ior.IOReportStateGetCount(ch)
                    total = 0
                    idle = 0
                    active_weighted = 0
                    active_res = 0
                    active_idx = 0
                    for j in range(cnt):
                        st_name = _from_cfstr(_ior.IOReportStateGetNameForIndex(ch, j))
                        res = _ior.IOReportStateGetResidency(ch, j)
                        total += res
                        if st_name in ("OFF", "IDLE", "DOWN"):
                            idle += res
                        else:
                            active_idx += 1
                            active_res += res
                            active_weighted += active_idx * res
                    if total > 0:
                        out["gpu_active_pct"] = (1.0 - idle / total) * 100.0
                    if active_res > 0:
                        out["gpu_pstate_weighted"] = active_weighted / active_res
                    else:
                        out["gpu_pstate_weighted"] = 0.0
                elif name.startswith("ECPU") and len(name) == 7:
                    cnt = _ior.IOReportStateGetCount(ch)
                    total = 0
                    idle = 0
                    for j in range(cnt):
                        st_name = _from_cfstr(_ior.IOReportStateGetNameForIndex(ch, j))
                        res = _ior.IOReportStateGetResidency(ch, j)
                        total += res
                        if st_name in ("OFF", "IDLE", "DOWN"):
                            idle += res
                    if total > 0:
                        ecpu_vals.append((1.0 - idle / total) * 100.0)
                elif name.startswith("PCPU") and len(name) == 7:
                    cnt = _ior.IOReportStateGetCount(ch)
                    total = 0
                    idle = 0
                    for j in range(cnt):
                        st_name = _from_cfstr(_ior.IOReportStateGetNameForIndex(ch, j))
                        res = _ior.IOReportStateGetResidency(ch, j)
                        total += res
                        if st_name in ("OFF", "IDLE", "DOWN"):
                            idle += res
                    if total > 0:
                        pcpu_vals.append((1.0 - idle / total) * 100.0)

        out["mem_ctrl_power_w"] = amcc_w + dcs_w
        if ecpu_vals:
            out["ecpu_active_pct"] = sum(ecpu_vals) / len(ecpu_vals)
        if pcpu_vals:
            out["pcpu_active_pct"] = sum(pcpu_vals) / len(pcpu_vals)

        _cf.CFRelease(delta)
        return out

    def close(self) -> None:
        if self._prev_sample:
            _cf.CFRelease(self._prev_sample)
            self._prev_sample = None
        if self._sub_dict:
            _cf.CFRelease(self._sub_dict)
            self._sub_dict = None
        if self._ch_key:
            _cf.CFRelease(self._ch_key)
            self._ch_key = None


def pid_footprint_bytes(pid: int | None = None) -> int:
    target = os.getpid() if pid is None else pid
    raw = (ctypes.c_uint64 * 48)()
    if _libc.proc_pid_rusage(target, 4, ctypes.byref(raw)) != 0:
        return 0
    return int(raw[9])


def _vm_statistics() -> _VMStatistics64:
    stats = _VMStatistics64()
    count = ctypes.c_uint(ctypes.sizeof(stats) // 4)
    rc = _libc.host_statistics64(
        _libc.mach_host_self(),
        HOST_VM_INFO64,
        ctypes.cast(ctypes.byref(stats), ctypes.POINTER(ctypes.c_int32)),
        ctypes.byref(count),
    )
    if rc != 0:
        raise OSError(f"host_statistics64 failed: {rc}")
    return stats


def _cpu_ticks() -> list[tuple[int, int, int, int]] | None:
    ncpu = ctypes.c_uint()
    info = ctypes.POINTER(ctypes.c_int32)()
    info_count = ctypes.c_uint()
    rc = _libc.host_processor_info(
        _libc.mach_host_self(),
        PROCESSOR_CPU_LOAD_INFO,
        ctypes.byref(ncpu),
        ctypes.byref(info),
        ctypes.byref(info_count),
    )
    if rc != 0 or ncpu.value == 0:
        return None
    raw = ctypes.cast(info, ctypes.POINTER(ctypes.c_uint32))
    ticks = [(raw[i * 4], raw[i * 4 + 1], raw[i * 4 + 2], raw[i * 4 + 3]) for i in range(ncpu.value)]
    _libc.vm_deallocate(
        _libc.mach_task_self(),
        ctypes.cast(info, ctypes.c_void_p).value or 0,
        info_count.value * 4,
    )
    return ticks


def _cpu_util_pct(old: list[tuple[int, int, int, int]], new: list[tuple[int, int, int, int]]) -> float:
    busy = idle = 0
    for a, b in zip(old, new):
        u = (b[0] - a[0]) & 0xFFFFFFFF
        s = (b[1] - a[1]) & 0xFFFFFFFF
        n = (b[3] - a[3]) & 0xFFFFFFFF
        g = (b[2] - a[2]) & 0xFFFFFFFF
        busy += u + s + n
        idle += g
    tot = busy + idle
    return (busy / tot * 100.0) if tot else 0.0


def _load1() -> float:
    vals = (ctypes.c_double * 3)()
    return float(vals[0]) if _libc.getloadavg(vals, 3) == 3 else 0.0


def _pressure() -> int:
    val = ctypes.c_int()
    sz = ctypes.c_size_t(ctypes.sizeof(val))
    name = ctypes.create_string_buffer(b"kern.memorystatus_vm_pressure_level")
    rc = _libc.sysctlbyname(name, ctypes.byref(val), ctypes.byref(sz), None, 0)
    return int(val.value) if rc == 0 else -1


def _swap() -> tuple[int, int]:
    usage = _SwapUsage()
    sz = ctypes.c_size_t(ctypes.sizeof(usage))
    name = ctypes.create_string_buffer(b"vm.swapusage")
    rc = _libc.sysctlbyname(name, ctypes.byref(usage), ctypes.byref(sz), None, 0)
    return (int(usage.used), int(usage.total)) if rc == 0 else (0, 0)


def thermal_warning_text() -> str:
    try:
        out = subprocess.check_output(["pmset", "-g", "therm"], text=True, timeout=2)
        return " | ".join(line.strip() for line in out.splitlines() if line.strip())
    except Exception as exc:
        return f"err: {exc}"


@dataclass
class TelemetrySample:
    t: float
    phase: str
    # Thermal & fan
    die_temp_mean_c: float | None
    die_temp_max_c: float | None
    battery_temp_c: float | None
    fan0_rpm: float | None
    fan1_rpm: float | None
    # Power (W)
    system_power_w: float | None
    cpu_power_w: float | None
    gpu_power_w: float | None
    dram_power_w: float | None
    mem_ctrl_power_w: float | None
    ane_power_w: float | None
    # Utilization
    host_cpu_pct: float | None
    ecpu_active_pct: float | None
    pcpu_active_pct: float | None
    gpu_active_pct: float | None
    gpu_pstate_weighted: float | None
    load1: float
    # Memory & VM pressure
    mem_used_gib: float
    mem_app_gib: float
    mem_wired_gib: float
    mem_compressed_gib: float
    mem_cached_gib: float
    compress_mbps: float | None
    decompress_mbps: float | None
    swapout_mbps: float | None
    swapin_mbps: float | None
    swap_used_gib: float
    swap_total_gib: float
    pressure: int
    # Agent / custom metrics
    agent_footprint_mb: float
    mlx_active_mb: float
    mlx_cache_mb: float
    agent_tok_s: float
    fg_metric: float
    note: str = ""


class SystemMonitor:
    def __init__(self, agent_pid: int | None = None) -> None:
        self._agent_pid = agent_pid
        self._smc = _SMCReader()
        self._hid = _HIDThermalReader()
        self._ior = _IOReportReader()
        self._t0 = time.perf_counter()
        self._prev_t: float | None = None
        self._prev_vm: _VMStatistics64 | None = None
        self._prev_ticks: list[tuple[int, int, int, int]] | None = None
        # Prime deltas once
        self.sample("init")
        self._t0 = time.perf_counter()

    def reset_clock(self) -> None:
        self._t0 = time.perf_counter()

    def sample(
        self,
        phase: str,
        *,
        mlx_active_mb: float = 0.0,
        mlx_cache_mb: float = 0.0,
        agent_tok_s: float = 0.0,
        fg_metric: float = 0.0,
        note: str = "",
    ) -> TelemetrySample:
        now = time.perf_counter()
        vm = _vm_statistics()
        ticks = _cpu_ticks()
        ior = self._ior.read()
        die_mean, die_max, batt_c = self._hid.read()
        fan0 = self._smc.read_float("F0Ac")
        fan1 = self._smc.read_float("F1Ac")
        pstr = self._smc.read_float("PSTR")

        host_cpu = None
        if self._prev_ticks is not None and ticks is not None and len(self._prev_ticks) == len(ticks):
            host_cpu = _cpu_util_pct(self._prev_ticks, ticks)

        comp_mbps = decomp_mbps = swapout_mbps = swapin_mbps = None
        if self._prev_vm is not None and self._prev_t is not None and (now - self._prev_t) >= 0.05:
            dt = now - self._prev_t
            comp_mbps = max(0, vm.compressions - self._prev_vm.compressions) * PAGE / 1e6 / dt
            decomp_mbps = max(0, vm.decompressions - self._prev_vm.decompressions) * PAGE / 1e6 / dt
            swapout_mbps = max(0, vm.swapouts - self._prev_vm.swapouts) * PAGE / 1e6 / dt
            swapin_mbps = max(0, vm.swapins - self._prev_vm.swapins) * PAGE / 1e6 / dt

        self._prev_t = now
        self._prev_vm = vm
        self._prev_ticks = ticks

        gib = 1024**3
        app_b = max(0, vm.internal_page_count - vm.purgeable_count) * PAGE
        wired_b = vm.wire_count * PAGE
        comp_b = vm.compressor_page_count * PAGE
        cached_b = (vm.external_page_count + vm.purgeable_count) * PAGE
        swap_used, swap_total = _swap()
        fp_mb = pid_footprint_bytes(self._agent_pid) / 1e6

        return TelemetrySample(
            t=now - self._t0,
            phase=phase,
            die_temp_mean_c=die_mean,
            die_temp_max_c=die_max,
            battery_temp_c=batt_c,
            fan0_rpm=fan0,
            fan1_rpm=fan1,
            system_power_w=pstr,
            cpu_power_w=ior["cpu_power_w"],
            gpu_power_w=ior["gpu_power_w"],
            dram_power_w=ior["dram_power_w"],
            mem_ctrl_power_w=ior["mem_ctrl_power_w"],
            ane_power_w=ior["ane_power_w"],
            host_cpu_pct=host_cpu,
            ecpu_active_pct=ior["ecpu_active_pct"],
            pcpu_active_pct=ior["pcpu_active_pct"],
            gpu_active_pct=ior["gpu_active_pct"],
            gpu_pstate_weighted=ior["gpu_pstate_weighted"],
            load1=_load1(),
            mem_used_gib=(app_b + wired_b + comp_b) / gib,
            mem_app_gib=app_b / gib,
            mem_wired_gib=wired_b / gib,
            mem_compressed_gib=comp_b / gib,
            mem_cached_gib=cached_b / gib,
            compress_mbps=comp_mbps,
            decompress_mbps=decomp_mbps,
            swapout_mbps=swapout_mbps,
            swapin_mbps=swapin_mbps,
            swap_used_gib=swap_used / gib,
            swap_total_gib=swap_total / gib,
            pressure=_pressure(),
            agent_footprint_mb=fp_mb,
            mlx_active_mb=mlx_active_mb,
            mlx_cache_mb=mlx_cache_mb,
            agent_tok_s=agent_tok_s,
            fg_metric=fg_metric,
            note=note,
        )

    def close(self) -> None:
        self._smc.close()
        self._hid.close()
        self._ior.close()


@dataclass
class SafetyLimits:
    max_pressure: int = 4              # 1=Normal, 2=Warning (desktop can sit at 2), 4=Critical -> hard abort
    max_die_temp_c: float = 94.0       # hard thermal ceiling before macOS hard-throttles
    max_swapout_mbps: float = 100.0    # sustained paging out (3 consecutive samples)
    max_swap_growth_gib: float = 1.5   # hard cap on swap growth during any experiment
    max_agent_footprint_mb: float = 6000.0  # never let agent process climb past 6.0 GB
    max_mem_used_gib: float = 23.2     # leave >=0.8 GiB headroom on 24 GiB Mac


class SafetyGuard:
    """Hard failsafe evaluated on every sample to prevent freezing or OOMing the Mac."""

    def __init__(self, limits: SafetyLimits | None = None) -> None:
        self.limits = limits or SafetyLimits()
        self._swap0_gib: float | None = None
        self._swapout_streak = 0

    def check(self, s: TelemetrySample) -> str | None:
        if self._swap0_gib is None:
            self._swap0_gib = s.swap_used_gib
        if s.pressure >= self.limits.max_pressure:
            return f"FAILSAFE: memory pressure level {s.pressure}"
        if s.die_temp_max_c is not None and s.die_temp_max_c >= self.limits.max_die_temp_c:
            return f"FAILSAFE: die temp max {s.die_temp_max_c:.1f} C >= {self.limits.max_die_temp_c} C"
        if s.swap_used_gib - self._swap0_gib >= self.limits.max_swap_growth_gib:
            return f"FAILSAFE: swap grew +{s.swap_used_gib - self._swap0_gib:.2f} GiB"
        if s.mem_used_gib >= self.limits.max_mem_used_gib:
            return f"FAILSAFE: mem_used {s.mem_used_gib:.2f} GiB >= {self.limits.max_mem_used_gib} GiB"
        if s.agent_footprint_mb >= self.limits.max_agent_footprint_mb:
            return f"FAILSAFE: agent footprint {s.agent_footprint_mb:.0f} MB >= {self.limits.max_agent_footprint_mb:.0f} MB"
        if s.swapout_mbps is not None and s.swapout_mbps >= self.limits.max_swapout_mbps:
            self._swapout_streak += 1
            if self._swapout_streak >= 3:
                return f"FAILSAFE: sustained swapout {s.swapout_mbps:.0f} MB/s"
        else:
            self._swapout_streak = 0
        return None


def write_csv(samples: list[TelemetrySample], path) -> None:
    if not samples:
        return
    keys = list(asdict(samples[0]).keys())
    lines = [",".join(keys)]
    for s in samples:
        d = asdict(s)
        lines.append(",".join("" if d[k] is None else str(d[k]) for k in keys))
    path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    mon = SystemMonitor()
    time.sleep(0.35)
    t0 = time.perf_counter()
    s = mon.sample("smoke")
    cost_ms = (time.perf_counter() - t0) * 1e3
    mon.close()
    print(f"Sample cost: {cost_ms:.2f} ms")
    for k, v in asdict(s).items():
        if isinstance(v, float):
            print(f"  {k:22s}: {v:.2f}")
        else:
            print(f"  {k:22s}: {v}")
