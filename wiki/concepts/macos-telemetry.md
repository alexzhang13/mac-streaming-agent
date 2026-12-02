---
title: macOS telemetry and hardware sensor internals
type: concept
status: draft
updated: 2026-11-29
---

# macOS Telemetry and Hardware Sensor Internals

A complete reference to **every macOS kernel, driver, firmware, and framework interface** TinyJarvis queries for resource monitoring (`experiments/study/telemetry.py`, `core/monitor/memory.py`, `profiling/Sources/MacProfiler/HostSampler.swift`) and desktop activity sensing (`core/env/native/MacObserver/`), where each number physically originates on Apple Silicon, how raw values are decoded, and what permissions or sandboxing constraints apply.

## Architectural Overview: From Silicon to User Space

```
+-----------------------------------------------------------------------------+
|  USER SPACE (TinyJarvis: Python ctypes + compiled Swift helpers, NO sudo)    |
+-----------------------------------------------------------------------------+
  |              |                  |                   |                 |
  v              v                  v                   v                 v
libIOReport   IOKit AppleSMC     IOKit IOHID       XNU Mach/BSD     AppKit / CG /
(private)     (user client)      (private HID)     (public POSIX)   SCK / Vision
  |              |                  |                   |                 |
  v              v                  v                   v                 v
+-----------------------------------------------------------------------------+
|  XNU KERNEL & IOKIT DRIVERS                                                 |
|  ApplePMGR / AGXAccelerator   AppleSMC driver   AppleHID sensors  Mach VM / |
|  (IOReport energy & P-states) (FourCC mailbox)  (Usage 0xFF00:5)  Scheduler |
+-----------------------------------------------------------------------------+
  |              |                  |
  v              v                  v
+-----------------------------------------------------------------------------+
|  APPLE SILICON HARDWARE / FIRMWARE (M4 Pro SoC & Logic Board)               |
|  SoC PMU energy accumulators  Embedded SMC      14 on-die thermal  Unified  |
|  & DVFS P-state counters      coprocessor       diodes + battery   RAM/Swap |
|                               (fans, PSTR rail) thermistor                  |
+-----------------------------------------------------------------------------+
```

All hardware telemetry reads in `experiments/study/telemetry.py` execute **without `sudo` or root** and take roughly **2–45 ms** per full multi-subsystem snapshot (checked 2026-11-29 on Apple M4 Pro, macOS 26.5.2).

---

## Physical Sensor vs. Software Counter Summary

Not every telemetry signal comes from an analog sensor on the motherboard—some are **explicit physical sensors**, some are **hardware digital counters/models**, and some are **pure kernel software accounting**:

| Telemetry Metric | API Used | Explicit Physical Sensor? | What Physically Measures It on M4 Pro MacBook Pro |
| --- | --- | :---: | --- |
| **Fan Speed (`F0Ac`, `F1Ac`)** | `AppleSMC` | **Yes** | **Hall-effect tachometer sensor** inside each of the 2 brushless DC blower motors (4-pin `JE500` connector → `FAN_0_TACH` pulses → SMC frequency counter) |
| **Whole-Mac Power (`PSTR`)** | `AppleSMC` | **Yes** | **Precision milliohm shunt resistors (`*_ISNS`) + INA current-sense amplifiers + charger `AMON`/`BMON`** (Renesas charger IC) + rail voltage sense → PMU/SMC **EADC** → \(P = V \times I\) |
| **Die Temp (`PMU tdie1..14`)** | `IOHID` (`0xFF00:5`) | **Yes** | **On-die silicon thermal diodes** distributed across the SoC/PMU mesh, read via 3 Apple PMICs (`spmi-abbeyL1`, `spmi-abbeyF1`, `spmi-abbeyF2` on `nub-spmi0..2` verified in `IODeviceTree`) |
| **Battery Temp (`gas gauge battery`)** | `IOHID` (`0xFF00:5`) | **Yes** | **NTC thermistors** bonded to the 3-series Li-ion cells, read by the **Texas Instruments `bq40z651`** gas-gauge IC's ADC (verified in `ioreg`) |
| **Battery %, Voltage, Current, TTE** | `IOKit.ps` (`IOPSCopyPowerSourcesInfo`) | **Yes** | **TI `bq40z651` coulomb counter** (precision battery sense resistor) + per-cell voltage ADCs inside the battery pack |
| **SoC Block Power (`CPU`, `GPU`, `DRAM`, `AMCC`, `DCS`, `ANE`)** | `libIOReport` (`Energy Model`) | **No (Model)** | **On-chip analytical energy model** inside `ApplePMGR`/`CLPC` firmware: integrates estimated mJ from digital block activity, DVFS voltage/frequency states, and calibrated capacitance tables (not per-block shunt resistors) |
| **GPU / CPU Active % & P-States** | `libIOReport` (`GPU/CPU Stats`) | **Digital HW counter** | **Hardware DVFS state-residency registers** in `ApplePMGR` / `AGXAccelerator` counting clock ticks in each P-state |
| **RAM Used / Swap / Compression / CPU Ticks / `ri_phys_footprint`** | Mach `host_statistics64`, `sysctl`, `libproc` | **No (OS Kernel)** | Pure **XNU kernel software accounting** (Mach VM page queues, compressor pool, ledger counters, hardware scheduler timer interrupts) |
| **User Idle Time, Frontmost App, Screen Pixels** | `CGEventSource`, `NSWorkspace`, `ScreenCaptureKit` | **Input / Display** | HID keyboard/trackpad event timestamps, WindowServer composited framebuffer (GPU/Display engine), no thermal/power sensor |

---

## Privilege, Sandbox, and Portability Matrix

| Subsystem | Library / Framework | API Status | Needs `sudo`? | Works in App Sandbox? | TCC Prompt? | Where Used in Repo |
| --- | --- | --- | :---: | :---: | :---: | --- |
| **1. `IOReport` (Watts & P-states)** | `/usr/lib/libIOReport.dylib` | Private Apple dylib | No | **No** (unsandboxed local binary only) | No | `experiments/study/telemetry.py` |
| **2. `AppleSMC` (Fans & Total Power)** | `IOKit.framework` (`AppleSMC`) | Undocumented IOKit user client | No (reads only; writes need root) | **No** | No | `experiments/study/telemetry.py` |
| **3. `IOHID` (Die & Battery Temps)** | `IOKit.framework` (`IOHIDEventSystemClient`) | Private IOKit HID API | No | **No** | No | `experiments/study/telemetry.py` |
| **4. Mach VM & CPU & `sysctl`** | `/usr/lib/libSystem.B.dylib` | **Public Darwin / XNU** | No | Yes | No | `telemetry.py`, `HostSampler.swift` |
| **5. Process Footprint (`libproc`/`task_info`)** | `/usr/lib/libproc.dylib`, `Mach` | **Public Darwin** | No (own PID & same-UID PIDs) | Own PID yes; other PIDs no | No | `core/monitor/memory.py`, `telemetry.py`, `HostSampler.swift`, `MacObserver` |
| **6. Battery & Public Thermal** | `IOKit.ps`, `Foundation` | **Public Apple SDK** | No | Yes | No | `HostSampler.swift` |
| **7. Desktop Window / AX / Vision OCR** | `AppKit`, `CoreGraphics`, `ApplicationServices`, `ScreenCaptureKit`, `Vision` | **Public Apple SDK** | No | Yes (with entitlements) | **Yes**: Screen Recording (titles + capture), Accessibility (AX tree) | `core/env/native/MacObserver/` |

> **Why `powermetrics` needs `sudo` when our code does not:** `powermetrics` reads the same `IOReport` channels underneath, but it also requests privileged kernel tracepoints, per-process interrupt/coalition sampling, and global task inspection across all UIDs. Querying `IOReport`, `AppleSMC` (read-only), and `IOHID` directly from an unsandboxed user process bypasses `sudo` completely. (Same technique used by open-source Apple Silicon monitors such as `macmon` and `asitop`.)

---

## 1. Per-Subsystem Power & DVFS P-States (`libIOReport.dylib`)

**Code:** `_IOReportReader` in `experiments/study/telemetry.py` (lines 410–570).

### Where the data comes from — **important physical distinction**
**`IOReport` `"Energy Model"` is NOT a set of physical wattmeters or sense resistors per SoC block.** As the group name literally says, it is an **on-chip analytical energy model** maintained by Apple Silicon's power-management firmware (`ApplePMGR` / `CLPC` / `PMP`) and GPU driver (`AGXAccelerator`). It integrates estimated energy per block (at ~1 mJ quantization) from **digital activity / utilization counters, active DVFS voltage & frequency (P-state) residency, and silicon capacitance/power tables**—not direct analog current sensing.
- **Evidence:** Apple's `powermetrics(1)` man page explicitly cautions that per-block power numbers are *"estimated and may be inaccurate"*; power side-channel research on Apple M1/M2 (*Uncovering Software-Based Power Side-Channel Attacks on Apple M1/M2 Systems*, arXiv:2306.16391) confirmed via TVLA tests that `IOReport` `Energy Model` channels exhibit no data-dependent physical power leakage (unlike physical SMC board sensors).
- **DVFS P-State Residency (`GPU Stats`, `CPU Stats`):** Measured directly by **digital hardware state-residency counters** inside `ApplePMGR` / DVFS clock controllers—exact cycle/tick counts spent in each voltage/frequency operating point (not analog sensors).

### How we query and decode it
1. **Subscribe to three channel groups:**
   - `IOReportCopyChannelsInGroup("Energy Model", NULL, 0, 0, 0)` — cumulative energy counters.
   - `IOReportCopyChannelsInGroup("GPU Stats", "GPU Performance States", 0, 0, 0)` — GPU P-state residency histogram.
   - `IOReportCopyChannelsInGroup("CPU Stats", "CPU Core Performance States", 0, 0, 0)` — per-core E-core and P-core residency histograms.
2. **Merge & subscribe:** `IOReportMergeChannels(...)` combines them into one dictionary, then `IOReportCreateSubscription(...)` opens a reusable subscription handle.
3. **Sample & take a delta:** Calling `IOReportCreateSamples(...)` at \(t_0\) and \(t_1\) (minimum \(\Delta t \ge 40\text{ ms}\)) and passing both to `IOReportCreateSamplesDelta(prev, cur, NULL)` yields a `CFArray` under key `"IOReportChannels"` containing only the increments over \(\Delta t\).
4. **Decode energy channels (`Energy Model`):**
   - For each channel (`CPU Energy`, `GPU`, `DRAM`, `AMCC`, `DCS`, `ANE`), we read the raw 64-bit integer with `IOReportSimpleGetIntegerValue(ch, 0)` and its unit label via `IOReportChannelGetUnitLabel(ch)` (`nJ`, `uJ`, `mJ`, or `J`), then compute average power in Watts:
     \[
       P\text{ (W)} = \frac{\Delta E \times \text{unit\_scale}}{\Delta t}
     \]
   - **What `AMCC` and `DCS` mean:** `AMCC` is the **Apple Memory Cache Controller** (system-level cache and memory fabric) and `DCS` is the **DRAM Command Scheduler** (memory channels). We sum `AMCC + DCS` into `mem_ctrl_power_w`. Paired with `DRAM` (`dram_power_w`), this directly exposes unified memory bandwidth saturation (`~14 W` during unthrottled 4-bit LLM decode, nearly equal to the GPU's `14.25 W`!).
5. **Decode state residency channels (`IOReportChannelGetFormat(ch) == 2`):**
   - **`GPUPH`** (GPU performance histogram): iterates `0 .. IOReportStateGetCount(ch) - 1`, reading each state's name (`IOReportStateGetNameForIndex`) and residency ticks (`IOReportStateGetResidency`). States named `OFF`, `IDLE`, or `DOWN` count as idle; the remaining 15 states are active P-states indexed \(1 \dots 15\):
     \[
       \text{gpu\_active\_pct} = \left(1 - \frac{R_{\text{idle}}}{R_{\text{total}}}\right) \times 100, \qquad
       \text{gpu\_pstate\_weighted} = \frac{\sum_{k=1}^{15} k \cdot R_k}{\sum_{k=1}^{15} R_k}
     \]
   - **`ECPU000..030` and `PCPU000..040`, `PCPU100..140`**: per-core active residency (`1 - idle/total`), averaged separately across Efficiency cores and Performance cores. Unlike `host_processor_info`, these labels explicitly distinguish E-cores from P-cores without guessing core ordering.

---

## 2. Board-Level Power & Physical Fan RPM (`AppleSMC` via IOKit)

**Code:** `_SMCReader` in `experiments/study/telemetry.py` (lines 232–333).

### Where the data comes from (physical sensors on the logic board)
On Apple Silicon, the **System Management Controller (SMC)** (`smc@C600000` / `iop-smc-nub` in `IODeviceTree`) is an embedded RTKit ARM coprocessor integrated on the SoC (replacing the discrete microcontroller on Intel Macs). Unlike `IOReport`'s modeled per-block Watts, the SMC keys we read **are backed by explicit physical sensors on the MacBook Pro logic board and cooling fans**:
- **Cooling Fans (`F0Ac`, `F1Ac`) — Physical Hall-Effect Tachometer:** The M4 Pro MacBook Pro has **two brushless DC blower fans** (left and right). Per MacBook Pro Apple Silicon logic-board schematics (4-pin fan connector `JE500`: `5 V` power `PP5V_S2_HOLD`, `5 V` PWM drive `FAN_0_PWM_5V` from SMC through level-shifter `UE500`, Ground, and **`FAN_0_TACH`**), each fan motor contains an internal **Hall-effect rotor-position sensor** that outputs square-wave tachometer pulses on every revolution. Those pulses route directly to `SMC_FAN_0_TACH` / `SMC_FAN_1_TACH` on the SoC, where SMC firmware measures pulse frequency to report exact RPM.
- **Total System Power (`PSTR`) — Physical Shunt Resistors + Current-Sense Amplifiers + EADC:** On MacBook Pro logic boards (confirmed in M3/M4 Pro schematics and iFixit teardowns), main power rails use **precision low-ohm shunt resistors** (`*_ISNS`) paired with **INA current-sense amplifiers** (`INA_*_IOUT`) plus the battery charger IC's analog current monitors (**`AMON`** for AC/DC-in adapter current and **`BMON`** for battery pack current on the Renesas `RAA489901A5` charger). These analog voltage drops and rail voltages (`VD0R`, `VP0R`, `PBUS`) feed the PMU/SMC **EADC (External/Energy Analog-to-Digital Converter)**, and SMC firmware computes whole-board power \(P = V \times I\) in Watts as `PSTR` (**Power System Total Rail**). That is why `PSTR` captures the entire laptop (SoC + display backlight + SSD + RAM + VRM conversion losses) and is a true physical measurement.

### How we query and decode it
1. Open the IOKit service: `IOServiceGetMatchingService(0, IOServiceMatching("AppleSMC"))` → `IOServiceOpen(svc, mach_task_self(), 0, &conn)`.
2. Send an 80-byte `_SMCKeyData` struct through `IOConnectCallStructMethod(conn, selector=2, ...)` (`kSMCHandleYPCEvent`):
   - **Step 1 (cached once per key):** `data8 = 9` (`kSMCGetKeyInfo`) returns the key's 4-byte `dataType` and `dataSize`.
   - **Step 2 (every sample):** `data8 = 5` (`kSMCReadKey`) returns the raw sensor bytes in `out.bytes[:dataSize]`.
3. **Decode types:**
   - `"flt "` (4 bytes): little-endian IEEE 754 `float32` (`struct.unpack("<f", raw)[0]`) — standard on Apple Silicon.
   - `"fpe2"` (2 bytes): big-endian unsigned 14.2 fixed-point (`((b0 << 8) | b1) / 4.0`) — fallback for legacy fan keys.
4. **Keys read on this M4 Pro:**
   - **`F0Ac`, `F1Ac`:** Actual speed (RPM) of the left and right cooling fans (`~1,350` RPM quiet floor up to `~5,777` RPM peak; MacBook Air has no fans and returns `None`).
   - **`PSTR`:** **Power System Total Rail** (Watts) — whole-laptop power draw including SoC, display backlight, SSD, unified memory, and VRMs. That is why `PSTR` (~54 W under decode, ~14 W idle) is consistently higher than the sum of `IOReport` SoC rails (~30 W under decode).

---

## 3. On-Die SoC & Battery Temperatures (`IOHIDEventSystemClient`)

**Code:** `_HIDThermalReader` in `experiments/study/telemetry.py` (lines 336–408).

### Where the data comes from (physical thermal sensors verified on this M4 Pro)
Apple Silicon exposes hardware temperature sensors through IOKit's HID event system (`PrimaryUsagePage = 0xFF00`, `PrimaryUsage = 5`). Inspecting `ioreg` and `IODeviceTree` directly on this M4 Pro (2026-11-29) reveals **77 total HID temperature services** backed by three distinct physical sensor families:
1. **`PMU tdie1`–`PMU tdie14` (42 services = 3 × 14) — On-Die Thermal Diodes read by 3 Apple PMICs:**
   - `IODeviceTree` on this M4 Pro shows **three physical Apple PMIC chips** wired over MIPI SPMI buses (`nub-spmi0` → `spmi-abbeyL1` leader PMIC, `nub-spmi1` → `spmi-abbeyF1` follower 1, `nub-spmi2` → `spmi-abbeyF2` follower 2).
   - Each PMIC exposes an identical set of 25 `AppleARMPMUTempSensor` child nodes under `AppleSMCKeysEndpoint` (75 total): `PMU tdie1..14` (14 on-die silicon **thermal diodes** distributed across the PMU/SoC die regions; SMC keys `TP1b`–`TPel`), `PMU tdev1..8` (8 external board **NTC thermistor** channels wired via `*_THMSNS` nets to the PMIC ADC — reading `-9201 °C` sentinel where unpopulated/unmapped on this HID path), and `PMU tcal` (fixed `~51.8 °C` internal **ADC calibration reference**, NOT a real temperature—never include it in averages).
   - Note: `PMU tdie*` sensors track regional SoC/PMU die temperatures and lag sub-second bursts by ~1–4 seconds; Apple does not publish exact die-coordinate maps for each `tdie` index.
2. **`gas gauge battery` (6 services) — Physical NTC Thermistors inside the Battery Pack:**
   - `ioreg -r -c AppleSmartBattery` on this M4 Pro identifies the battery management controller as a **Texas Instruments `bq40z651`** smart battery fuel-gauge IC managing 3 Li-ion cells in series (`72.6 Wh`).
   - Physical **NTC thermistors** bonded directly to the Li-ion battery cells feed the `bq40z651`'s internal ADC; the BMS reports cell temperature over SMBus/I2C to the SMC, which exposes it both in `AppleSmartBattery` (`Temperature` in centidegrees) and via `IOHID` (`gas gauge battery`).
3. **`NAND CH0 temp` (1 service) — SSD Flash Controller Die Sensor:**
   - Internal temperature sensor on the Apple/Kioxia NAND flash storage controller (reads ~32 °C at idle on this machine; not currently pulled into `telemetry.py`).

### How we query and decode it
1. Create a client via `IOHIDEventSystemClientCreate(NULL)`.
2. Filter services with `IOHIDEventSystemClientSetMatching(client, {"PrimaryUsagePage": 0xFF00, "PrimaryUsage": 5})` and enumerate them via `IOHIDEventSystemClientCopyServices(client)`.
3. Inspect each service's `"Product"` property (`IOHIDServiceClientCopyProperty`):
   - On this M4 Pro, **14 on-die sensors** match `"PMU tdie*"` (`PMU tdie1` through `PMU tdie14`), plus `"gas gauge battery"` for the battery pack.
4. On each sample, call `IOHIDServiceClientCopyEvent(svc, 15, 0, 0)` (event type `15` = `kIOHIDEventTypeTemperature`) and extract Celsius via `IOHIDEventGetFloatValue(ev, 15 << 16)` (`kIOHIDEventFieldTemperatureLevel`).
5. Sanity-clamp (`5–130 °C` for die, `5–90 °C` for battery) and aggregate `die_temp_mean_c` and `die_temp_max_c`.

### Why this replaces `ProcessInfo.thermalState` and `pmset -g therm`
Apple's public thermal APIs (`ProcessInfo.thermalState` and `pmset -g therm`) only change when macOS engages coarse OS-level thermal mitigation states (`Nominal`, `Fair`, `Serious`, `Critical`). In Experiment 5 ([Comprehensive adaptive LLM study](../experiments/m4-pro-adaptive-llm-study.md)), `pmset -g therm` stayed at `"No thermal warning"` even at **80.7 °C peak die temp, 93.7 W, and 3,554 RPM fans**. `IOHID` gives real-time silicon temperature ~30–60 seconds earlier.

---

## 4. XNU Mach Virtual Memory, Swap, Pressure & CPU (`libSystem.B.dylib`)

**Code:** `experiments/study/telemetry.py` (lines 580–650, 740–795) and `profiling/Sources/MacProfiler/HostSampler.swift`.

### Where the data comes from
Public Mach kernel traps and BSD `sysctl` MIBs inside XNU—the exact same counters `vm_stat`, `sysctl`, and Activity Monitor read. On Apple Silicon, `SC_PAGE_SIZE` is **16,384 bytes (16 KiB)** (not 4 KiB as on x86).

### Signals and exact formulas
1. **`host_statistics64(mach_host_self(), HOST_VM_INFO64, ...)` (`vm_statistics64_data_t`):**
   - **Activity Monitor Memory Breakdown** (verified against Activity Monitor; differs from `top`, which folds file cache into "used"):
     - `App Memory` = `(internal_page_count - purgeable_count) * PAGE` (anonymous app heap/stack/Metal)
     - `Wired Memory` = `wire_count * PAGE` (kernel + unpageable GPU/driver allocations)
     - `Compressed` = `compressor_page_count * PAGE` (RAM currently occupied by the WKdm/LZ4 VM compressor pool)
     - **`Memory Used`** = `App + Wired + Compressed`
     - `Cached Files` = `(external_page_count + purgeable_count) * PAGE` (reclaimable file-backed cache, *not* counted in `Memory Used`)
   - **VM Compression & Swap Rates (our primary early memory-pressure signal):**
     - `compressions`, `decompressions`, `swapouts`, `swapins`, `pageins`, `pageouts` are monotonic page counters since boot.
     - Dividing deltas by \(\Delta t\) (for \(\Delta t \ge 50\text{ ms}\)) yields real-time `compress_mbps` and `swapout_mbps`. In our probes, `compress_mbps` spiked to **509–4,600 MB/s** while the OS pressure flag stayed `Normal`.
2. **`sysctlbyname("vm.swapusage")` (`struct xsw_usage`):**
   - Returns exact swap file `used` and `total` bytes on disk.
   - **Gotcha:** Do *not* use `vm_statistics64.swapped_count * PAGE` for swap file size—it read ~43 GB when the actual swap file was ~13 GB (`wiki/design/resource-monitoring.md`).
3. **`sysctlbyname("kern.memorystatus_vm_pressure_level")` (`int32`):**
   - Maps to `<dispatch/source.h>` flags: `1` = Normal, `2` = Warning, `4` = Urgent/Critical (used as our hard failsafe threshold; `8` = XNU extra critical). Useful as a last-resort guard, too late for smooth preemption.
4. **`host_processor_info(mach_host_self(), PROCESSOR_CPU_LOAD_INFO, ...)` & `getloadavg()`:**
   - Per-logical-core monotonic ticks (`user`, `system`, `idle`, `nice`) diffed across samples; caller **must** call `vm_deallocate` on the returned kernel-allocated buffer to prevent VM leaks.
   - `getloadavg` returns 1-, 5-, and 15-minute runnable-thread averages.

---

## 5. Per-Process Physical Footprint & Accounting (`libproc` & Mach `task_info`)

**Code:** `core/monitor/memory.py`, `pid_footprint_bytes()` in `experiments/study/telemetry.py`, `WindowInspector.currentFootprintBytes()` in `MacObserver`, and `HostSampler.swift`.

### Why we read `ri_phys_footprint` instead of POSIX RSS (`ru_maxrss`)
On Apple Silicon's unified memory architecture, MLX allocates model weights, KV caches, and buffer caches via Metal/IOSurface objects. Standard POSIX `RSS` often **omits** wired Metal GPU buffers and compressed anonymous pages. Activity Monitor's **Memory** column uses XNU's **physical footprint ledger** (`ri_phys_footprint` / `phys_footprint`), which accurately charges:
\[
  \text{phys\_footprint} = \text{anonymous RAM} + \text{IOKit / Metal GPU allocations} + \text{compressed pages} - \text{purgeable / shared}.
\]
- **Python (`core/monitor/memory.py`, `telemetry.py`):** Calls `proc_pid_rusage(pid, RUSAGE_INFO_V4, &buf)` from `/usr/lib/libproc.dylib` (or `libSystem.B.dylib`) and reads 64-bit word index `9` (`ri_phys_footprint`).
- **Swift (`MacObserver`, `MacProfiler`):** Calls `task_info(mach_task_self(), TASK_VM_INFO, ...)` and reads `info.phys_footprint`.
- **Process names (`HostSampler.swift`):** Kernel `p_comm` truncates executable names to 16 bytes (`MAXCOMLEN`), so Python scripts appear as `Python`. `HostSampler.swift` resolves full command lines via `sysctl(KERN_PROCARGS2)` and working directories via `proc_pidinfo(..., PROC_PIDVNODEPATHINFO)`.

---

## 6. Power Source & Battery (`IOKit.ps` & `Foundation`)

**Code:** `profiling/Sources/MacProfiler/HostSampler.swift`.

### Physical sensor behind battery telemetry
Verified via `ioreg -r -c AppleSmartBattery` on this M4 Pro (2026-11-29): inside the battery pack sits a dedicated **Texas Instruments `bq40z651`** smart battery gas-gauge / BMS IC managing 3 Li-ion cells in series.
- **State of Charge (%) & Instant Current:** Measured by an integrated **coulomb counter** (continuously integrating voltage drop across a precision low-ohm battery-pack sense resistor over time) combined with per-cell voltage ADCs (`AppleRawBatteryVoltage = 12885 mV` observed live) and impedance-track modeling.
- **Time to Empty & Low Power Mode:** `IOPSCopyPowerSourcesInfo()` + `IOPSCopyPowerSourcesList()` read the `bq40z651` telemetry relayed through SMC (`Current Capacity / Max Capacity`, AC vs. battery, charging state, `Time to Empty`). `ProcessInfo.processInfo.isLowPowerModeEnabled` is a pure OS software preference flag (no physical sensor).

---

## 7. Desktop & Screen Observation Telemetry (`MacObserver`)

**Code:** `core/env/native/MacObserver/Sources/MacObserver/` (`WindowInspector.swift`, `AXExtractor.swift`, `VisionOCR.swift`).

- **Zero-permission context:** `NSWorkspace.shared.frontmostApplication` (active app name, bundle ID, PID) and `CGEventSource.secondsSinceLastEventType(.combinedSessionState, anyInput)` (user idle seconds).
- **Screen Recording TCC (`CGPreflightScreenCaptureAccess`):** Required for window titles (`kCGWindowName` in `CGWindowListCopyWindowInfo`) and single-window pixel capture via `ScreenCaptureKit` (`SCShareableContent` + `SCScreenshotManager.captureImage`), which feeds 64-bit `dHash` and on-device Apple `Vision` (`VNRecognizeTextRequest`) on the Neural Engine.
- **Accessibility TCC (`AXIsProcessTrusted`):** Optional; when granted, enables bounded BFS traversal of `AXUIElement` trees to extract structured UI text without waking Vision OCR.

---

## Known Gotchas & Caveats

1. **Private API stability (`IOReport`, `AppleSMC`, `IOHID`):** These three interfaces are undocumented by Apple. While stable across Apple Silicon M1–M4 (macOS 12–26), channel or sensor names can vary by SoC generation (e.g., number of `PMU tdie*` sensors, `ECPU`/`PCPU` cluster counts, or fanless MacBook Airs lacking `F0Ac`/`F1Ac`). Always treat `None` returns gracefully and never assume a fixed sensor count.
2. **Mac App Store & Sandboxing:** Because `IOReport`, `AppleSMC`, and `IOHID` are blocked inside the macOS App Sandbox, TinyJarvis is distributed as an **unsandboxed local app / Developer ID binary** (not Mac App Store). If a sandboxed build were ever needed, only Sections 4–7 (Mach VM, `sysctl`, `task_info`, `IOKit.ps`, and public desktop frameworks) would remain available.
3. **Cold vs. steady-state sample cost:** The first `SystemMonitor.sample()` call primes delta baselines (`IOReport`, `host_statistics64`, `host_processor_info`), and reading 14 HID thermal sensors adds ~2–40 ms depending on HID daemon wake state. In the adaptive controller (`300 ms` loop), keeping a persistent `SystemMonitor` instance amortizes initialization and keeps total monitoring overhead negligible (`< 1%` of one efficiency core).
4. **CFRelease discipline:** All CoreFoundation objects returned by `IOReport` and `IOHID` (`CFString`, `CFDictionary`, `CFArray`, `IOHIDEvent`) follow the CoreFoundation Create/Copy rule and **must** be explicitly released via `CFRelease` (as implemented in `telemetry.py`) to avoid silent memory leaks in a long-running daemon.

## Related

- [Resource monitoring](../design/resource-monitoring.md)
- [Adaptive compute](../design/adaptive-compute.md)
- [Pressure response](../design/pressure-response.md)
- [Comprehensive adaptive LLM study on M4 Pro](../experiments/m4-pro-adaptive-llm-study.md)
- [Activity sensing](../design/activity-sensing.md)
- `experiments/study/telemetry.py`
