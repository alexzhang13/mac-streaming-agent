import AppKit
import CoreGraphics
import Darwin
import Foundation
import IOKit.ps

struct MachineInfo {
    var model: String
    var memoryBytes: UInt64
    var coreCount: Int
    var performanceCores: Int
    var efficiencyCores: Int
    var osVersion: String
    var pageSize: UInt64

    static func current() -> MachineInfo {
        let performance = Int(sysctlInt32("hw.perflevel0.logicalcpu") ?? 0)
        let efficiency = Int(sysctlInt32("hw.perflevel1.logicalcpu") ?? 0)
        let cores = Int(sysctlInt32("hw.ncpu") ?? 0)
        return MachineInfo(
            model: sysctlString("machdep.cpu.brand_string") ?? sysctlString("hw.model") ?? "Mac",
            memoryBytes: sysctlUInt64("hw.memsize") ?? 0,
            coreCount: cores > 0 ? cores : performance + efficiency,
            performanceCores: performance,
            efficiencyCores: efficiency,
            osVersion: ProcessInfo.processInfo.operatingSystemVersionString,
            pageSize: UInt64(vm_kernel_page_size)
        )
    }

    var summary: String {
        let memory = Format.bytes(memoryBytes)
        let cores: String
        if performanceCores > 0, efficiencyCores > 0 {
            cores = "\(coreCount) cores (\(performanceCores)P + \(efficiencyCores)E)"
        } else {
            cores = "\(coreCount) cores"
        }
        return "\(model) · \(memory) · \(cores)"
    }
}

struct CoreSample: Identifiable {
    var id: Int
    var utilization: Double
    var performance: Bool
}

struct BusyProcess: Identifiable {
    var id: Int32
    /// Share of a single core. 1.0 is one core fully busy.
    var fractionOfOneCore: Double
    /// Activity Monitor's Memory column: `ri_phys_footprint`.
    var footprintBytes: UInt64
    var name: String
}

struct AppUse: Identifiable {
    var name: String
    var footprintBytes: UInt64
    var fractionOfOneCore: Double
    var id: String { name }
}

struct HostReading {
    var load1: Double?
    var load5: Double?
    var load15: Double?
    var busy: [BusyProcess] = []
    var cpuTotal: Double?
    var cpuPerformance: Double?
    var cpuEfficiency: Double?
    var cores: [CoreSample] = []
    var performanceCount: Int = 0
    var efficiencyCount: Int = 0
    var splitCores: Bool = false

    var pressureLevel: Int32?
    var pressureName: String
    var freeBytes: UInt64 = 0
    var inactiveBytes: UInt64 = 0
    var wiredBytes: UInt64 = 0
    var compressorBytes: UInt64 = 0
    /// Anonymous pages minus purgeable. Activity Monitor's App Memory.
    var appBytes: UInt64 = 0
    /// File-backed pages plus purgeable. Activity Monitor's Cached Files.
    var cachedBytes: UInt64 = 0
    /// App + wired + compressed. Activity Monitor's Memory Used.
    var usedBytes: UInt64 = 0
    var largest: [BusyProcess] = []
    var apps: [AppUse] = []
    var batteryPercent: Double?
    var batteryState: String = "Unknown"
    /// Positive while the percentage is falling. Percent of full charge per hour.
    var batteryDrainPerHour: Double?
    var batteryWindowSeconds: TimeInterval?
    /// macOS's own time-to-empty, in minutes, when it has one.
    var batteryMinutesRemaining: Int?
    var swapFileUsed: UInt64 = 0
    var swapFileTotal: UInt64 = 0
    var compressionBytesPerSecond: Double?
    var decompressionBytesPerSecond: Double?
    var swapInBytesPerSecond: Double?
    var swapOutBytesPerSecond: Double?
    var pageInBytesPerSecond: Double?
    var pageOutBytesPerSecond: Double?

    var footprintBytes: UInt64?
    var thermal: ProcessInfo.ThermalState = .nominal
    var lowPower: Bool = false
    var powerSource: String = "Unknown"
    var frontmostName: String = "None"
    var frontmostBundleID: String = ""
    var idleSeconds: Double = 0
    var error: String?
}

/// Polls the signals that are a system-wide snapshot: CPU ticks, VM counters,
/// pressure level, thermal state, power, frontmost app, and idle time.
/// GPU timing is not in here. It has to be measured with a command buffer.
struct HostSampler {
    private var previousTicks: [CPUTicks]?
    private var previousVM: VMCounters?
    private var previousTime: TimeInterval?
    private var previousProcessCPU: [Int32: UInt64] = [:]
    private var batteryHistory: [BatteryMark] = []
    private let performanceCores: Int
    private let efficiencyCores: Int

    init() {
        let machine = MachineInfo.current()
        performanceCores = machine.performanceCores
        efficiencyCores = machine.efficiencyCores
    }

    mutating func sample() -> HostReading {
        var reading = HostReading(pressureName: "Unknown")
        let now = ProcessInfo.processInfo.systemUptime
        let page = Double(vm_kernel_page_size)
        var errors: [String] = []

        if let ticks = readCPUTicks() {
            if let previous = previousTicks, previous.count == ticks.count {
                let cores = zip(previous, ticks).enumerated().map { index, pair -> CoreSample in
                    let util = utilization(from: pair.0, to: pair.1)
                    return CoreSample(id: index, utilization: util, performance: false)
                }
                let split = performanceCores + efficiencyCores == cores.count
                    && performanceCores > 0
                    && efficiencyCores > 0
                let labeled: [CoreSample] = cores.enumerated().map { index, core in
                    CoreSample(
                        id: core.id,
                        utilization: core.utilization,
                        performance: split && index < performanceCores
                    )
                }
                reading.cores = labeled
                reading.performanceCount = split ? performanceCores : 0
                reading.efficiencyCount = split ? efficiencyCores : 0
                reading.splitCores = split
                reading.cpuTotal = average(labeled.map(\.utilization))
                if split {
                    reading.cpuPerformance = average(labeled.prefix(performanceCores).map(\.utilization))
                    reading.cpuEfficiency = average(labeled.suffix(efficiencyCores).map(\.utilization))
                }
            }
            previousTicks = ticks
        } else {
            errors.append("host_processor_info failed")
        }

        if let vm = readVMStatistics() {
            reading.freeBytes = UInt64(Double(vm.freeCount) * page)
            reading.inactiveBytes = UInt64(Double(vm.inactiveCount) * page)
            reading.wiredBytes = UInt64(Double(vm.wiredCount) * page)
            reading.compressorBytes = UInt64(Double(vm.compressorPages) * page)
            let appPages = vm.internalCount > vm.purgeableCount ? vm.internalCount - vm.purgeableCount : 0
            reading.appBytes = UInt64(Double(appPages) * page)
            reading.cachedBytes = UInt64(Double(vm.externalCount &+ vm.purgeableCount) * page)
            reading.usedBytes = reading.appBytes &+ reading.wiredBytes &+ reading.compressorBytes
            if let previous = previousVM, let previousTime, now > previousTime {
                let dt = now - previousTime
                func rate(_ new: UInt64, _ old: UInt64) -> Double {
                    Double(new &- old) * page / dt
                }
                reading.compressionBytesPerSecond = rate(vm.compressions, previous.compressions)
                reading.decompressionBytesPerSecond = rate(vm.decompressions, previous.decompressions)
                reading.swapInBytesPerSecond = rate(vm.swapins, previous.swapins)
                reading.swapOutBytesPerSecond = rate(vm.swapouts, previous.swapouts)
                reading.pageInBytesPerSecond = rate(vm.pageins, previous.pageins)
                reading.pageOutBytesPerSecond = rate(vm.pageouts, previous.pageouts)
            }
            previousVM = vm
        } else {
            errors.append("host_statistics64 failed")
        }
        let earlier = previousTime
        previousTime = now
        if let swap = readSwapUsage() {
            reading.swapFileUsed = swap.used
            reading.swapFileTotal = swap.total
        } else {
            errors.append("could not read vm.swapusage")
        }

        if let level = sysctlInt32("kern.memorystatus_vm_pressure_level") {
            reading.pressureLevel = level
            reading.pressureName = pressureName(level)
        } else {
            errors.append("could not read kern.memorystatus_vm_pressure_level")
        }

        if let loads = readLoadAverages() {
            reading.load1 = loads.0
            reading.load5 = loads.1
            reading.load15 = loads.2
        }
        let processes = busyProcesses(since: earlier, now: now, previousCPU: &previousProcessCPU)
        reading.busy = processes.busy
        reading.largest = processes.largest
        reading.apps = processes.apps
        reading.footprintBytes = physicalFootprint()
        reading.thermal = ProcessInfo.processInfo.thermalState
        reading.lowPower = ProcessInfo.processInfo.isLowPowerModeEnabled
        let battery = noteBattery(at: now)
        reading.batteryPercent = battery.percent
        reading.batteryState = battery.state
        reading.batteryDrainPerHour = battery.drainPerHour
        reading.batteryWindowSeconds = battery.windowSeconds
        reading.batteryMinutesRemaining = battery.minutesRemaining
        reading.powerSource = battery.summary
        if let app = NSWorkspace.shared.frontmostApplication {
            reading.frontmostName = app.localizedName ?? "Unnamed app"
            reading.frontmostBundleID = app.bundleIdentifier ?? ""
        }
        reading.idleSeconds = secondsSinceUserInput()
        reading.error = errors.isEmpty ? nil : errors.joined(separator: " · ")
        return reading
    }

    private mutating func noteBattery(at now: TimeInterval) -> BatteryInstant {
        var instant = readBattery()
        guard let percent = instant.percent else { return instant }
        if let last = batteryHistory.last,
           now - last.time < 15,
           last.percent == percent,
           last.discharging == instant.discharging {
            // The percentage is coarse, so a quiet stretch should stay one mark.
        } else {
            batteryHistory.append(BatteryMark(time: now, percent: percent, discharging: instant.discharging))
        }
        batteryHistory.removeAll { now - $0.time > 20 * 60 }
        let comparable = batteryHistory.filter { $0.discharging == instant.discharging && now - $0.time >= 45 }
        if let earlier = comparable.first {
            let dt = now - earlier.time
            instant.windowSeconds = dt
            instant.drainPerHour = (earlier.percent - percent) / (dt / 3600)
        }
        return instant
    }
}

private struct BatteryMark {
    var time: TimeInterval
    var percent: Double
    var discharging: Bool
}

private struct CPUTicks {
    var user: UInt32
    var system: UInt32
    var idle: UInt32
    var nice: UInt32
}

private struct VMCounters {
    var freeCount: UInt64
    var inactiveCount: UInt64
    var wiredCount: UInt64
    var compressorPages: UInt64
    var purgeableCount: UInt64
    var externalCount: UInt64
    var internalCount: UInt64
    var compressions: UInt64
    var decompressions: UInt64
    var swapins: UInt64
    var swapouts: UInt64
    var pageins: UInt64
    var pageouts: UInt64
}

/// `kern.memorystatus_vm_pressure_level` uses the same bit values as
/// `DISPATCH_MEMORYPRESSURE_*` in `<dispatch/source.h>`: 1 normal, 2 warning,
/// 4 critical. XNU also has a separate urgent level at 4 and critical at 8.
/// The names below follow the dispatch header. A value of 8 is shown as critical.
private func pressureName(_ level: Int32) -> String {
    switch level {
    case 1: return "Normal"
    case 2: return "Warning"
    case 4: return "Urgent"
    case 8: return "Critical"
    default: return "Level \(level)"
    }
}

private func utilization(from old: CPUTicks, to new: CPUTicks) -> Double {
    let busy = delta(new.user, old.user) + delta(new.system, old.system) + delta(new.nice, old.nice)
    let total = busy + delta(new.idle, old.idle)
    guard total > 0 else { return 0 }
    return Double(busy) / Double(total)
}

private func delta(_ new: UInt32, _ old: UInt32) -> UInt64 {
    UInt64(new &- old)
}

private func average(_ values: [Double]) -> Double? {
    guard !values.isEmpty else { return nil }
    return values.reduce(0, +) / Double(values.count)
}

private func readCPUTicks() -> [CPUTicks]? {
    var cpuCount: natural_t = 0
    var info: processor_info_array_t?
    var infoCount: mach_msg_type_number_t = 0
    let result = host_processor_info(
        mach_host_self(),
        PROCESSOR_CPU_LOAD_INFO,
        &cpuCount,
        &info,
        &infoCount
    )
    guard result == KERN_SUCCESS, let info, cpuCount > 0 else { return nil }
    defer {
        let bytes = vm_size_t(infoCount) * vm_size_t(MemoryLayout<integer_t>.stride)
        vm_deallocate(mach_task_self_, vm_address_t(UInt(bitPattern: info)), bytes)
    }

    // cpu_ticks is unsigned. Read it as UInt32 so a tick count past 2^31 stays positive.
    let states = 4
    guard Int(infoCount) >= Int(cpuCount) * states else { return nil }
    let raw = UnsafeRawPointer(info).bindMemory(to: UInt32.self, capacity: Int(infoCount))
    var ticks: [CPUTicks] = []
    ticks.reserveCapacity(Int(cpuCount))
    for index in 0..<Int(cpuCount) {
        let base = index * states
        ticks.append(CPUTicks(
            user: raw[base],
            system: raw[base + 1],
            idle: raw[base + 2],
            nice: raw[base + 3]
        ))
    }
    return ticks
}

private func readVMStatistics() -> VMCounters? {
    var stats = vm_statistics64()
    var count = mach_msg_type_number_t(MemoryLayout<vm_statistics64_data_t>.size / MemoryLayout<integer_t>.size)
    let result = withUnsafeMutablePointer(to: &stats) { pointer -> kern_return_t in
        pointer.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { ints in
            host_statistics64(mach_host_self(), HOST_VM_INFO64, ints, &count)
        }
    }
    guard result == KERN_SUCCESS else { return nil }
    return VMCounters(
        freeCount: UInt64(stats.free_count),
        inactiveCount: UInt64(stats.inactive_count),
        wiredCount: UInt64(stats.wire_count),
        compressorPages: UInt64(stats.compressor_page_count),
        purgeableCount: UInt64(stats.purgeable_count),
        externalCount: UInt64(stats.external_page_count),
        internalCount: UInt64(stats.internal_page_count),
        compressions: stats.compressions,
        decompressions: stats.decompressions,
        swapins: stats.swapins,
        swapouts: stats.swapouts,
        pageins: stats.pageins,
        pageouts: stats.pageouts
    )
}

private struct SwapUsage {
    var used: UInt64
    var total: UInt64
}

private func readSwapUsage() -> SwapUsage? {
    var usage = xsw_usage()
    var size = MemoryLayout<xsw_usage>.size
    guard sysctlbyname("vm.swapusage", &usage, &size, nil, 0) == 0 else { return nil }
    return SwapUsage(used: usage.xsu_used, total: usage.xsu_total)
}

private func readLoadAverages() -> (Double, Double, Double)? {
    var values = [Double](repeating: 0, count: 3)
    guard getloadavg(&values, 3) == 3 else { return nil }
    return (values[0], values[1], values[2])
}

private struct ProcessSnapshot {
    var pid: Int32
    var fraction: Double
    var footprint: UInt64
    var path: String
}

private func busyProcesses(
    since previousTime: TimeInterval?,
    now: TimeInterval,
    previousCPU: inout [Int32: UInt64]
) -> (busy: [BusyProcess], largest: [BusyProcess], apps: [AppUse]) {
    let empty: (busy: [BusyProcess], largest: [BusyProcess], apps: [AppUse]) = ([], [], [])
    let byteCount = proc_listallpids(nil, 0)
    guard byteCount > 0 else { return empty }
    let capacity = Int(byteCount) / MemoryLayout<pid_t>.size + 16
    var pids = [pid_t](repeating: 0, count: capacity)
    let written = proc_listallpids(&pids, Int32(pids.count * MemoryLayout<pid_t>.size))
    let count = max(0, Int(written) / MemoryLayout<pid_t>.size)
    var current: [Int32: UInt64] = [:]
    current.reserveCapacity(count)
    var snapshots: [ProcessSnapshot] = []
    snapshots.reserveCapacity(count)
    let dt = previousTime.map { now - $0 } ?? 0
    for pid in pids.prefix(count) where pid > 0 {
        var info = proc_taskinfo()
        let size = Int32(MemoryLayout<proc_taskinfo>.size)
        let got = withUnsafeMutablePointer(to: &info) { pointer in
            proc_pidinfo(pid, PROC_PIDTASKINFO, 0, pointer, size)
        }
        guard got == size else { continue }
        let ticks = info.pti_total_user &+ info.pti_total_system
        current[pid] = ticks
        var fraction = 0.0
        if dt > 0, let before = previousCPU[pid], ticks >= before {
            fraction = cpuSeconds(ticks &- before) / dt
        }
        let footprint = footprintBytes(pid)
        if fraction >= 0.08 || footprint >= 16 * 1024 * 1024 {
            snapshots.append(ProcessSnapshot(
                pid: pid,
                fraction: fraction,
                footprint: footprint,
                path: executablePath(pid)
            ))
        }
    }
    previousCPU = current

    let cpuRanked = Array(snapshots.sorted { $0.fraction > $1.fraction }.prefix(6)).filter { $0.fraction >= 0.08 }
    let memoryRanked = Array(snapshots.sorted { $0.footprint > $1.footprint }.prefix(6)).filter { $0.footprint >= 64 * 1024 * 1024 }
    return (named(cpuRanked), named(memoryRanked), grouped(snapshots))
}

private func named(_ snapshots: [ProcessSnapshot]) -> [BusyProcess] {
    snapshots.map { snapshot in
        BusyProcess(
            id: snapshot.pid,
            fractionOfOneCore: snapshot.fraction,
            footprintBytes: snapshot.footprint,
            name: label(pid: snapshot.pid, path: snapshot.path).name
        )
    }
}

private func grouped(_ snapshots: [ProcessSnapshot]) -> [AppUse] {
    var totals: [String: (UInt64, Double)] = [:]
    for snapshot in snapshots {
        let group = label(pid: snapshot.pid, path: snapshot.path).group
        let current = totals[group] ?? (0, 0)
        totals[group] = (current.0 &+ snapshot.footprint, current.1 + snapshot.fraction)
    }
    return totals
        .map { AppUse(name: $0.key, footprintBytes: $0.value.0, fractionOfOneCore: $0.value.1) }
        .sorted { $0.footprintBytes > $1.footprintBytes }
        .prefix(6)
        .map { $0 }
}

private func footprintBytes(_ pid: pid_t) -> UInt64 {
    var info = rusage_info_v4()
    let result = withUnsafeMutablePointer(to: &info) { pointer -> Int32 in
        pointer.withMemoryRebound(to: rusage_info_t?.self, capacity: 1) { rebound in
            proc_pid_rusage(pid, RUSAGE_INFO_V4, rebound)
        }
    }
    guard result == 0 else { return 0 }
    return info.ri_phys_footprint
}

private func cpuSeconds(_ ticks: UInt64) -> Double {
    var scale = mach_timebase_info_data_t()
    mach_timebase_info(&scale)
    guard scale.denom != 0 else { return 0 }
    return Double(ticks) * Double(scale.numer) / Double(scale.denom) / 1_000_000_000
}

func describeProcess(_ pid: pid_t) -> String {
    label(pid: pid, path: executablePath(pid)).name
}

private func executablePath(_ pid: pid_t) -> String {
    var path = [CChar](repeating: 0, count: Int(MAXPATHLEN))
    let length = proc_pidpath(pid, &path, UInt32(path.count))
    return length > 0 ? String(cString: path) : ""
}

private struct ProcessLabel {
    var name: String
    var group: String
}

/// The kernel's process name is the executable filename, kept in 16 characters.
/// A `python script.py` process is therefore "Python". The script, and whether
/// it belongs to this repo, is recovered from the command line and the working
/// directory. This repo's interpreter processes are shown as McJarvis. This
/// profiler's binary is shown as Mac Profiler.
private func label(pid: pid_t, path: String) -> ProcessLabel {
    let base = URL(fileURLWithPath: path).lastPathComponent
    if base == "MacProfiler" {
        return ProcessLabel(name: "Mac Profiler", group: "Mac Profiler")
    }
    if isInterpreter(base) || path.contains("mac-streaming-agent") {
        let arguments = commandArguments(pid)
        let directory = workingDirectory(pid) ?? ""
        let script = arguments.dropFirst().first { !$0.hasPrefix("-") }
        let scriptName = script.map { URL(fileURLWithPath: $0).lastPathComponent } ?? ""
        let belongsHere = [path, directory, script ?? ""].contains { $0.contains("mac-streaming-agent") }
        if belongsHere {
            let name = scriptName.isEmpty ? "McJarvis" : "McJarvis · \(scriptName)"
            return ProcessLabel(name: name, group: "McJarvis")
        }
        if !scriptName.isEmpty {
            return ProcessLabel(name: scriptName, group: scriptName)
        }
    }
    if let app = outermostApp(path) {
        let row = base.isEmpty ? app : base
        return ProcessLabel(name: row, group: app)
    }
    if base.isEmpty {
        return ProcessLabel(name: "pid \(pid)", group: "pid \(pid)")
    }
    return ProcessLabel(name: base, group: base)
}

private func isInterpreter(_ base: String) -> Bool {
    let name = base.lowercased()
    return name == "python" || name == "python3" || name.hasPrefix("python3.") || name == "uv"
}

private func outermostApp(_ path: String) -> String? {
    guard let marker = path.range(of: ".app/") else { return nil }
    let name = URL(fileURLWithPath: String(path[..<marker.lowerBound])).lastPathComponent
    return name.isEmpty ? nil : name
}

private func workingDirectory(_ pid: pid_t) -> String? {
    var info = proc_vnodepathinfo()
    let size = Int32(MemoryLayout<proc_vnodepathinfo>.size)
    let got = withUnsafeMutablePointer(to: &info) { pointer in
        proc_pidinfo(pid, PROC_PIDVNODEPATHINFO, 0, pointer, size)
    }
    guard got == size else { return nil }
    return withUnsafePointer(to: &info.pvi_cdir.vip_path) { pointer in
        pointer.withMemoryRebound(to: CChar.self, capacity: Int(MAXPATHLEN)) { chars in
            let text = String(cString: chars)
            return text.isEmpty ? nil : text
        }
    }
}

private func commandArguments(_ pid: pid_t) -> [String] {
    var mib: [Int32] = [CTL_KERN, KERN_PROCARGS2, pid]
    var size = 0
    let count = u_int(mib.count)
    guard mib.withUnsafeMutableBufferPointer({ sysctl($0.baseAddress, count, nil, &size, nil, 0) }) == 0,
          size > MemoryLayout<Int32>.size else {
        return []
    }
    var buffer = [UInt8](repeating: 0, count: size)
    let wrote = buffer.withUnsafeMutableBytes { raw -> Int32 in
        mib.withUnsafeMutableBufferPointer { query in
            sysctl(query.baseAddress, count, raw.baseAddress, &size, nil, 0)
        }
    }
    guard wrote == 0, size > MemoryLayout<Int32>.size else { return [] }
    let argc = Int(Int32(bitPattern: UInt32(buffer[0]) | (UInt32(buffer[1]) << 8) | (UInt32(buffer[2]) << 16) | (UInt32(buffer[3]) << 24)))
    guard argc > 0, argc < 64 else { return [] }
    var offset = MemoryLayout<Int32>.size
    while offset < size, buffer[offset] != 0 { offset += 1 }
    while offset < size, buffer[offset] == 0 { offset += 1 }
    var arguments: [String] = []
    for _ in 0..<argc {
        guard offset < size else { break }
        let start = offset
        while offset < size, buffer[offset] != 0 { offset += 1 }
        if start < offset, let text = String(bytes: buffer[start..<offset], encoding: .utf8), !text.isEmpty {
            arguments.append(text)
        }
        offset += 1
    }
    return arguments
}

private func physicalFootprint() -> UInt64? {
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
    let result = withUnsafeMutablePointer(to: &info) { pointer -> kern_return_t in
        pointer.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { ints in
            task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), ints, &count)
        }
    }
    guard result == KERN_SUCCESS else { return nil }
    return info.phys_footprint
}

private func secondsSinceUserInput() -> Double {
    // The smallest of these is the most recent input. kCGAnyInputEventType is
    // not a real CGEventType case, so Swift will not construct it.
    let types: [CGEventType] = [
        .mouseMoved, .leftMouseDragged, .rightMouseDragged,
        .leftMouseDown, .rightMouseDown, .otherMouseDown,
        .keyDown, .scrollWheel, .flagsChanged,
    ]
    return types
        .map { CGEventSource.secondsSinceLastEventType(.hidSystemState, eventType: $0) }
        .min() ?? 0
}

private struct BatteryInstant {
    var percent: Double?
    var state: String
    var discharging: Bool
    var minutesRemaining: Int?
    var drainPerHour: Double?
    var windowSeconds: TimeInterval?
    var summary: String
}

private func readBattery() -> BatteryInstant {
    guard let snapshot = IOPSCopyPowerSourcesInfo()?.takeRetainedValue(),
          let list = IOPSCopyPowerSourcesList(snapshot)?.takeRetainedValue() as? [CFTypeRef] else {
        return BatteryInstant(percent: nil, state: "Unknown", discharging: false, minutesRemaining: nil, drainPerHour: nil, windowSeconds: nil, summary: "Unknown")
    }
    for item in list {
        guard let description = IOPSGetPowerSourceDescription(snapshot, item)?.takeUnretainedValue() as? [String: Any],
              let current = integer(description[kIOPSCurrentCapacityKey as String]),
              let max = integer(description[kIOPSMaxCapacityKey as String]), max > 0 else {
            continue
        }
        let percent = Double(current) / Double(max) * 100
        let source = description[kIOPSPowerSourceStateKey as String] as? String ?? ""
        let charging = bool(description[kIOPSIsChargingKey as String])
        let onBattery = source == (kIOPSBatteryPowerValue as String)
        let state = charging ? "Charging" : (onBattery ? "Discharging" : "On power")
        let remaining = integer(description[kIOPSTimeToEmptyKey as String])
        let minutes = remaining.flatMap { $0 > 0 ? $0 : nil }
        let rounded = Int(percent.rounded())
        return BatteryInstant(
            percent: percent,
            state: state,
            discharging: onBattery && !charging,
            minutesRemaining: minutes,
            drainPerHour: nil,
            windowSeconds: nil,
            summary: "\(state) \(rounded)%"
        )
    }
    return BatteryInstant(percent: nil, state: "On power", discharging: false, minutesRemaining: nil, drainPerHour: nil, windowSeconds: nil, summary: "On power")
}

private func integer(_ value: Any?) -> Int? {
    if let value = value as? Int { return value }
    if let value = value as? NSNumber { return value.intValue }
    return nil
}

private func bool(_ value: Any?) -> Bool {
    if let value = value as? Bool { return value }
    if let value = value as? NSNumber { return value.boolValue }
    return false
}

private func sysctlInt32(_ name: String) -> Int32? {
    var value: Int32 = 0
    var size = MemoryLayout<Int32>.size
    guard sysctlbyname(name, &value, &size, nil, 0) == 0 else { return nil }
    return value
}

private func sysctlUInt64(_ name: String) -> UInt64? {
    var value: UInt64 = 0
    var size = MemoryLayout<UInt64>.size
    guard sysctlbyname(name, &value, &size, nil, 0) == 0 else { return nil }
    return value
}

private func sysctlString(_ name: String) -> String? {
    var size = 0
    guard sysctlbyname(name, nil, &size, nil, 0) == 0, size > 1 else { return nil }
    var buffer = [CChar](repeating: 0, count: size)
    guard sysctlbyname(name, &buffer, &size, nil, 0) == 0 else { return nil }
    return String(cString: buffer)
}
