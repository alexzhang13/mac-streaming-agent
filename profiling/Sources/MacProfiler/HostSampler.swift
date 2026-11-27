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

struct HostReading {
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

        reading.footprintBytes = physicalFootprint()
        reading.thermal = ProcessInfo.processInfo.thermalState
        reading.lowPower = ProcessInfo.processInfo.isLowPowerModeEnabled
        reading.powerSource = powerSourceDescription()
        if let app = NSWorkspace.shared.frontmostApplication {
            reading.frontmostName = app.localizedName ?? "Unnamed app"
            reading.frontmostBundleID = app.bundleIdentifier ?? ""
        }
        reading.idleSeconds = secondsSinceUserInput()
        reading.error = errors.isEmpty ? nil : errors.joined(separator: " · ")
        return reading
    }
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

private func powerSourceDescription() -> String {
    guard let snapshot = IOPSCopyPowerSourcesInfo()?.takeRetainedValue() else {
        return "Unknown"
    }
    guard let list = IOPSCopyPowerSourcesList(snapshot)?.takeRetainedValue() as? [CFTypeRef], !list.isEmpty else {
        return "AC"
    }
    var parts: [String] = []
    for item in list {
        guard let description = IOPSGetPowerSourceDescription(snapshot, item)?.takeUnretainedValue() as? [String: Any] else {
            continue
        }
        let state = description[kIOPSPowerSourceStateKey as String] as? String ?? "Power"
        if let current = description[kIOPSCurrentCapacityKey as String] as? Int,
           let max = description[kIOPSMaxCapacityKey as String] as? Int, max > 0 {
            parts.append("\(state) \(current * 100 / max)%")
        } else {
            parts.append(state)
        }
    }
    return parts.isEmpty ? "Unknown" : parts.joined(separator: ", ")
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
