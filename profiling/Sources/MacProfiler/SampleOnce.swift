import Foundation

enum SampleOnce {
    static func run() {
        var sampler = HostSampler()
        let machine = MachineInfo.current()
        print("machine: \(machine.model)")
        print("memory: \(Format.bytes(machine.memoryBytes))")
        print("cores: \(machine.coreCount) (perf \(machine.performanceCores), eff \(machine.efficiencyCores))")
        print("os: \(machine.osVersion)")
        print("page: \(machine.pageSize)")
        print("interval: 0.4s")
        _ = sampler.sample()
        Thread.sleep(forTimeInterval: 0.4)
        let reading = sampler.sample()
        print("")
        print("cpu_total: \(pct(reading.cpuTotal))")
        print("cpu_performance: \(pct(reading.cpuPerformance))")
        print("cpu_efficiency: \(pct(reading.cpuEfficiency))")
        print("cpu_split: \(reading.splitCores)")
        let bars = reading.cores.map { String(format: "%d:%.0f", $0.id, $0.utilization * 100) }
        print("cpu_cores: \(bars.joined(separator: " "))")
        print("pressure_sysctl: \(reading.pressureLevel.map(String.init) ?? "nil") \(reading.pressureName)")
        print("load: \(reading.load1.map { String(format: "%.2f", $0) } ?? "nil") \(reading.load5.map { String(format: "%.2f", $0) } ?? "nil") \(reading.load15.map { String(format: "%.2f", $0) } ?? "nil")")
        print("memory_used: \(Format.bytes(reading.usedBytes)) of \(Format.bytes(machine.memoryBytes))")
        print("app: \(Format.bytes(reading.appBytes))")
        print("cached: \(Format.bytes(reading.cachedBytes))")
        print("free: \(Format.bytes(reading.freeBytes))")
        print("inactive: \(Format.bytes(reading.inactiveBytes))")
        print("wired: \(Format.bytes(reading.wiredBytes))")
        print("compressor: \(Format.bytes(reading.compressorBytes))")
        let busy = reading.busy.map { "\($0.name) \(Format.percent($0.fractionOfOneCore)) \(Format.bytes($0.footprintBytes))" }
        print("busy: \(busy.joined(separator: " | "))")
        let largest = reading.largest.map { "\($0.name) \(Format.bytes($0.footprintBytes))" }
        print("largest: \(largest.joined(separator: " | "))")
        print("swap_file: \(Format.bytes(reading.swapFileUsed)) of \(Format.bytes(reading.swapFileTotal))")
        print("compress_rate: \(rate(reading.compressionBytesPerSecond))")
        print("decompress_rate: \(rate(reading.decompressionBytesPerSecond))")
        print("swapin_rate: \(rate(reading.swapInBytesPerSecond))")
        print("swapout_rate: \(rate(reading.swapOutBytesPerSecond))")
        print("pagein_rate: \(rate(reading.pageInBytesPerSecond))")
        print("pageout_rate: \(rate(reading.pageOutBytesPerSecond))")
        print("footprint: \(reading.footprintBytes.map { Format.bytes($0) } ?? "nil")")
        print("thermal: \(Format.thermal(reading.thermal))")
        print("low_power: \(reading.lowPower)")
        print("power_source: \(reading.powerSource)")
        print("battery_percent: \(reading.batteryPercent.map { String(format: "%.1f", $0) } ?? "nil")")
        print("battery_state: \(reading.batteryState)")
        print("battery_minutes_remaining: \(reading.batteryMinutesRemaining.map(String.init) ?? "nil")")
        print("self: \(describeProcess(getpid()))")
        let apps = reading.apps.map { "\($0.name) \(Format.bytes($0.footprintBytes)) \(Format.percent($0.fractionOfOneCore))" }
        print("apps: \(apps.joined(separator: " | "))")
        print("frontmost: \(reading.frontmostName) (\(reading.frontmostBundleID))")
        print("idle_s: \(String(format: "%.2f", reading.idleSeconds))")
        if let error = reading.error {
            print("host_error: \(error)")
        }

        print("")
        print("compiling Metal shaders")
        let gpu = GPUEngine()
        do {
            try gpu.prepare()
            print("gpu: \(gpu.deviceName)")
            print("counters:")
            print(gpu.counterSummary)
            let sem = DispatchSemaphore(value: 0)
            var probe: GPUProbeReading?
            gpu.submitProbe { reading in
                probe = reading
                sem.signal()
            }
            _ = sem.wait(timeout: .now() + 8)
            if let probe {
                print(String(format: "gpu_wait_s: %.6f", probe.schedule))
                print(String(format: "gpu_run_s: %.6f", probe.execute))
                print(String(format: "gpu_submit: %.6f", probe.submitted))
                print(String(format: "gpu_start: %.6f", probe.gpuStart))
                print(String(format: "gpu_end: %.6f", probe.gpuEnd))
            } else {
                print("gpu_probe: no timestamps")
            }
            let measured = DispatchSemaphore(value: 0)
            var bandwidth = ""
            gpu.measureBandwidthOnce(megabytes: 128) { result in
                switch result {
                case .success(let reading):
                    bandwidth = String(
                        format: "bandwidth_128mb: %.3f GB/s over %.3f ms (read+write)",
                        reading.bytesPerSecond / 1e9,
                        reading.execute * 1e3
                    )
                case .failure(let error):
                    bandwidth = "bandwidth_128mb: \(error.localizedDescription)"
                }
                measured.signal()
            }
            _ = measured.wait(timeout: .now() + 8)
            print(bandwidth.isEmpty ? "bandwidth_128mb: timed out" : bandwidth)
        } catch {
            print("gpu_error: \(error.localizedDescription)")
        }
    }

    private static func pct(_ value: Double?) -> String {
        guard let value else { return "nil" }
        return String(format: "%.1f%%", value * 100)
    }

    private static func rate(_ value: Double?) -> String {
        guard let value else { return "nil" }
        return Format.rate(value)
    }
}
