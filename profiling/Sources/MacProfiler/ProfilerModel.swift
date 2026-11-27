import AppKit
import Foundation
import Observation

@MainActor
@Observable
final class ProfilerModel {
    let machine = MachineInfo.current()

    private(set) var reading = HostReading(pressureName: "…")
    private(set) var dispatchEventName = "no change yet"
    private(set) var dispatchEventAt: Date?
    private(set) var gpuSchedule: Double?
    private(set) var gpuExecute: Double?
    private(set) var gpuSampleAge = "no sample yet"
    private(set) var bandwidthBytesPerSecond: Double?
    private(set) var bandwidthNote = "Not measured"
    private(set) var counterSummary = "Checking Metal counters…"
    private(set) var deviceName = "GPU"
    private(set) var gpuReady = false
    private(set) var gpuStatus = "Compiling shaders…"

    var probeEnabled = true
    var cpuThreads = 2
    var cpuDuty = 0.5
    var cpuQoS: CPUQoS = .background
    private(set) var cpuRunning = false

    var memoryGB = 2.0
    private(set) var memoryHolding = false
    private(set) var memoryStatus = "Off"
    private(set) var churning = false
    private(set) var churnStatus = "Off"

    var computeLevel = 3
    private(set) var computeRunning = false
    var bandwidthMB = 128
    private(set) var bandwidthRunning = false
    private(set) var bandwidthMeasuring = false

    private(set) var cpuHistory: [Double] = []
    private(set) var pressureHistory: [Double] = []
    private(set) var compressionHistory: [Double] = []
    private(set) var gpuWaitHistory: [Double] = []
    private(set) var bandwidthHistory: [Double] = []

    private var sampler = HostSampler()
    private let gpu = GPUEngine()
    private var timer: Timer?
    private var memorySource: DispatchSourceMemoryPressure?
    private var started = false
    private var probeInFlight = false
    private var probeSubmittedAt: Date?
    private var gpuSampledAt: Date?
    private var cpuBurn: CPUBurn?
    private var memoryHold: MemoryHold?
    private var memoryChurn: MemoryChurn?
    private var bandwidthSmooth: Double?

    var maxMemoryGB: Double {
        let physical = Double(machine.memoryBytes) / 1_073_741_824
        return max(1, min(8, (physical - 10).rounded(.down)))
    }

    var anyLoad: Bool {
        cpuRunning || memoryHolding || churning || computeRunning || bandwidthRunning
    }

    var loadSummary: String {
        var parts: [String] = []
        if cpuRunning { parts.append("CPU") }
        if memoryHolding { parts.append("memory held") }
        if churning { parts.append("memory churn") }
        if computeRunning { parts.append("GPU compute") }
        if bandwidthRunning { parts.append("GPU copy") }
        return parts.isEmpty ? "No extra load" : parts.joined(separator: " · ")
    }

    func start() {
        guard !started else { return }
        started = true
        installMemoryPressure()
        installNotifications()
        tick()
        let timer = Timer(timeInterval: 0.5, repeats: true) { [weak self] _ in
            MainActor.assumeIsolated {
                self?.tick()
            }
        }
        RunLoop.main.add(timer, forMode: .common)
        self.timer = timer
        let engine = gpu
        Thread.detachNewThread { [weak self] in
            do {
                try engine.prepare()
                let name = engine.deviceName
                let counters = engine.counterSummary
                DispatchQueue.main.async {
                    MainActor.assumeIsolated {
                        guard let self else { return }
                        self.gpuReady = true
                        self.deviceName = name
                        self.counterSummary = counters
                        self.gpuStatus = name
                    }
                }
            } catch {
                let message = error.localizedDescription
                DispatchQueue.main.async {
                    MainActor.assumeIsolated {
                        self?.gpuStatus = message
                    }
                }
            }
        }
    }

    func stopAll() {
        stopCPU()
        stopHold()
        stopChurn()
        stopCompute()
        stopBandwidth()
    }

    func setCPUDuty(_ value: Double) {
        cpuDuty = value
        cpuBurn?.setDuty(value)
    }

    func setCPUThreads(_ value: Int) {
        let clamped = min(max(value, 1), max(machine.coreCount, 1))
        guard clamped != cpuThreads else { return }
        cpuThreads = clamped
        if cpuRunning { startCPU() }
    }

    func setCPUQoS(_ value: CPUQoS) {
        guard value != cpuQoS else { return }
        cpuQoS = value
        if cpuRunning { startCPU() }
    }

    func startCPU() {
        cpuBurn?.stop()
        let burn = CPUBurn(threads: cpuThreads, duty: cpuDuty, qos: cpuQoS.klass)
        cpuBurn = burn
        cpuRunning = true
        burn.start()
    }

    func stopCPU() {
        cpuBurn?.stop()
        cpuBurn = nil
        cpuRunning = false
    }

    func toggleCPU() {
        if cpuRunning { stopCPU() } else { startCPU() }
    }

    func toggleHold() {
        if memoryHolding { stopHold() } else { beginHold() }
    }

    func beginHold() {
        stopHold()
        let hold = MemoryHold()
        memoryHold = hold
        memoryHolding = true
        memoryStatus = "Allocating…"
        let bytes = Int(memoryGB * 1_073_741_824)
        Thread.detachNewThread { [weak self] in
            let result = hold.hold(bytes: bytes)
            DispatchQueue.main.async {
                MainActor.assumeIsolated {
                    guard let self, self.memoryHold === hold else { return }
                    switch result {
                    case .holding:
                        self.memoryStatus = "Holding \(Format.bytes(Double(bytes)))"
                    case .cancelled:
                        self.memoryHolding = false
                        self.memoryStatus = "Released"
                    case .failed:
                        self.memoryHolding = false
                        self.memoryStatus = "vm_allocate failed"
                    }
                }
            }
        }
    }

    func stopHold() {
        memoryHold?.stop()
        memoryHold = nil
        memoryHolding = false
        if memoryStatus == "Allocating…" || memoryStatus.hasPrefix("Holding") {
            memoryStatus = "Released"
        }
    }

    func toggleChurn() {
        if churning { stopChurn() } else { beginChurn() }
    }

    func beginChurn() {
        stopChurn()
        let churn = MemoryChurn()
        memoryChurn = churn
        churning = true
        churnStatus = "Churning \(Format.bytes(memoryGB * 1_073_741_824))"
        let bytes = Int(memoryGB * 1_073_741_824)
        Thread.detachNewThread { [weak self] in
            churn.run(bytes: bytes)
            DispatchQueue.main.async {
                MainActor.assumeIsolated {
                    guard let self, self.memoryChurn === churn else { return }
                    self.churning = false
                    self.churnStatus = "Off"
                }
            }
        }
    }

    func stopChurn() {
        memoryChurn?.stop()
        memoryChurn = nil
        churning = false
        churnStatus = "Off"
    }

    func setComputeLevel(_ level: Int) {
        computeLevel = min(max(level, 1), 8)
        gpu.setComputeIntensity(computeLevel)
    }

    func toggleCompute() {
        if computeRunning { stopCompute() } else { startCompute() }
    }

    func startCompute() {
        guard gpuReady else { return }
        gpu.setComputeIntensity(computeLevel)
        gpu.startCompute()
        computeRunning = true
    }

    func stopCompute() {
        gpu.stopCompute()
        computeRunning = false
    }

    func toggleBandwidth() {
        if bandwidthRunning { stopBandwidth() } else { startBandwidth() }
    }

    func startBandwidth() {
        guard gpuReady, !bandwidthMeasuring else { return }
        bandwidthSmooth = nil
        bandwidthNote = "Sustained \(bandwidthMB) MB copy"
        bandwidthRunning = true
        gpu.startBandwidth(megabytes: bandwidthMB) { [weak self] reading in
            DispatchQueue.main.async {
                MainActor.assumeIsolated {
                    guard let self, self.bandwidthRunning else { return }
                    if let smooth = self.bandwidthSmooth {
                        self.bandwidthSmooth = smooth * 0.7 + reading.bytesPerSecond * 0.3
                    } else {
                        self.bandwidthSmooth = reading.bytesPerSecond
                    }
                    self.bandwidthBytesPerSecond = self.bandwidthSmooth
                    self.append(self.bandwidthSmooth, to: &self.bandwidthHistory)
                }
            }
        }
    }

    func stopBandwidth() {
        gpu.stopBandwidth()
        bandwidthRunning = false
        if bandwidthNote.hasPrefix("Sustained") {
            bandwidthNote = "Stopped"
        }
    }

    func measureBandwidthOnce() {
        guard gpuReady, !bandwidthRunning, !bandwidthMeasuring else { return }
        bandwidthMeasuring = true
        bandwidthNote = "Measuring \(bandwidthMB) MB…"
        let megabytes = bandwidthMB
        gpu.measureBandwidthOnce(megabytes: megabytes) { [weak self] result in
            DispatchQueue.main.async {
                MainActor.assumeIsolated {
                    guard let self else { return }
                    self.bandwidthMeasuring = false
                    switch result {
                    case .success(let reading):
                        self.bandwidthBytesPerSecond = reading.bytesPerSecond
                        self.bandwidthNote = "One \(megabytes) MB copy"
                        self.append(reading.bytesPerSecond, to: &self.bandwidthHistory)
                    case .failure(let error):
                        self.bandwidthNote = error.localizedDescription
                    }
                }
            }
        }
    }

    private func tick() {
        reading = sampler.sample()
        append(reading.cpuTotal, to: &cpuHistory)
        if let level = reading.pressureLevel {
            append(Double(level == 1 ? 0 : level == 2 ? 1 : level == 4 ? 2 : 3), to: &pressureHistory)
        }
        append(reading.compressionBytesPerSecond, to: &compressionHistory)
        if !probeEnabled {
            gpuSampleAge = "probe off"
        } else {
            submitProbeIfIdle()
            if let gpuSampledAt {
                let age = Date().timeIntervalSince(gpuSampledAt)
                if probeInFlight, let probeSubmittedAt, Date().timeIntervalSince(probeSubmittedAt) > 0.8 {
                    gpuSampleAge = String(format: "in flight %.1fs", Date().timeIntervalSince(probeSubmittedAt))
                } else {
                    gpuSampleAge = String(format: "%.1fs ago", age)
                }
            } else if probeInFlight {
                gpuSampleAge = "in flight"
            }
        }
    }

    private func submitProbeIfIdle() {
        guard gpuReady, !probeInFlight else { return }
        probeInFlight = true
        probeSubmittedAt = Date()
        gpu.submitProbe { [weak self] reading in
            DispatchQueue.main.async {
                MainActor.assumeIsolated {
                    guard let self else { return }
                    self.probeInFlight = false
                    guard let reading else { return }
                    self.gpuSchedule = reading.schedule
                    self.gpuExecute = reading.execute
                    self.gpuSampledAt = Date()
                    self.append(reading.schedule, to: &self.gpuWaitHistory)
                }
            }
        }
    }

    private func append(_ value: Double?, to history: inout [Double]) {
        guard let value, value.isFinite else { return }
        history.append(value)
        if history.count > 90 {
            history.removeFirst(history.count - 90)
        }
    }

    private func installMemoryPressure() {
        let source = DispatchSource.makeMemoryPressureSource(
            eventMask: [.normal, .warning, .critical],
            queue: .main
        )
        source.setEventHandler { [weak self, weak source] in
            guard let source else { return }
            let name = Self.describe(source.data)
            MainActor.assumeIsolated {
                self?.dispatchEventName = name
                self?.dispatchEventAt = Date()
            }
        }
        source.resume()
        memorySource = source
    }

    private static func describe(_ event: DispatchSource.MemoryPressureEvent) -> String {
        var names: [String] = []
        if event.contains(.normal) { names.append("normal") }
        if event.contains(.warning) { names.append("warning") }
        if event.contains(.critical) { names.append("critical") }
        return names.isEmpty ? "empty event" : names.joined(separator: " + ")
    }

    private func installNotifications() {
        let center = NotificationCenter.default
        center.addObserver(
            forName: ProcessInfo.thermalStateDidChangeNotification,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            MainActor.assumeIsolated { self?.tick() }
        }
        center.addObserver(
            forName: .NSProcessInfoPowerStateDidChange,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            MainActor.assumeIsolated { self?.tick() }
        }
        center.addObserver(
            forName: NSWorkspace.didActivateApplicationNotification,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            MainActor.assumeIsolated { self?.tick() }
        }
    }
}
