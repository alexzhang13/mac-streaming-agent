import SwiftUI

struct ContentView: View {
    var model: ProfilerModel

    var body: some View {
        VStack(spacing: 0) {
            header
            Rectangle()
                .fill(Theme.stroke)
                .frame(height: 1)
            HStack(alignment: .top, spacing: 0) {
                ScrollView {
                    instruments
                        .padding(20)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)

                Rectangle()
                    .fill(Theme.stroke)
                    .frame(width: 1)

                ScrollView {
                    controls
                        .padding(16)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
                .frame(width: 340, alignment: .top)
                .frame(maxHeight: .infinity)
                .background(Color.white.opacity(0.025))
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
        .foregroundStyle(Theme.text)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(Theme.bg)
        .preferredColorScheme(.dark)
    }

    private var header: some View {
        HStack(alignment: .center, spacing: 16) {
            VStack(alignment: .leading, spacing: 3) {
                Text(model.machine.summary)
                    .font(.system(size: 13, weight: .medium))
                Text(model.machine.osVersion)
                    .font(.system(size: 11))
                    .foregroundStyle(Theme.muted)
            }
            Spacer()
            HStack(spacing: 6) {
                Circle()
                    .fill(model.anyLoad ? Theme.warn : Theme.good)
                    .frame(width: 7, height: 7)
                Text(model.loadSummary)
                    .font(.system(size: 12))
                    .foregroundStyle(Theme.muted)
            }
            Button("Stop all") { model.stopAll() }
                .keyboardShortcut(".", modifiers: .command)
                .buttonStyle(.borderedProminent)
                .tint(model.anyLoad ? Theme.bad : Theme.muted)
                .disabled(!model.anyLoad)
        }
        .padding(.horizontal, 20)
        .padding(.vertical, 14)
    }

    private var instruments: some View {
        VStack(alignment: .leading, spacing: 14) {
            if let error = model.reading.error {
                Text(error)
                    .font(.system(size: 12))
                    .foregroundStyle(Theme.bad)
            }
            HStack(alignment: .top, spacing: 14) {
                pressureCard
                reclamationCard
            }
            HStack(alignment: .top, spacing: 14) {
                gpuCard
                bandwidthCard
            }
            cpuCard
            contextGrid
        }
    }

    private var pressureCard: some View {
        Panel(rank: "1", title: "Memory pressure", api: "DispatchSource · kern.memorystatus_vm_pressure_level", tint: pressureTint) {
            Text(model.reading.pressureName)
                .font(.system(size: 28, weight: .medium, design: .rounded))
                .monospacedDigit()
                .foregroundStyle(pressureTint)
            Text(pressureDetail)
                .font(.system(size: 12))
                .foregroundStyle(Theme.muted)
                .fixedSize(horizontal: false, vertical: true)
            Sparkline(values: model.pressureHistory, color: pressureTint)
            Text("Free list \(Format.bytes(model.reading.freeBytes)) · inactive \(Format.bytes(model.reading.inactiveBytes)). macOS keeps the free list small. Pressure is the kernel's own level.")
                .font(.system(size: 11))
                .foregroundStyle(Theme.muted)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    private var reclamationCard: some View {
        Panel(rank: "2", title: "Swap and compression", api: "host_statistics64", tint: Theme.warn) {
            HStack(alignment: .firstTextBaseline) {
                VStack(alignment: .leading, spacing: 2) {
                    Text(optionalRate(model.reading.compressionBytesPerSecond))
                        .font(.system(size: 28, weight: .medium, design: .rounded))
                        .monospacedDigit()
                    Text("compressed")
                        .font(.system(size: 11))
                        .foregroundStyle(Theme.muted)
                }
                Spacer()
                VStack(alignment: .trailing, spacing: 2) {
                    Text(optionalRate(model.reading.decompressionBytesPerSecond))
                        .font(.system(size: 16, weight: .medium, design: .rounded))
                        .monospacedDigit()
                    Text("decompressed")
                        .font(.system(size: 11))
                        .foregroundStyle(Theme.muted)
                }
            }
            Sparkline(values: model.compressionHistory, color: Theme.warn)
            rateGrid
        }
    }

    private var rateGrid: some View {
        VStack(alignment: .leading, spacing: 4) {
            labeledRate("Swap out", model.reading.swapOutBytesPerSecond)
            labeledRate("Swap in", model.reading.swapInBytesPerSecond)
            labeledRate("Page out", model.reading.pageOutBytesPerSecond)
            labeledRate("Page in", model.reading.pageInBytesPerSecond)
            Text("Compressor \(Format.bytes(model.reading.compressorBytes)) · swap file \(Format.bytes(model.reading.swapFileUsed)) of \(Format.bytes(model.reading.swapFileTotal))")
                .font(.system(size: 11))
                .foregroundStyle(Theme.muted)
                .padding(.top, 4)
        }
        .font(.system(size: 12, design: .rounded))
        .monospacedDigit()
    }

    private var gpuCard: some View {
        Panel(rank: "3", title: "GPU timing", api: "MTLCommandBuffer GPUStartTime, GPUEndTime", tint: Theme.gpu) {
            HStack(alignment: .firstTextBaseline, spacing: 18) {
                metric(model.gpuSchedule.map(Format.duration) ?? "—", caption: "Wait")
                metric(model.gpuExecute.map(Format.duration) ?? "—", caption: "Run")
                Spacer()
                Toggle("Probe", isOn: Binding(get: { model.probeEnabled }, set: { model.probeEnabled = $0 }))
                    .toggleStyle(.switch)
                    .controlSize(.small)
                    .help("Submit a 1 MB copy twice a second")
            }
            Sparkline(values: model.gpuWaitHistory, color: Theme.gpu)
            Text("\(model.gpuStatus) · \(model.gpuSampleAge). Wait is commit to GPUStartTime. Run is GPUStartTime to GPUEndTime. This is our 1 MB probe, not a system-wide GPU counter.")
                .font(.system(size: 11))
                .foregroundStyle(Theme.muted)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    private var bandwidthCard: some View {
        Panel(rank: "4", title: "GPU bandwidth", api: "Metal counters · copy probe", tint: Theme.gpu) {
            Text(model.bandwidthBytesPerSecond.map { Format.gigabytesPerSecond($0) } ?? "—")
                .font(.system(size: 28, weight: .medium, design: .rounded))
                .monospacedDigit()
                .foregroundStyle(Theme.gpu)
            Text(model.bandwidthNote)
                .font(.system(size: 12))
                .foregroundStyle(Theme.muted)
            Sparkline(values: model.bandwidthHistory, color: Theme.gpu)
            CounterPopover(summary: model.counterSummary)
        }
    }

    private var cpuCard: some View {
        Panel(rank: "6", title: "CPU", api: "host_processor_info", tint: Theme.cpu) {
            HStack(alignment: .firstTextBaseline, spacing: 16) {
                metric(model.reading.cpuTotal.map(Format.percent) ?? "—", caption: "All")
                if model.reading.splitCores {
                    metric(model.reading.cpuPerformance.map(Format.percent) ?? "—", caption: "P")
                    metric(model.reading.cpuEfficiency.map(Format.percent) ?? "—", caption: "E")
                }
                Spacer()
            }
            CoreChart(cores: model.reading.cores, performanceCount: model.reading.performanceCount)
            Sparkline(values: model.cpuHistory, color: Theme.cpu)
            Text("Tick deltas, so the first sample is blank. The P/E split assumes performance cores come first. A Background burn should light the last group if that order is right.")
                .font(.system(size: 11))
                .foregroundStyle(Theme.muted)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    private var contextGrid: some View {
        LazyVGrid(columns: [GridItem(.flexible(), spacing: 14), GridItem(.flexible(), spacing: 14)], spacing: 14) {
            contextChip(
                title: "Thermal",
                api: "ProcessInfo.thermalState",
                value: Format.thermal(model.reading.thermal),
                tint: thermalTint
            )
            contextChip(
                title: "Power",
                api: "ProcessInfo.isLowPowerModeEnabled",
                value: model.reading.lowPower ? "Low Power Mode" : "Normal",
                detail: model.reading.powerSource,
                tint: model.reading.lowPower ? Theme.warn : Theme.good
            )
            contextChip(
                title: "Frontmost",
                api: "NSWorkspace.frontmostApplication",
                value: model.reading.frontmostName,
                detail: model.reading.frontmostBundleID,
                tint: Theme.text
            )
            contextChip(
                title: "Idle",
                api: "CGEventSource.secondsSinceLastEventType",
                value: Format.idle(model.reading.idleSeconds),
                tint: Theme.text
            )
        }
    }

    private var controls: some View {
        VStack(alignment: .leading, spacing: 18) {
            VStack(alignment: .leading, spacing: 8) {
                sectionLabel("Working rank")
                Text("Nothing here has been shown to predict interference yet. This is the order worth watching while you add load. CPU percent is easy to read and easy to overrate.")
                    .font(.system(size: 12))
                    .foregroundStyle(Theme.muted)
                    .fixedSize(horizontal: false, vertical: true)
                VStack(alignment: .leading, spacing: 3) {
                    rankLine("1", "Memory pressure")
                    rankLine("2", "Compression and swap")
                    rankLine("3", "GPU wait, then GPU run")
                    rankLine("4", "GPU bandwidth")
                    rankLine("5", "Thermal state, late")
                    rankLine("6", "CPU use")
                }
                .padding(.top, 2)
                Text("Context, not load: frontmost app, idle time, Low Power Mode.")
                    .font(.system(size: 12))
                    .foregroundStyle(Theme.muted)
                    .fixedSize(horizontal: false, vertical: true)
            }

            sectionLabel("Try a load")

            controlBlock(
                title: "CPU",
                detail: "Should move the core bars. Background and Utility ought to prefer efficiency cores."
            ) {
                HStack {
                    Text("\(model.cpuThreads) threads")
                    Spacer()
                    Text("\(Int(model.cpuDuty * 100))% duty")
                }
                .font(.system(size: 12, design: .rounded))
                .monospacedDigit()
                .foregroundStyle(Theme.muted)
                Slider(
                    value: Binding(get: { Double(model.cpuThreads) }, set: { model.setCPUThreads(Int($0.rounded())) }),
                    in: 1...Double(max(model.machine.coreCount, 1)),
                    step: 1
                )
                Slider(
                    value: Binding(get: { model.cpuDuty }, set: { model.setCPUDuty($0) }),
                    in: 0.1...1
                )
                Picker("QoS", selection: Binding(get: { model.cpuQoS }, set: { model.setCPUQoS($0) })) {
                    ForEach(CPUQoS.allCases) { qos in
                        Text(qos.rawValue).tag(qos)
                    }
                }
                .pickerStyle(.segmented)
                actionButton(model.cpuRunning ? "Stop CPU" : "Start CPU", running: model.cpuRunning) {
                    model.toggleCPU()
                }
            }

            controlBlock(
                title: "Memory",
                detail: "Hold keeps dirty pages. Churn allocates, touches, and frees them, and spends a core doing it."
            ) {
                HStack {
                    Text(String(format: "%.1f GB", model.memoryGB))
                    Spacer()
                    if let footprint = model.reading.footprintBytes {
                        Text("Footprint \(Format.bytes(footprint))")
                    }
                }
                .font(.system(size: 12, design: .rounded))
                .monospacedDigit()
                .foregroundStyle(Theme.muted)
                Slider(
                    value: Binding(get: { model.memoryGB }, set: { model.memoryGB = $0 }),
                    in: 0.5...model.maxMemoryGB,
                    step: 0.5
                )
                .disabled(model.memoryHolding || model.churning)
                Text("\(model.memoryStatus) · churn \(model.churnStatus.lowercased())")
                    .font(.system(size: 11))
                    .foregroundStyle(Theme.muted)
                HStack(spacing: 8) {
                    actionButton(model.memoryHolding ? "Release" : "Hold", running: model.memoryHolding) {
                        model.toggleHold()
                    }
                    actionButton(model.churning ? "Stop churn" : "Churn", running: model.churning) {
                        model.toggleChurn()
                    }
                }
            }

            controlBlock(
                title: "GPU compute",
                detail: "A looping shader. GPU wait should rise before thermal state does."
            ) {
                HStack {
                    Text("Intensity \(model.computeLevel)")
                    Spacer()
                    Text(model.computeRunning ? "Running" : "Off")
                }
                .font(.system(size: 12))
                .foregroundStyle(Theme.muted)
                Slider(
                    value: Binding(get: { Double(model.computeLevel) }, set: { model.setComputeLevel(Int($0.rounded())) }),
                    in: 1...8,
                    step: 1
                )
                actionButton(model.computeRunning ? "Stop compute" : "Start compute", running: model.computeRunning) {
                    model.toggleCompute()
                }
                .disabled(!model.gpuReady && !model.computeRunning)
            }

            controlBlock(
                title: "GPU copy",
                detail: "Private-memory copy, counting the read and the write. Run it alone, then with compute."
            ) {
                HStack {
                    Text("\(model.bandwidthMB) MB")
                    Spacer()
                    Text(model.bandwidthRunning ? "Running" : model.bandwidthMeasuring ? "Measuring" : "Off")
                }
                .font(.system(size: 12, design: .rounded))
                .monospacedDigit()
                .foregroundStyle(Theme.muted)
                Slider(
                    value: Binding(
                        get: { log2(Double(model.bandwidthMB)) },
                        set: { model.bandwidthMB = 1 << Int($0.rounded()) }
                    ),
                    in: 6...9,
                    step: 1
                )
                .disabled(model.bandwidthRunning)
                HStack(spacing: 8) {
                    actionButton("Measure once", running: false) {
                        model.measureBandwidthOnce()
                    }
                    .disabled(!model.gpuReady || model.bandwidthRunning || model.bandwidthMeasuring)
                    actionButton(model.bandwidthRunning ? "Stop copy" : "Run copy", running: model.bandwidthRunning) {
                        model.toggleBandwidth()
                    }
                    .disabled(!model.gpuReady && !model.bandwidthRunning)
                }
            }

            Text("These tasks run on this Mac and can make it hot or sluggish. Stop all is ⌘.")
                .font(.system(size: 11))
                .foregroundStyle(Theme.muted)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    private var pressureDetail: String {
        let level = model.reading.pressureLevel.map { "sysctl \($0)" } ?? "sysctl unavailable"
        let event: String
        if let at = model.dispatchEventAt {
            let age = Format.idle(Date().timeIntervalSince(at))
            event = "\(model.dispatchEventName), \(age)"
        } else {
            event = model.dispatchEventName
        }
        return "\(level) · dispatch \(event)"
    }

    private var pressureTint: Color {
        switch model.reading.pressureName {
        case "Normal": return Theme.good
        case "Warning": return Theme.warn
        case "Urgent", "Critical": return Theme.bad
        default: return Theme.muted
        }
    }

    private var thermalTint: Color {
        switch model.reading.thermal {
        case .nominal: return Theme.good
        case .fair: return Theme.warn
        case .serious, .critical: return Theme.bad
        @unknown default: return Theme.muted
        }
    }

    private func optionalRate(_ value: Double?) -> String {
        value.map(Format.rate) ?? "—"
    }

    private func labeledRate(_ label: String, _ value: Double?) -> some View {
        HStack {
            Text(label)
                .foregroundStyle(Theme.muted)
            Spacer()
            Text(optionalRate(value))
        }
    }

    private func metric(_ value: String, caption: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(value)
                .font(.system(size: 28, weight: .medium, design: .rounded))
                .monospacedDigit()
            Text(caption)
                .font(.system(size: 11))
                .foregroundStyle(Theme.muted)
        }
    }

    private func contextChip(title: String, api: String, value: String, detail: String? = nil, tint: Color) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(title)
                .font(.system(size: 13, weight: .semibold))
            Text(api)
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(Theme.muted)
                .fixedSize(horizontal: false, vertical: true)
            Text(value)
                .font(.system(size: 18, weight: .medium, design: .rounded))
                .foregroundStyle(tint)
                .fixedSize(horizontal: false, vertical: true)
            if let detail, !detail.isEmpty {
                Text(detail)
                    .font(.system(size: 11))
                    .foregroundStyle(Theme.muted)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
        .padding(14)
        .frame(maxWidth: .infinity, minHeight: 108, alignment: .topLeading)
        .background(RoundedRectangle(cornerRadius: 14, style: .continuous).fill(Theme.card))
        .overlay(RoundedRectangle(cornerRadius: 14, style: .continuous).strokeBorder(Theme.stroke, lineWidth: 1))
    }

    private func sectionLabel(_ text: String) -> some View {
        Text(text.uppercased())
            .font(.system(size: 11, weight: .semibold))
            .tracking(1.1)
            .foregroundStyle(Theme.muted)
    }

    private func rankLine(_ rank: String, _ title: String) -> some View {
        HStack(spacing: 8) {
            Text(rank)
                .font(.system(size: 11, weight: .semibold, design: .rounded))
                .foregroundStyle(Theme.warn)
                .frame(width: 14, alignment: .leading)
            Text(title)
                .font(.system(size: 12))
        }
    }

    private func controlBlock<Content: View>(title: String, detail: String, @ViewBuilder content: () -> Content) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(title)
                .font(.system(size: 13, weight: .semibold))
            Text(detail)
                .font(.system(size: 11))
                .foregroundStyle(Theme.muted)
                .fixedSize(horizontal: false, vertical: true)
            content()
        }
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(RoundedRectangle(cornerRadius: 12, style: .continuous).fill(Theme.card))
        .overlay(RoundedRectangle(cornerRadius: 12, style: .continuous).strokeBorder(Theme.stroke, lineWidth: 1))
    }

    private func actionButton(_ title: String, running: Bool, action: @escaping () -> Void) -> some View {
        Button(title, action: action)
            .buttonStyle(.borderedProminent)
            .tint(running ? Theme.bad : Theme.good)
            .controlSize(.regular)
    }
}

private struct Panel<Content: View>: View {
    var rank: String
    var title: String
    var api: String
    var tint: Color
    @ViewBuilder var content: () -> Content

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(alignment: .firstTextBaseline, spacing: 8) {
                Text(rank)
                    .font(.system(size: 11, weight: .semibold, design: .rounded))
                    .foregroundStyle(tint)
                    .frame(width: 18, height: 18)
                    .background(tint.opacity(0.16), in: Circle())
                VStack(alignment: .leading, spacing: 2) {
                    Text(title)
                        .font(.system(size: 13, weight: .semibold))
                    Text(api)
                        .font(.system(size: 10, design: .monospaced))
                        .foregroundStyle(Theme.muted)
                        .fixedSize(horizontal: false, vertical: true)
                }
                Spacer(minLength: 0)
            }
            content()
        }
        .padding(14)
        .frame(maxWidth: .infinity, alignment: .topLeading)
        .background(RoundedRectangle(cornerRadius: 14, style: .continuous).fill(Theme.card))
        .overlay(RoundedRectangle(cornerRadius: 14, style: .continuous).strokeBorder(Theme.stroke, lineWidth: 1))
    }
}

private struct Sparkline: View {
    var values: [Double]
    var color: Color

    var body: some View {
        Canvas { context, size in
            let baseline = Path { path in
                path.move(to: CGPoint(x: 0, y: size.height - 0.5))
                path.addLine(to: CGPoint(x: size.width, y: size.height - 0.5))
            }
            context.stroke(baseline, with: .color(Color.white.opacity(0.08)), lineWidth: 1)
            guard values.count >= 2 else { return }
            let low = values.min() ?? 0
            let high = values.max() ?? 0
            let span = max(high - low, 1e-9)
            var line = Path()
            for (index, value) in values.enumerated() {
                let x = size.width * CGFloat(index) / CGFloat(values.count - 1)
                let y = size.height - 2 - (size.height - 4) * CGFloat((value - low) / span)
                if index == 0 {
                    line.move(to: CGPoint(x: x, y: y))
                } else {
                    line.addLine(to: CGPoint(x: x, y: y))
                }
            }
            context.stroke(line, with: .color(color), style: StrokeStyle(lineWidth: 1.5, lineCap: .round, lineJoin: .round))
        }
        .frame(height: 36)
    }
}

private struct CoreChart: View {
    var cores: [CoreSample]
    var performanceCount: Int

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(alignment: .bottom, spacing: 3) {
                ForEach(cores) { core in
                    RoundedRectangle(cornerRadius: 2, style: .continuous)
                        .fill(core.performance ? Theme.cpu : Theme.efficiency)
                        .frame(width: 10, height: max(3, 52 * core.utilization))
                        .padding(.leading, core.id == performanceCount && performanceCount > 0 ? 8 : 0)
                }
                Spacer(minLength: 0)
            }
            .frame(height: 56, alignment: .bottom)
            if performanceCount > 0, performanceCount < cores.count {
                HStack(spacing: 0) {
                    Text("P")
                        .frame(width: barWidth * CGFloat(performanceCount), alignment: .leading)
                    Text("E")
                    Spacer(minLength: 0)
                }
                .font(.system(size: 10, weight: .medium))
                .foregroundStyle(Theme.muted)
            }
        }
    }

    private var barWidth: CGFloat { 13 }
}

private struct CounterPopover: View {
    var summary: String
    @State private var shown = false

    var body: some View {
        Button("Metal counter sets") { shown = true }
            .buttonStyle(.borderless)
            .font(.system(size: 11))
            .foregroundStyle(Theme.gpu)
            .popover(isPresented: $shown, arrowEdge: .bottom) {
                ScrollView {
                    Text(summary)
                        .font(.system(size: 11, design: .monospaced))
                        .foregroundStyle(Theme.text)
                        .textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(14)
                }
                .frame(width: 460, height: 280)
                .background(Theme.bg)
            }
    }
}

private enum Theme {
    static let bg = Color(red: 0.075, green: 0.074, blue: 0.068)
    static let card = Color.white.opacity(0.045)
    static let stroke = Color.white.opacity(0.08)
    static let text = Color(red: 0.93, green: 0.92, blue: 0.88)
    static let muted = Color(red: 0.62, green: 0.60, blue: 0.55)
    static let good = Color(red: 0.55, green: 0.73, blue: 0.56)
    static let warn = Color(red: 0.92, green: 0.70, blue: 0.36)
    static let bad = Color(red: 0.89, green: 0.45, blue: 0.38)
    static let gpu = Color(red: 0.62, green: 0.77, blue: 0.84)
    static let cpu = Color(red: 0.84, green: 0.62, blue: 0.40)
    static let efficiency = Color(red: 0.55, green: 0.73, blue: 0.56)
}
