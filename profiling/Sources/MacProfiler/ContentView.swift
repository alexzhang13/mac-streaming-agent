import SwiftUI

struct ContentView: View {
    var model: ProfilerModel

    var body: some View {
        VStack(spacing: 0) {
            header
            Rectangle()
                .fill(Theme.stroke)
                .frame(height: 1)
            GeometryReader { proxy in
                let sidebar = min(420, max(300, proxy.size.width * 0.34))
                HStack(alignment: .top, spacing: 0) {
                    ScrollView {
                        statistics
                            .padding(16)
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                    .frame(width: max(proxy.size.width - sidebar - 1, 0), height: proxy.size.height)

                    Rectangle()
                        .fill(Theme.stroke)
                        .frame(width: 1, height: proxy.size.height)

                    ScrollView {
                        controls
                            .padding(16)
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                    .frame(width: sidebar, height: proxy.size.height)
                    .background(Color.white.opacity(0.025))
                }
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .frame(minWidth: 1100, minHeight: 700)
        .foregroundStyle(Theme.text)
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
            VStack(alignment: .trailing, spacing: 2) {
                HStack(spacing: 6) {
                    Circle()
                        .fill(condition.tint)
                        .frame(width: 7, height: 7)
                    Text(condition.title)
                        .font(.system(size: 13, weight: .semibold))
                        .foregroundStyle(condition.tint)
                }
                Text(condition.detail)
                    .font(.system(size: 11))
                    .foregroundStyle(Theme.muted)
                    .multilineTextAlignment(.trailing)
                    .lineLimit(2)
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

    private var statistics: some View {
        VStack(alignment: .leading, spacing: 14) {
            if let error = model.reading.error {
                Text(error)
                    .font(.system(size: 12))
                    .foregroundStyle(Theme.bad)
                    .fixedSize(horizontal: false, vertical: true)
            }

            if condition.level != .quiet {
                Text(condition.reason)
                    .font(.system(size: 13))
                    .foregroundStyle(condition.tint)
                    .fixedSize(horizontal: false, vertical: true)
                    .padding(12)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(RoundedRectangle(cornerRadius: 10, style: .continuous).fill(condition.tint.opacity(0.12)))
            }

            HStack(alignment: .top, spacing: 12) {
                cpuHeadline
                memoryHeadline
            }
            batteryHeadline

            processBlock(
                title: "Using the CPU",
                empty: "No process is above 8% of one core.",
                processes: model.reading.busy,
                emphasizeCPU: true
            )
            processBlock(
                title: "Using memory",
                empty: "No process is above 64 MB.",
                processes: model.reading.largest,
                emphasizeCPU: false
            )
            appBlock

            sectionLabel("The rest of the sample")
            stat("Pressure", model.reading.pressureName, pressureDetail, tint: pressureTint)
            stat("Free list", Format.bytes(model.reading.freeBytes), "Not Activity Monitor's free memory. macOS keeps this list small.")
            stat("Inactive", Format.bytes(model.reading.inactiveBytes), "Reclaimable pages")
            stat("Compressing", optionalRate(model.reading.compressionBytesPerSecond), "Bytes compressed per second")
            stat("Decompressing", optionalRate(model.reading.decompressionBytesPerSecond), "Bytes decompressed per second")
            stat("Swap out", optionalRate(model.reading.swapOutBytesPerSecond), "Bytes swapped out per second")
            stat("Swap in", optionalRate(model.reading.swapInBytesPerSecond), "Bytes swapped in per second")
            stat("Page out", optionalRate(model.reading.pageOutBytesPerSecond), "Bytes paged out per second")
            stat("Page in", optionalRate(model.reading.pageInBytesPerSecond), "Bytes paged in per second")
            stat("This app", model.reading.footprintBytes.map(Format.bytes) ?? "—", "Profiler footprint. The tasks on the right are off until you start them.")
            stat(
                "Thermal state",
                Format.thermal(model.reading.thermal),
                "Nominal means macOS is not throttling. The fans can already be on. Fan speed is not in this API.",
                tint: thermalTint
            )
            stat("GPU wait", model.gpuSchedule.map(Format.duration) ?? "—", "1 MB probe, commit to GPU start. Not system GPU use.")
            stat("GPU run", model.gpuExecute.map(Format.duration) ?? "—", "\(model.gpuStatus) · \(model.gpuSampleAge)")
            Toggle("Keep the 1 MB probe running", isOn: Binding(get: { model.probeEnabled }, set: { model.probeEnabled = $0 }))
                .toggleStyle(.switch)
                .font(.system(size: 12))
            stat(
                "GPU bandwidth",
                model.bandwidthBytesPerSecond.map { Format.gigabytesPerSecond($0) } ?? "—",
                model.bandwidthNote,
                tint: Theme.gpu
            )
            CounterPopover(summary: model.counterSummary)
            stat(
                "Power",
                model.reading.lowPower ? "Low Power Mode" : "Normal",
                model.reading.powerSource,
                tint: model.reading.lowPower ? Theme.warn : Theme.good
            )
            stat(
                "Frontmost",
                model.reading.frontmostName,
                model.reading.frontmostBundleID.isEmpty ? "No bundle id" : model.reading.frontmostBundleID
            )
            stat("Idle", Format.idle(model.reading.idleSeconds), "Shortest of mouse, key, and scroll")
            if model.reading.splitCores {
                stat("Performance cores", model.reading.cpuPerformance.map(Format.percent) ?? "—", "Assumes the first cores are the performance cores")
                stat("Efficiency cores", model.reading.cpuEfficiency.map(Format.percent) ?? "—", "The last group, if that order is right")
            }
        }
    }

    private var cpuHeadline: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("CPU")
                .font(.system(size: 12, weight: .semibold))
                .foregroundStyle(Theme.muted)
            Text(model.reading.cpuTotal.map(Format.percent) ?? "—")
                .font(.system(size: 36, weight: .medium, design: .rounded))
                .monospacedDigit()
                .foregroundStyle(cpuTint)
            Text("right now, across \(model.machine.coreCount) cores")
                .font(.system(size: 11))
                .foregroundStyle(Theme.muted)
            Meter(fraction: model.reading.cpuTotal ?? 0, tint: cpuTint)
            Text(loadText)
                .font(.system(size: 13, weight: .medium, design: .rounded))
                .monospacedDigit()
                .foregroundStyle(loadTint)
            Text("load, 1 / 5 / 15 min. Above \(model.machine.coreCount) means more work than cores.")
                .font(.system(size: 11))
                .foregroundStyle(Theme.muted)
                .fixedSize(horizontal: false, vertical: true)
            CoreChart(cores: model.reading.cores, performanceCount: model.reading.performanceCount)
        }
        .padding(14)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(RoundedRectangle(cornerRadius: 12, style: .continuous).fill(Theme.card))
    }

    private var memoryHeadline: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Memory used")
                .font(.system(size: 12, weight: .semibold))
                .foregroundStyle(Theme.muted)
            Text(Format.bytes(model.reading.usedBytes))
                .font(.system(size: 36, weight: .medium, design: .rounded))
                .monospacedDigit()
                .foregroundStyle(memoryTint)
            Text("of \(Format.bytes(model.machine.memoryBytes)) · same total as Activity Monitor")
                .font(.system(size: 11))
                .foregroundStyle(Theme.muted)
                .fixedSize(horizontal: false, vertical: true)
            Meter(fraction: memoryFraction, tint: memoryTint)
            memoryLine("App", model.reading.appBytes)
            memoryLine("Wired", model.reading.wiredBytes)
            memoryLine("Compressed", model.reading.compressorBytes)
            memoryLine("Cached files", model.reading.cachedBytes)
            HStack {
                Text("Swap")
                    .foregroundStyle(Theme.muted)
                Spacer()
                Text("\(Format.bytes(model.reading.swapFileUsed)) of \(Format.bytes(model.reading.swapFileTotal))")
                    .foregroundStyle(swapTint)
            }
            .font(.system(size: 12, design: .rounded))
            .monospacedDigit()
            if let rate = model.reading.compressionBytesPerSecond, rate >= 50 * 1024 * 1024 {
                HStack {
                    Text("Compressing")
                        .foregroundStyle(Theme.muted)
                    Spacer()
                    Text(Format.rate(rate))
                        .foregroundStyle(rate >= 500 * 1024 * 1024 ? Theme.bad : Theme.warn)
                }
                .font(.system(size: 12, design: .rounded))
                .monospacedDigit()
            }
            Text("App + wired + compressed. Cached files are available and are not part of the total.")
                .font(.system(size: 11))
                .foregroundStyle(Theme.muted)
                .fixedSize(horizontal: false, vertical: true)
        }
        .padding(14)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(RoundedRectangle(cornerRadius: 12, style: .continuous).fill(Theme.card))
    }

    private var batteryHeadline: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Battery")
                .font(.system(size: 12, weight: .semibold))
                .foregroundStyle(Theme.muted)
            HStack(alignment: .firstTextBaseline, spacing: 12) {
                Text(model.reading.batteryPercent.map { String(format: "%.0f%%", $0.rounded()) } ?? "—")
                    .font(.system(size: 36, weight: .medium, design: .rounded))
                    .monospacedDigit()
                    .foregroundStyle(batteryTint)
                Text(model.reading.batteryState)
                    .font(.system(size: 14, weight: .medium))
                    .foregroundStyle(batteryTint)
            }
            Meter(fraction: (model.reading.batteryPercent ?? 0) / 100, tint: batteryTint)
            Text(batteryDetail)
                .font(.system(size: 13))
                .foregroundStyle(Theme.text)
                .fixedSize(horizontal: false, vertical: true)
            if let minutes = model.reading.batteryMinutesRemaining, minutes > 0 {
                Text("macOS estimates \(remaining(minutes)) left at the present draw.")
                    .font(.system(size: 11))
                    .foregroundStyle(Theme.muted)
            }
        }
        .padding(14)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(RoundedRectangle(cornerRadius: 12, style: .continuous).fill(Theme.card))
    }

    private var batteryDetail: String {
        guard model.reading.batteryPercent != nil else {
            return "No battery reading."
        }
        guard let rate = model.reading.batteryDrainPerHour, let window = model.reading.batteryWindowSeconds else {
            return "Watching the percentage. A rate shows up once the level has moved, or stayed put for about a minute."
        }
        let changed = rate * window / 3600
        if abs(changed) < 0.5 {
            return "Still \(model.reading.batteryState.lowercased()) at this percentage for \(Format.idle(window)). The gauge moves in whole percents."
        }
        let direction = changed > 0 ? "Down" : "Up"
        let perHour = abs(rate)
        return "\(direction) \(String(format: "%.1f", abs(changed)))% in \(Format.idle(window)) · about \(String(format: "%.0f", perHour))% per hour."
    }

    private var batteryTint: Color {
        guard model.reading.batteryState == "Discharging", let rate = model.reading.batteryDrainPerHour else {
            return model.reading.batteryState == "Charging" ? Theme.good : Theme.text
        }
        if rate >= 30 { return Theme.bad }
        if rate >= 15 { return Theme.warn }
        return Theme.text
    }

    private func remaining(_ minutes: Int) -> String {
        let hours = minutes / 60
        let mins = minutes % 60
        if hours > 0 { return "\(hours)h \(mins)m" }
        return "\(mins)m"
    }

    private var appBlock: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Memory by application")
                .font(.system(size: 12, weight: .semibold))
                .foregroundStyle(Theme.muted)
            Text("Helpers inside one app are added together. Python launched from this repo is McJarvis.")
                .font(.system(size: 11))
                .foregroundStyle(Theme.muted)
                .fixedSize(horizontal: false, vertical: true)
            if model.reading.apps.isEmpty {
                Text("No application is above 16 MB.")
                    .font(.system(size: 12))
                    .foregroundStyle(Theme.muted)
            } else {
                ForEach(model.reading.apps) { app in
                    HStack(spacing: 10) {
                        Text(app.name)
                            .lineLimit(1)
                            .frame(maxWidth: .infinity, alignment: .leading)
                        Text(Format.bytes(app.footprintBytes))
                            .frame(width: 72, alignment: .trailing)
                        Text(Format.percent(app.fractionOfOneCore))
                            .frame(width: 52, alignment: .trailing)
                            .foregroundStyle(Theme.muted)
                    }
                    .font(.system(size: 12, design: .rounded))
                    .monospacedDigit()
                }
            }
        }
        .padding(14)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(RoundedRectangle(cornerRadius: 12, style: .continuous).fill(Theme.card))
    }

    private func processBlock(title: String, empty: String, processes: [BusyProcess], emphasizeCPU: Bool) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(title)
                .font(.system(size: 12, weight: .semibold))
                .foregroundStyle(Theme.muted)
            if processes.isEmpty {
                Text(empty)
                    .font(.system(size: 12))
                    .foregroundStyle(Theme.muted)
            } else {
                ForEach(processes) { process in
                    HStack(spacing: 10) {
                        Text(process.name)
                            .lineLimit(1)
                            .frame(maxWidth: .infinity, alignment: .leading)
                        Text(Format.bytes(process.footprintBytes))
                            .frame(width: 72, alignment: .trailing)
                            .foregroundStyle(emphasizeCPU ? Theme.muted : Theme.text)
                        Text(Format.percent(process.fractionOfOneCore))
                            .frame(width: 52, alignment: .trailing)
                            .foregroundStyle(emphasizeCPU && process.fractionOfOneCore >= 0.5 ? Theme.warn : Theme.muted)
                    }
                    .font(.system(size: 12, design: .rounded))
                    .monospacedDigit()
                }
            }
        }
        .padding(14)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(RoundedRectangle(cornerRadius: 12, style: .continuous).fill(Theme.card))
    }

    private func memoryLine(_ label: String, _ bytes: UInt64) -> some View {
        HStack {
            Text(label)
                .foregroundStyle(Theme.muted)
            Spacer()
            Text(Format.bytes(bytes))
        }
        .font(.system(size: 12, design: .rounded))
        .monospacedDigit()
    }

    private var loadText: String {
        guard let one = model.reading.load1, let five = model.reading.load5, let fifteen = model.reading.load15 else {
            return "—"
        }
        return String(format: "%.2f  /  %.2f  /  %.2f", one, five, fifteen)
    }

    private var loadTint: Color {
        guard let one = model.reading.load1 else { return Theme.muted }
        let cores = Double(max(model.machine.coreCount, 1))
        if one >= cores || (model.reading.load15 ?? 0) >= cores { return Theme.bad }
        if one >= cores * 0.4 { return Theme.warn }
        return Theme.good
    }

    private var cpuTint: Color {
        let value = model.reading.cpuTotal ?? 0
        if value >= 0.7 { return Theme.bad }
        if value >= 0.35 { return Theme.warn }
        return Theme.text
    }

    private var memoryFraction: Double {
        let total = Double(model.machine.memoryBytes)
        guard total > 0 else { return 0 }
        return min(Double(model.reading.usedBytes) / total, 1)
    }

    private var memoryTint: Color {
        if memoryFraction >= 0.85 { return Theme.bad }
        if memoryFraction >= 0.7 { return Theme.warn }
        return Theme.text
    }

    private var swapTint: Color {
        let total = Double(model.reading.swapFileTotal)
        guard total > 0 else { return Theme.muted }
        let fraction = Double(model.reading.swapFileUsed) / total
        if fraction >= 0.85 { return Theme.bad }
        if fraction >= 0.5 { return Theme.warn }
        return Theme.muted
    }

    private var condition: Condition {
        let cores = Double(max(model.machine.coreCount, 1))
        let load1 = model.reading.load1 ?? 0
        let load15 = model.reading.load15 ?? 0
        let swapTotal = Double(model.reading.swapFileTotal)
        let swapFraction = swapTotal > 0 ? Double(model.reading.swapFileUsed) / swapTotal : 0
        let pressure = model.reading.pressureName
        let cpu = model.reading.cpuTotal.map { "CPU \(Format.percent($0))" } ?? "CPU —"
        let memory = "Memory \(Format.bytes(model.reading.usedBytes)) / \(Format.bytes(model.machine.memoryBytes))"
        let cpuFraction = model.reading.cpuTotal ?? 0
        let compressing = model.reading.compressionBytesPerSecond ?? 0
        var reasons: [String] = []
        if load15 >= cores {
            reasons.append("15-minute load is \(String(format: "%.1f", load15)) on \(model.machine.coreCount) cores, so the Mac has been saturated. The fans follow that. Thermal state stays Nominal until macOS throttles.")
        } else if load15 >= cores * 0.7 {
            reasons.append("15-minute load is still \(String(format: "%.1f", load15)) on \(model.machine.coreCount) cores.")
        }
        if cpuFraction >= 0.25 {
            reasons.append("CPU is \(Format.percent(cpuFraction)) across all cores right now.")
        }
        if swapFraction >= 0.5 {
            reasons.append("Swap is \(Format.bytes(model.reading.swapFileUsed)) of \(Format.bytes(model.reading.swapFileTotal)).")
        }
        if compressing >= 50 * 1024 * 1024 {
            reasons.append("Memory is compressing at \(Format.rate(compressing)).")
        }
        if let busiest = model.reading.busy.first, busiest.fractionOfOneCore >= 0.4 {
            reasons.append("\(busiest.name) is at \(Format.percent(busiest.fractionOfOneCore)) of one core and \(Format.bytes(busiest.footprintBytes)).")
        }
        if pressure != "Normal" && pressure != "Unknown" {
            reasons.append("Memory pressure is \(pressure).")
        }
        if model.anyLoad {
            reasons.append("Profiler tasks are on: \(model.loadSummary).")
        }
        if model.reading.batteryState == "Discharging",
           let rate = model.reading.batteryDrainPerHour, rate >= 20,
           let window = model.reading.batteryWindowSeconds {
            reasons.append("Battery is down about \(String(format: "%.0f", rate))% per hour over the last \(Format.idle(window)).")
        }
        let level: Strain
        if load15 >= cores || cpuFraction >= 0.45 || swapFraction >= 0.75 || compressing >= 500 * 1024 * 1024 || pressure == "Urgent" || pressure == "Critical" {
            level = .underLoad
        } else if load15 >= cores * 0.7 || load1 >= cores * 0.25 || cpuFraction >= 0.2 || swapFraction >= 0.4 || memoryFraction >= 0.7 || (model.reading.batteryDrainPerHour ?? 0) >= 25 || pressure == "Warning" || model.anyLoad {
            level = .busy
        } else {
            level = .quiet
        }
        return Condition(
            level: level,
            detail: "\(cpu) · \(memory)",
            reason: reasons.isEmpty ? "CPU, memory, and the 15-minute load are all inside the quiet range." : reasons.joined(separator: " ")
        )
    }

    private func stat(_ label: String, _ value: String, _ detail: String, tint: Color = Theme.text) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            HStack(alignment: .firstTextBaseline, spacing: 12) {
                Text(label)
                    .font(.system(size: 13))
                    .foregroundStyle(Theme.muted)
                    .frame(width: 160, alignment: .leading)
                Text(value)
                    .font(.system(size: 15, weight: .medium, design: .rounded))
                    .monospacedDigit()
                    .foregroundStyle(tint)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .textSelection(.enabled)
            }
            Text(detail)
                .font(.system(size: 11))
                .foregroundStyle(Theme.muted)
                .fixedSize(horizontal: false, vertical: true)
                .padding(.leading, 172)
        }
        .padding(.vertical, 7)
        .padding(.horizontal, 10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(RoundedRectangle(cornerRadius: 8, style: .continuous).fill(Theme.card))
    }


    private var controls: some View {
        VStack(alignment: .leading, spacing: 18) {
            VStack(alignment: .leading, spacing: 8) {
                sectionLabel("Working rank")
                Text("Nothing here has been shown to predict interference yet. The header follows the whole Mac. These tasks stay off until you start them.")
                    .font(.system(size: 12))
                    .foregroundStyle(Theme.muted)
                    .fixedSize(horizontal: false, vertical: true)
                VStack(alignment: .leading, spacing: 3) {
                    rankLine("1", "15-minute load against the core count")
                    rankLine("2", "Memory used, then swap")
                    rankLine("3", "Memory pressure")
                    rankLine("4", "GPU wait, then GPU run")
                    rankLine("5", "Thermal state, which arrives late")
                    rankLine("6", "Instant CPU percent")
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
                LazyVGrid(columns: [GridItem(.flexible(), spacing: 6), GridItem(.flexible(), spacing: 6)], spacing: 6) {
                    ForEach(CPUQoS.allCases) { qos in
                        Button { model.setCPUQoS(qos) } label: {
                            Text(qos.rawValue)
                                .font(.system(size: 12))
                                .multilineTextAlignment(.center)
                                .frame(maxWidth: .infinity)
                        }
                        .buttonStyle(.bordered)
                        .tint(model.cpuQoS == qos ? Theme.cpu : Theme.muted)
                    }
                }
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
        case .nominal: return Theme.muted
        case .fair: return Theme.warn
        case .serious, .critical: return Theme.bad
        @unknown default: return Theme.muted
        }
    }

    private func optionalRate(_ value: Double?) -> String {
        value.map(Format.rate) ?? "—"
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
                .fixedSize(horizontal: false, vertical: true)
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



private enum Strain {
    case quiet, busy, underLoad

    var title: String {
        switch self {
        case .quiet: return "Quiet"
        case .busy: return "Busy"
        case .underLoad: return "Under load"
        }
    }

    var tint: Color {
        switch self {
        case .quiet: return Theme.good
        case .busy: return Theme.warn
        case .underLoad: return Theme.bad
        }
    }
}

private struct Condition {
    var level: Strain
    var detail: String
    var reason: String

    var title: String { level.title }
    var tint: Color { level.tint }
}

private struct Meter: View {
    var fraction: Double
    var tint: Color

    var body: some View {
        GeometryReader { proxy in
            ZStack(alignment: .leading) {
                Capsule().fill(Color.white.opacity(0.08))
                Capsule()
                    .fill(tint)
                    .frame(width: max(4, proxy.size.width * min(max(fraction, 0), 1)))
            }
        }
        .frame(height: 8)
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
