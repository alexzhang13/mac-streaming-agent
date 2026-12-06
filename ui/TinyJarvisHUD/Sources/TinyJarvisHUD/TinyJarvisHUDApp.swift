import AppKit
import Combine
import Darwin
import SwiftUI

// MARK: - Top-Left Debug Mode HUD (Metrics + Read-Only Context/RAG File Viewer)

struct DebugMetricsView: View {
    @ObservedObject var store: HudStore

    var body: some View {
        VStack(alignment: .leading, spacing: 7) {
            headerBar
            tabBar
            Divider().opacity(0.35)

            if store.activeTab == .metrics {
                metricsBody
            } else if store.activeTab == .history {
                MetricHistoryView(store: store)
            } else if store.activeTab == .notifications {
                notificationHistoryBody
            } else {
                ContextViewerBody(store: store)
            }
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 10)
        .frame(width: store.activeTab == .history ? 720 : store.activeTab == .metrics ? 288 : 396)
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 12, style: .continuous)
                .strokeBorder(Color.primary.opacity(0.12), lineWidth: 1)
        )
    }

    private var notificationHistoryBody: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Delivered notifications · latest 32").font(.caption).foregroundStyle(.secondary)
            if let path = store.snapshot?.notification_log {
                Button("Open saved notification log") {
                    NSWorkspace.shared.open(URL(fileURLWithPath: path))
                }.font(.caption)
            }
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 12) {
                    ForEach((store.snapshot?.notification_history ?? []).reversed()) { note in
                        VStack(alignment: .leading, spacing: 4) {
                            Text(Date(timeIntervalSince1970: note.ts), style: .time)
                                .font(.caption2).foregroundStyle(.secondary)
                            Text(note.title).font(.caption.bold())
                            Text(note.body).font(.caption).textSelection(.enabled)
                            DisclosureGroup("Captured evidence (may be older than delivery)") {
                                ForEach(Array(note.evidence.enumerated()), id: \.offset) { _, evidence in
                                    VStack(alignment: .leading) {
                                        Text(Date(timeIntervalSince1970: evidence.captured_at), style: .time)
                                            .font(.caption2).foregroundStyle(.secondary)
                                        Text(evidence.text).font(.system(size: 10, design: .monospaced))
                                            .textSelection(.enabled)
                                    }
                                }
                            }.font(.caption)
                            Divider()
                        }
                    }
                }
            }.frame(height: 370)
        }
    }

    private var headerBar: some View {
        HStack(spacing: 6) {
            Circle()
                .fill(statusColor)
                .frame(width: 7, height: 7)
            Text("DEBUG MODE")
                .font(.system(size: 10, weight: .bold, design: .monospaced))
                .foregroundStyle(.secondary)
            WindowDragHandle()
                .frame(maxWidth: .infinity, minHeight: 18)
                .overlay(Image(systemName: "line.3.horizontal").font(.system(size: 9)).foregroundStyle(.tertiary).allowsHitTesting(false))
            if let snap = store.snapshot {
                Text(snap.strategy.displayedCode)
                    .font(.system(size: 10, weight: .semibold, design: .monospaced))
                    .padding(.horizontal, 6)
                    .padding(.vertical, 2)
                    .background(statusColor.opacity(0.18))
                    .foregroundStyle(statusColor)
                    .clipShape(Capsule())
            }
            Button {
                store.closeDebugPanel()
            } label: {
                Image(systemName: "xmark")
                    .font(.system(size: 10, weight: .bold))
                    .foregroundStyle(.secondary)
                    .padding(4)
                    .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .help("Close debug panel; reopen from the TinyJarvis menu bar")
            .accessibilityLabel("Close debug panel")
        }
    }

    private var tabBar: some View {
        HStack(spacing: 4) {
            ForEach(DebugTab.allCases) { tab in
                let active = store.activeTab == tab
                Button {
                    store.selectTab(tab)
                } label: {
                    HStack(spacing: 4) {
                        Image(systemName: tab == .metrics ? "gauge.with.dots.needle.33percent" : tab == .history ? "chart.xyaxis.line" : tab == .notifications ? "bubble.left" : "folder.fill")
                            .font(.system(size: 9, weight: .semibold))
                        Text(tab.rawValue)
                            .font(.system(size: 10, weight: active ? .semibold : .medium))
                        if tab == .context && store.activeTab == .context {
                            Text("\(store.contextFiles.count) files")
                                .font(.system(size: 9, weight: .semibold, design: .monospaced))
                                .foregroundStyle(.secondary)
                                .help("Saved files: observations, notes, sent messages and frames. This is not the model's token count.")
                        }
                    }
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 4)
                    .background(
                        active ? Color.primary.opacity(0.11) : Color.clear,
                        in: RoundedRectangle(cornerRadius: 6, style: .continuous)
                    )
                    .foregroundStyle(active ? .primary : .secondary)
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
            }
        }
        .padding(2)
        .background(Color.primary.opacity(0.05), in: RoundedRectangle(cornerRadius: 8, style: .continuous))
    }

    @ViewBuilder
    private var metricsBody: some View {
        if let snap = store.snapshot {
            let m = snap.metrics
            let p = snap.pressure
            let powerScore = clamp01(((m.system_power_w ?? 12.0) - 12.0) / 58.0)
            let memScore = max(
                p?.memory ?? 0.0,
                clamp01(((m.mem_used_gib / max(1.0, m.mem_total_gib)) - 0.65) / 0.30)
            )
            let bwScore = max(
                p?.gpu ?? 0.0,
                clamp01(((m.mem_bw_power_w ?? 2.0) - 2.0) / 13.0)
            )
            let thermalScore = max(
                p?.thermal ?? 0.0,
                clamp01(((m.die_temp_c ?? 45.0) - 48.0) / 30.0)
            )
            let agentScore = clamp01(Double(snap.strategy.displayedLevel) / 3.0)

            if snap.strategy.enforced == false {
                Text("Policy OFF · recommended: \(snap.strategy.code)")
                    .font(.system(size: 9, design: .monospaced))
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                    .help(snap.strategy.reason)
            }
            Text("MAC · SYSTEM TOTALS")
                .font(.system(size: 9, weight: .bold, design: .monospaced))
                .foregroundStyle(.secondary)
            MetricRow(
                icon: "bolt.fill",
                label: "Power",
                value: fmtOpt(m.system_power_w, "%.1f W"),
                detail: powerBreakdown(cpu: m.cpu_power_w, gpu: m.gpu_power_w),
                tint: spectrumColor(powerScore)
            )
            MetricRow(
                icon: "memorychip",
                label: "Memory",
                value: String(format: "%.1f/%.0f GB", m.mem_used_gib, m.mem_total_gib),
                detail: m.compress_mbps >= 1 ? String(format: "%.0f MB/s", m.compress_mbps) : "calm",
                tint: spectrumColor(memScore)
            )
            MetricRow(
                icon: "arrow.left.arrow.right",
                label: "Mem Bus",
                value: fmtOpt(m.mem_bw_power_w, "%.1f W"),
                detail: m.gpu_active_pct.map { String(format: "GPU %.0f%%", $0) } ?? "",
                tint: spectrumColor(bwScore)
            )
            MetricRow(
                icon: "thermometer.medium",
                label: "Thermals",
                value: fmtOpt(m.die_temp_c, "%.0f °C"),
                detail: snap.has_fan ? (m.fan_pct.map { String(format: "Fan %.0f%%", $0) } ?? "") : "Fanless",
                tint: spectrumColor(thermalScore)
            )
            MetricRow(
                icon: "cpu",
                label: "Agent",
                value: snap.strategy.tok_s.map { String(format: "%.1f tok/s", $0) } ?? snap.mode,
                detail: snap.strategy.enforced == false ? "policy off" : snap.strategy.reason,
                tint: spectrumColor(agentScore)
            )
            Divider().opacity(0.35)
            Text("AGENT · MAIN PROCESS")
                .font(.system(size: 9, weight: .bold, design: .monospaced))
                .foregroundStyle(.secondary)
            MetricRow(icon: "memorychip", label: "Memory",
                      value: String(format: "%.0f MiB", m.agent_footprint_mb),
                      detail: "physical footprint", tint: .blue)
            MetricRow(icon: "cpu", label: "CPU",
                      value: fmtOpt(m.agent_cpu_pct, "%.1f%%"),
                      detail: "100% = one core", tint: .blue)
            MetricRow(icon: "bolt.fill", label: "Power",
                      value: fmtOpt(m.agent_power_w, "%.1f W"),
                      detail: "watts unavailable", tint: .secondary)
                .help("System power above includes all apps. Per-process watts are not exposed by the current telemetry.")
            if let ctx = snap.context {
                MetricRow(icon: "text.alignleft", label: "Context",
                          value: "\(ctx.window_tokens)/\(ctx.budget_tokens)",
                          detail: "tokens", tint: .blue)
                    .help("Live model context; \(ctx.inbox_pending) observations waiting to be ingested.")
                MetricRow(icon: "externaldrive", label: "KV state",
                          value: ctx.cache_bytes.map { String(format: "%.1f MiB", Double($0) / 1048576) } ?? "—",
                          detail: "included in memory", tint: .blue)
            }
            if let capture = snap.capture {
                MetricRow(icon: "camera", label: "Capture",
                          value: capture.in_flight_age_s.map { String(format: "%.1f s", $0) }
                              ?? fmtOpt(capture.last_capture_ms, "%.0f ms"),
                          detail: capture.in_flight ? "async · busy" : (capture.running ? "async · waiting" : "stopped"), tint: .blue)
                MetricRow(icon: "clock", label: "Age",
                          value: fmtOpt(capture.observation_age_s, "%.1f s"),
                          detail: "Q \(capture.queued) · dropped \(capture.dropped)", tint: .blue)
                    .help("Age of the latest captured observation, not model ingestion age. Queue overflow drops older deliveries; persisted SQLite history is kept.")
                if let error = capture.last_error ?? capture.last_capture_error {
                    Text(error)
                        .font(.system(size: 9))
                        .foregroundStyle(.orange)
                        .lineLimit(2)
                        .help(error)
                }
            }
            Text(String(format: "Allowed duty %.0f%% · actual CPU above", snap.strategy.duty_cycle * 100))
                .font(.system(size: 9, design: .monospaced))
                .foregroundStyle(.secondary)
        } else {
            Text("Waiting for agent state…")
                .font(.system(size: 11, design: .monospaced))
                .foregroundStyle(.secondary)
        }
    }

    private var statusColor: Color {
        guard let lvl = store.snapshot?.strategy.displayedLevel else { return .secondary }
        return spectrumColor(clamp01(Double(lvl) / 3.0))
    }

    /// Smooth Green (0.0) -> Yellow (0.5) -> Red (1.0) HSB spectrum tint.
    private func spectrumColor(_ score: Double) -> Color {
        let s = clamp01(score)
        let hue = 0.34 * (1.0 - s)  // 0.34 = crisp green, 0.17 = warm yellow, 0.0 = red
        return Color(hue: hue, saturation: 0.78, brightness: 0.88)
    }

    private func clamp01(_ x: Double) -> Double {
        min(1.0, max(0.0, x))
    }

    private func powerBreakdown(cpu: Double?, gpu: Double?) -> String {
        let c = cpu.map { String(format: "C %.1f", $0) } ?? "C —"
        let g = gpu.map { String(format: "G %.1fW", $0) } ?? "G —"
        return "\(c) · \(g)"
    }

    private func fmtOpt(_ v: Double?, _ fmt: String) -> String {
        guard let v else { return "—" }
        return String(format: fmt, v)
    }
}

// MARK: - Lightweight Read-Only Context & RAG Index Viewer

private struct ContextViewerBody: View {
    @ObservedObject var store: HudStore

    var body: some View {
        VStack(alignment: .leading, spacing: 7) {
            // Toolbar: summary + Refresh + Open in Finder
            HStack(spacing: 6) {
                VStack(alignment: .leading, spacing: 1) {
                    Text(contextSummaryLine)
                        .font(.system(size: 10, weight: .semibold, design: .monospaced))
                        .foregroundStyle(.primary.opacity(0.85))
                        .lineLimit(1)
                    Text(shortPath(store.memoryRootURL.path))
                        .font(.system(size: 9, design: .monospaced))
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                        .truncationMode(.middle)
                }
                Spacer(minLength: 4)
                Button {
                    store.refreshContextIndex(force: true)
                } label: {
                    Image(systemName: "arrow.clockwise")
                        .font(.system(size: 10, weight: .semibold))
                        .padding(5)
                        .background(Color.primary.opacity(0.07), in: RoundedRectangle(cornerRadius: 6))
                }
                .buttonStyle(.plain)
                .help("Refresh file index")

                Button {
                    store.openMemoryFolderInFinder()
                } label: {
                    HStack(spacing: 4) {
                        Image(systemName: "folder")
                            .font(.system(size: 10, weight: .semibold))
                        Text("Finder")
                            .font(.system(size: 10, weight: .semibold))
                    }
                    .padding(.horizontal, 7)
                    .padding(.vertical, 4)
                    .background(Color.blue.opacity(0.14), in: RoundedRectangle(cornerRadius: 6))
                    .foregroundStyle(.blue)
                }
                .buttonStyle(.plain)
                .help("Open memory folder in Finder")
            }

            // Whether the resource policy is being obeyed, and what it currently wants. A paused
            // agent produces no notifications at all, which is indistinguishable from a broken one
            // unless the HUD says so (user, 2026-12-03: "run adaptive isn't providing notifs?").
            if let strategy = store.snapshot?.strategy {
                let enforced = strategy.enforced ?? true
                HStack(spacing: 8) {
                    Button(enforced ? "Policy: ON" : "Policy: OFF") {
                        store.setPolicyEnforcement(!enforced)
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                    .tint(enforced ? (strategy.isPaused ? .orange : .blue) : .green)
                    .disabled(store.snapshot?.control_dir == nil)
                    .help(store.snapshot?.control_dir == nil
                          ? "Restart the agent to enable the policy toggle."
                          : enforced
                            ? "Backing off under load. Click to run at full speed."
                            : "Running at full speed, ignoring the policy. Click to back off under load.")

                    VStack(alignment: .leading, spacing: 1) {
                        Text(enforced
                             ? (strategy.isPaused
                                ? "PAUSED by \(strategy.displayedCode) — no turns"
                                : "\(strategy.displayedCode) · \(Int(strategy.duty_cycle * 100))% duty")
                             : "Not enforced · policy wants \(strategy.code)")
                            .font(.system(size: 9.5, weight: .medium))
                            .foregroundStyle(enforced && strategy.isPaused ? .orange : .secondary)
                        Text(store.policyStatus ?? strategy.reason)
                            .font(.system(size: 9.5))
                            .foregroundStyle(.secondary)
                            .lineLimit(1)
                    }
                    .fixedSize(horizontal: false, vertical: true)
                }
            }

            HStack(spacing: 8) {
                Button(store.contextResetPending ? "Resetting…" : "Reset Context") {
                    store.resetContext()
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .disabled(store.contextResetPending || store.snapshot?.control_dir == nil)
                .help(store.snapshot?.control_dir == nil
                      ? "Restart the agent to enable context reset."
                      : "Clear working context and saved KV state. Notes and observation history are kept.")
                Text(store.contextResetStatus ?? "Keeps saved notes and history")
                    .font(.system(size: 9.5))
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }

            if let preview = store.selectedPreview {
                readOnlyPreviewPane(preview)
            } else {
                indexListPane
            }
        }
    }

    private var indexListPane: some View {
        VStack(alignment: .leading, spacing: 6) {
            // Compact category chips
            HStack(spacing: 4) {
                ForEach(ContextCategory.allCases) { cat in
                    let active = store.selectedCategory == cat
                    Button {
                        store.selectedCategory = cat
                    } label: {
                        Text(cat.rawValue)
                            .font(.system(size: 9.5, weight: active ? .semibold : .medium))
                            .padding(.horizontal, 7)
                            .padding(.vertical, 3)
                            .background(
                                active ? Color.blue.opacity(0.18) : Color.primary.opacity(0.06),
                                in: Capsule()
                            )
                            .foregroundStyle(active ? .blue : .secondary)
                    }
                    .buttonStyle(.plain)
                }
                Spacer()
            }

            let files = store.filteredContextFiles
            if files.isEmpty {
                VStack(spacing: 4) {
                    Text("No files in this view yet.")
                        .font(.system(size: 11, design: .monospaced))
                        .foregroundStyle(.secondary)
                    Text("Files appear here as the agent logs observations and writes notes.")
                        .font(.system(size: 10))
                        .foregroundStyle(.secondary.opacity(0.8))
                        .multilineTextAlignment(.center)
                }
                .frame(maxWidth: .infinity, minHeight: 150)
            } else {
                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 2) {
                        ForEach(files) { item in
                            Button {
                                store.openPreview(for: item)
                            } label: {
                                HStack(spacing: 6) {
                                    Image(systemName: iconName(for: item))
                                        .font(.system(size: 10))
                                        .foregroundStyle(categoryTint(item.category))
                                        .frame(width: 12)
                                    Text(item.relativePath)
                                        .font(.system(size: 10.5, design: .monospaced))
                                        .foregroundStyle(.primary.opacity(0.92))
                                        .lineLimit(1)
                                        .truncationMode(.middle)
                                    Spacer(minLength: 4)
                                    if item.isReadOnly {
                                        Text("RO")
                                            .font(.system(size: 8, weight: .bold, design: .monospaced))
                                            .foregroundStyle(.secondary.opacity(0.8))
                                            .padding(.horizontal, 3)
                                            .padding(.vertical, 1)
                                            .background(Color.primary.opacity(0.06), in: RoundedRectangle(cornerRadius: 3))
                                    }
                                    Text(formatBytes(item.sizeBytes))
                                        .font(.system(size: 9.5, design: .monospaced))
                                        .foregroundStyle(.secondary)
                                        .frame(width: 44, alignment: .trailing)
                                    Text(relativeAge(item.modifiedAt))
                                        .font(.system(size: 9.5, design: .monospaced))
                                        .foregroundStyle(.secondary.opacity(0.8))
                                        .frame(width: 28, alignment: .trailing)
                                }
                                .padding(.horizontal, 6)
                                .padding(.vertical, 4)
                                .contentShape(Rectangle())
                                .background(Color.primary.opacity(0.03), in: RoundedRectangle(cornerRadius: 5))
                            }
                            .buttonStyle(.plain)
                        }
                    }
                }
                .frame(height: 225)
            }
        }
    }

    private func readOnlyPreviewPane(_ preview: ContextPreview) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 6) {
                Button {
                    store.closePreview()
                } label: {
                    HStack(spacing: 3) {
                        Image(systemName: "chevron.left")
                            .font(.system(size: 9.5, weight: .bold))
                        Text("Index")
                            .font(.system(size: 10, weight: .semibold))
                    }
                    .padding(.horizontal, 6)
                    .padding(.vertical, 3)
                    .background(Color.primary.opacity(0.08), in: RoundedRectangle(cornerRadius: 5))
                }
                .buttonStyle(.plain)

                Text(preview.file.relativePath)
                    .font(.system(size: 10, weight: .semibold, design: .monospaced))
                    .lineLimit(1)
                    .truncationMode(.middle)

                Spacer(minLength: 4)

                Text("READ-ONLY")
                    .font(.system(size: 8, weight: .bold, design: .monospaced))
                    .foregroundStyle(.secondary)
                    .padding(.horizontal, 4)
                    .padding(.vertical, 2)
                    .background(Color.primary.opacity(0.06), in: RoundedRectangle(cornerRadius: 4))

                Button {
                    store.revealInFinder(preview.file)
                } label: {
                    Image(systemName: "arrow.up.forward.square")
                        .font(.system(size: 10.5))
                        .foregroundStyle(.blue)
                }
                .buttonStyle(.plain)
                .help("Reveal file in Finder")
            }

            if let img = preview.image {
                ScrollView {
                    Image(nsImage: img)
                        .resizable()
                        .aspectRatio(contentMode: .fit)
                        .frame(maxWidth: .infinity)
                        .clipShape(RoundedRectangle(cornerRadius: 6))
                }
                .frame(height: 220)
            } else {
                ScrollView([.vertical]) {
                    VStack(alignment: .leading, spacing: 4) {
                        Text(preview.text ?? "")
                            .font(.system(size: 10, design: .monospaced))
                            .foregroundStyle(.primary.opacity(0.92))
                            .textSelection(.enabled)
                            .frame(maxWidth: .infinity, alignment: .leading)
                        if preview.truncated {
                            Text("… truncated to first 64 KB (open in Finder for full file)")
                                .font(.system(size: 9.5, design: .monospaced))
                                .foregroundStyle(.secondary)
                                .padding(.top, 4)
                        }
                    }
                    .padding(7)
                }
                .frame(height: 220)
                .background(Color.primary.opacity(0.045), in: RoundedRectangle(cornerRadius: 7))
                .overlay(
                    RoundedRectangle(cornerRadius: 7)
                        .strokeBorder(Color.primary.opacity(0.08), lineWidth: 0.75)
                )
            }

            HStack {
                Text("\(formatBytes(preview.file.sizeBytes))")
                if !preview.file.isImage {
                    Text("· \(preview.totalLines) lines")
                }
                Spacer()
                Text("Modified \(relativeAge(preview.file.modifiedAt)) ago")
            }
            .font(.system(size: 9, design: .monospaced))
            .foregroundStyle(.secondary)
        }
    }

    private var contextSummaryLine: String {
        let count = store.contextFiles.count
        let sizeStr = formatBytes(store.contextTotalBytes)
        if let ctx = store.snapshot?.context, ctx.budget_tokens > 0 {
            let winK = Double(ctx.window_tokens) / 1000.0
            let budK = Double(ctx.budget_tokens) / 1000.0
            return String(format: "KV %.1f/%.0fK · %d files (%@)", winK, budK, count, sizeStr)
        }
        return "\(count) files (\(sizeStr))"
    }

    private func iconName(for item: ContextFileItem) -> String {
        if item.isImage { return "photo" }
        switch item.category {
        case .notes: return "doc.text"
        case .log: return "clock.arrow.circlepath"
        case .sent: return "paperplane"
        case .frames: return "photo"
        case .all: return "doc"
        }
    }

    private func categoryTint(_ cat: ContextCategory) -> Color {
        switch cat {
        case .notes: return .blue
        case .log: return .orange
        case .sent: return .green
        case .frames: return .purple
        case .all: return .secondary
        }
    }

    private func shortPath(_ path: String) -> String {
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        if path.hasPrefix(home) {
            return "~" + path.dropFirst(home.count)
        }
        return path
    }

    private func formatBytes(_ bytes: Int64) -> String {
        if bytes < 1024 { return "\(bytes) B" }
        let kb = Double(bytes) / 1024.0
        if kb < 1024 { return String(format: "%.1f KB", kb) }
        return String(format: "%.1f MB", kb / 1024.0)
    }

    private func relativeAge(_ date: Date) -> String {
        let sec = max(0, Int(Date().timeIntervalSince(date)))
        if sec < 60 { return "\(sec)s" }
        let min = sec / 60
        if min < 60 { return "\(min)m" }
        let hr = min / 60
        if hr < 24 { return "\(hr)h" }
        return "\(hr / 24)d"
    }
}

private struct MetricRow: View {
    let icon: String
    let label: String
    let value: String
    let detail: String
    let tint: Color

    var body: some View {
        HStack(spacing: 6) {
            Circle()
                .fill(tint)
                .frame(width: 6, height: 6)
            Image(systemName: icon)
                .font(.system(size: 10))
                .foregroundStyle(tint.opacity(0.85))
                .frame(width: 12)
            Text(label)
                .font(.system(size: 11, weight: .medium))
                .foregroundStyle(.secondary)
                .frame(width: 58, alignment: .leading)
            Text(value)
                .font(.system(size: 11, weight: .semibold, design: .monospaced))
                .foregroundStyle(tint)
                .lineLimit(1)
            Spacer(minLength: 4)
            Text(detail)
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.secondary)
                .lineLimit(1)
                .truncationMode(.tail)
        }
    }
}

// MARK: - Top-Right Notification Card

struct NotificationPillView: View {
    let notification: HudNotification
    let onDismiss: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 6) {
                Image(systemName: "sparkles")
                    .font(.system(size: 11, weight: .semibold))
                    .foregroundStyle(.blue)
                Text(notification.title)
                    .font(.system(size: 12, weight: .semibold))
                WindowDragHandle()
                    .frame(maxWidth: .infinity, minHeight: 18)
                    .overlay(Image(systemName: "line.3.horizontal").font(.system(size: 9)).foregroundStyle(.tertiary).allowsHitTesting(false))
                Button(action: onDismiss) {
                    Image(systemName: "xmark")
                        .font(.system(size: 10, weight: .bold))
                        .foregroundStyle(.secondary)
                }
                .buttonStyle(.plain)
            }

            Text(notification.body)
                .font(.system(size: 12))
                .foregroundStyle(.primary.opacity(0.92))
                .fixedSize(horizontal: false, vertical: true)

            if let hint = notification.search_hint, !hint.isEmpty {
                HStack(spacing: 5) {
                    Image(systemName: "magnifyingglass")
                        .font(.system(size: 10))
                    Text("Try searching: \(hint)")
                        .font(.system(size: 11, weight: .medium))
                        .lineLimit(1)
                        .truncationMode(.tail)
                }
                .foregroundStyle(.blue)
                .padding(.horizontal, 8)
                .padding(.vertical, 4)
                .background(Color.blue.opacity(0.10), in: Capsule())
            }
        }
        .padding(.horizontal, 13)
        .padding(.vertical, 11)
        .frame(width: 300)
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 14, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 14, style: .continuous)
                .strokeBorder(Color.primary.opacity(0.14), lineWidth: 1)
        )
    }
}

// MARK: - Ask Box (one-off questions, under the notification card)

/// A question typed here goes straight to the running agent, which answers it ahead of its
/// background work. Kept in the notification panel so asking and being told share one place.
struct AskBoxView: View {
    @ObservedObject var store: HudStore
    @FocusState private var focused: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: 7) {
            HStack(spacing: 6) {
                Image(systemName: "bubble.left.and.text.bubble.right")
                    .font(.system(size: 10, weight: .semibold))
                    .foregroundStyle(.secondary)
                Text("Ask TinyJarvis")
                    .font(.system(size: 10, weight: .semibold))
                    .foregroundStyle(.secondary)
                WindowDragHandle()
                    .frame(maxWidth: .infinity, minHeight: 14)
                if store.askQuestion != nil {
                    Button(action: { store.clearAsk() }) {
                        Image(systemName: "xmark")
                            .font(.system(size: 9, weight: .bold))
                            .foregroundStyle(.tertiary)
                    }
                    .buttonStyle(.plain)
                    .help("Clear this question")
                }
            }

            HStack(spacing: 6) {
                TextField("One-off question…", text: $store.askDraft)
                    .textFieldStyle(.plain)
                    .font(.system(size: 11.5))
                    .focused($focused)
                    .onSubmit { store.submitAsk() }
                    .padding(.horizontal, 8)
                    .padding(.vertical, 5)
                    .background(Color.primary.opacity(0.06), in: RoundedRectangle(cornerRadius: 7))
                Button(action: { store.submitAsk() }) {
                    Image(systemName: store.askPending ? "hourglass" : "arrow.up.circle.fill")
                        .font(.system(size: 15))
                        .foregroundStyle(store.askDraft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                                         ? Color.secondary : Color.blue)
                }
                .buttonStyle(.plain)
                .disabled(store.askDraft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                .help("Ask the agent now")
            }

            if let question = store.askQuestion {
                VStack(alignment: .leading, spacing: 4) {
                    Text(question)
                        .font(.system(size: 10.5, weight: .medium))
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                    if let answer = store.askAnswer {
                        Text(answer)
                            .font(.system(size: 11.5))
                            .foregroundStyle(.primary.opacity(0.92))
                            .textSelection(.enabled)
                            .fixedSize(horizontal: false, vertical: true)
                    } else if store.askPending {
                        HStack(spacing: 5) {
                            ProgressView().controlSize(.small).scaleEffect(0.7)
                            Text("Thinking…").font(.system(size: 10.5)).foregroundStyle(.secondary)
                        }
                    }
                }
                .padding(.horizontal, 8)
                .padding(.vertical, 6)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(Color.blue.opacity(0.07), in: RoundedRectangle(cornerRadius: 8))
            }

            if let status = store.askStatus {
                Text(status)
                    .font(.system(size: 10))
                    .foregroundStyle(.orange)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
        .padding(.horizontal, 13)
        .padding(.vertical, 11)
        .frame(width: 300)
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 14, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 14, style: .continuous)
                .strokeBorder(Color.primary.opacity(0.14), lineWidth: 1)
        )
    }
}

/// The notification card when there is one, with the ask box always under it.
struct NotifyPanelView: View {
    @ObservedObject var store: HudStore
    let onDismiss: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            if let note = store.activeNotification {
                NotificationPillView(notification: note, onDismiss: onDismiss)
            }
            AskBoxView(store: store)
        }
    }
}

// MARK: - Non-activating Floating Panels & Menu Bar Controller

/// An explicit drag surface keeps tab/file clicks and text selection independent.
private struct WindowDragHandle: NSViewRepresentable {
    func makeNSView(context: Context) -> NSView { HandleView() }
    func updateNSView(_ nsView: NSView, context: Context) {}

    private final class HandleView: NSView {
        override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }
        override func resetCursorRects() { addCursorRect(bounds, cursor: .openHand) }
        override func mouseDown(with event: NSEvent) { window?.performDrag(with: event) }
        override init(frame frameRect: NSRect) {
            super.init(frame: frameRect)
            toolTip = "Drag to move panel"
        }
        convenience init() { self.init(frame: .zero) }
        required init?(coder: NSCoder) { fatalError("init(coder:) is not used") }
    }
}

/// A borderless `NSPanel` returns `false` from `canBecomeKey` by default, and SwiftUI
/// `Button`s inside an `NSHostingView` need key status before they will take a click.
/// Without this the tab bar and the file list look alive but never fire. `canBecomeMain`
/// stays `false` so clicking the HUD still does not steal focus from the user's app.
final class KeyableFloatingPanel: NSPanel {
    override var canBecomeKey: Bool { true }
    override var canBecomeMain: Bool { false }
}

/// Makes the *first* click land on the control instead of being spent activating the panel.
final class FirstMouseHostingView<Content: View>: NSHostingView<Content> {
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }

    required init(rootView: Content) { super.init(rootView: rootView) }

    @available(*, unavailable)
    required init?(coder: NSCoder) { fatalError("init(coder:) is not used") }
}

@MainActor
final class HudAppDelegate: NSObject, NSApplicationDelegate {
    private var instanceLockFD: Int32 = -1
    private var store: HudStore!
    private var statusItem: NSStatusItem!
    private var statusLine: NSMenuItem!
    private var debugPanel: NSPanel!
    private var notifyPanel: NSPanel!
    private var debugPositioned = false
    private var notifyPositioned = false
    private var displayedNotification: HudNotification?
    private var cancellables: Set<AnyCancellable> = []

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.accessory)

        let (stateURL, startDebug, memoryURL) = Self.parseArgs()
        // One HUD per state file. The OS releases the lock even after a crash.
        let lockURL = stateURL.standardizedFileURL.resolvingSymlinksInPath().appendingPathExtension("hud.lock")
        do {
            try FileManager.default.createDirectory(at: lockURL.deletingLastPathComponent(), withIntermediateDirectories: true)
        } catch {
            fputs("Cannot create HUD state directory: \(error)\n", stderr)
            NSApp.terminate(nil)
            return
        }
        instanceLockFD = open(lockURL.path, O_CREAT | O_RDWR, S_IRUSR | S_IWUSR)
        guard instanceLockFD >= 0, flock(instanceLockFD, LOCK_EX | LOCK_NB) == 0 else {
            fputs("A TinyJarvis HUD is already open for this state file, or its lock is unavailable.\n", stderr)
            NSApp.terminate(nil)
            return
        }
        store = HudStore(stateURL: stateURL, initialDebug: startDebug, memoryURL: memoryURL)

        setupMenuBar()
        setupDebugPanel()
        setupNotifyPanel()
        bindUpdates()
        syncWindows()
    }

    private static func parseArgs() -> (URL, Bool, URL?) {
        let args = CommandLine.arguments
        var path = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(".tinyjarvis/hud_state.json")
        var memory: URL? = nil
        var debug = false
        var i = 1
        while i < args.count {
            if args[i] == "--debug" {
                debug = true
            } else if args[i] == "--state", i + 1 < args.count {
                path = URL(fileURLWithPath: args[i + 1])
                i += 1
            } else if args[i] == "--memory", i + 1 < args.count {
                memory = URL(fileURLWithPath: args[i + 1])
                i += 1
            }
            i += 1
        }
        return (path, debug, memory)
    }

    private func makeFloatingPanel(content: NSView) -> NSPanel {
        let panel = KeyableFloatingPanel(
            contentRect: NSRect(x: 0, y: 0, width: 288, height: 165),
            styleMask: [.borderless, .nonactivatingPanel],
            backing: .buffered,
            defer: false
        )
        panel.becomesKeyOnlyIfNeeded = true
        panel.isOpaque = false
        panel.backgroundColor = .clear
        panel.hasShadow = true
        panel.level = .floating
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
        panel.hidesOnDeactivate = false
        panel.contentView = content
        return panel
    }

    private func setupDebugPanel() {
        let host = FirstMouseHostingView(rootView: DebugMetricsView(store: store))
        debugPanel = makeFloatingPanel(content: host)
        // Allow clicking tabs, files, and Finder button while staying non-activating.
        debugPanel.ignoresMouseEvents = false
    }

    private func setupNotifyPanel() {
        let host = NSHostingView(rootView: EmptyView())
        notifyPanel = makeFloatingPanel(content: host)
    }

    private func setupMenuBar() {
        statusItem = NSStatusBar.system.statusItem(withLength: NSStatusItem.squareLength)
        if let btn = statusItem.button {
            btn.image = NSImage(systemSymbolName: "sparkles", accessibilityDescription: "TinyJarvis")
        }
        let menu = NSMenu()
        // Live strategy readout, refreshed by refreshStatusItem() on every snapshot.
        statusLine = NSMenuItem(title: "TinyJarvis", action: nil, keyEquivalent: "")
        statusLine.isEnabled = false
        menu.addItem(statusLine)
        menu.addItem(.separator())
        let toggleDebug = NSMenuItem(title: "Toggle Debug Mode (Top-Left)", action: #selector(toggleDebugMode), keyEquivalent: "d")
        toggleDebug.target = self
        menu.addItem(toggleDebug)

        let openFolder = NSMenuItem(title: "Open Context Folder in Finder", action: #selector(openContextFolder), keyEquivalent: "o")
        openFolder.target = self
        menu.addItem(openFolder)

        let ask = NSMenuItem(title: "Ask TinyJarvis…", action: #selector(showAskBox), keyEquivalent: "k")
        ask.target = self
        menu.addItem(ask)

        let clearNote = NSMenuItem(title: "Dismiss Notification", action: #selector(dismissNote), keyEquivalent: "")
        clearNote.target = self
        menu.addItem(clearNote)

        let closePanels = NSMenuItem(title: "Close All Panels", action: #selector(closeAllPanels), keyEquivalent: "w")
        closePanels.target = self
        menu.addItem(closePanels)

        menu.addItem(.separator())
        let quitItem = NSMenuItem(title: "Quit TinyJarvis HUD", action: #selector(quitApp), keyEquivalent: "q")
        quitItem.target = self
        menu.addItem(quitItem)
        statusItem.menu = menu
    }

    private func bindUpdates() {
        store.$debugVisible
            .receive(on: RunLoop.main)
            .sink { [weak self] _ in self?.syncWindows() }
            .store(in: &cancellables)

        store.$snapshot
            .receive(on: RunLoop.main)
            .sink { [weak self] _ in self?.syncWindows() }
            .store(in: &cancellables)

        store.$dismissedNotificationId
            .receive(on: RunLoop.main)
            .sink { [weak self] _ in self?.syncWindows() }
            .store(in: &cancellables)

        // `@Published` fires in `willSet`, so the resize has to happen after the value lands:
        // one hop onto the main queue, not `receive(on:)` *and* a hop, which cost a tab switch
        // two runloop passes before the panel resized to match it.
        store.$activeTab
            .sink { [weak self] _ in
                DispatchQueue.main.async { self?.syncWindows() }
            }
            .store(in: &cancellables)

        store.$selectedPreview
            .sink { [weak self] _ in
                DispatchQueue.main.async { self?.syncWindows() }
            }
            .store(in: &cancellables)
    }

    /// The menu bar icon reflects the strategy the agent is actually running at.
    /// It used to be a static `sparkles` set once at launch and never touched again, so it
    /// could not show adaptation at all. Driven from `$snapshot` via `syncWindows()`.
    private func refreshStatusItem() {
        guard let btn = statusItem?.button else { return }
        let snap = store.snapshot
        let level = snap?.strategy.displayedLevel ?? 0
        let policyOff = snap?.strategy.enforced == false
        let (symbol, tint, label): (String, NSColor, String) = {
            guard snap != nil else { return ("sparkles", .secondaryLabelColor, "starting") }
            switch level {
            case 0: return ("bolt.fill", .systemGreen, "full burst")
            case 1: return ("leaf.fill", .systemTeal, "eco cruise")
            case 2: return ("pause.fill", .systemYellow, "paused")
            case 3: return ("arrow.down.right.and.arrow.up.left", .systemOrange, "trimming memory")
            default: return ("moon.zzz.fill", .systemRed, "unloaded")
            }
        }()
        let config = NSImage.SymbolConfiguration(paletteColors: [policyOff ? .systemPurple : tint])
        btn.image = NSImage(systemSymbolName: symbol, accessibilityDescription: label)?
            .withSymbolConfiguration(config)
        btn.toolTip = policyOff
            ? "TinyJarvis - policy OFF, pinned to \(snap?.strategy.displayedCode ?? "S0")"
            : "TinyJarvis - \(snap?.strategy.displayedCode ?? "") (\(label))"
        statusLine?.title = btn.toolTip ?? "TinyJarvis"
    }

    private func syncWindows() {
        refreshStatusItem()
        guard let screen = NSScreen.main ?? NSScreen.screens.first else { return }
        let vf = screen.visibleFrame
        let margin: CGFloat = 14

        // Top-Left Debug Mode Panel
        if store.debugVisible {
            let size = debugPanel.contentView?.fittingSize ?? NSSize(width: 288, height: 175)
            let origin = debugPositioned
                ? NSPoint(x: debugPanel.frame.minX, y: debugPanel.frame.maxY - size.height)
                : NSPoint(x: vf.minX + margin, y: vf.maxY - size.height - margin)
            debugPositioned = true
            let target = NSRect(origin: origin, size: size)
            // `setFrame(display:)` forces a full SwiftUI layout pass, and this runs on every
            // 2 Hz snapshot tick. Only touch the frame when it actually moved, or the panel
            // spends its time relaying out and drops the clicks and scrolls aimed at it.
            if !target.equalTo(debugPanel.frame) {
                debugPanel.setFrame(target, display: true)
            }
            if !debugPanel.isVisible {
                debugPanel.orderFrontRegardless()
            }
        } else {
            debugPanel.orderOut(nil)
        }

        // Top-Right Notification Panel: the card when there is one, the ask box underneath always.
        // The hosting view is built once and left to SwiftUI, which observes the store; only the
        // frame is tracked here, and only when the content actually changed height.
        if store.activeNotification != nil || store.askBoxVisible {
            if notifyPanel.contentView as? FirstMouseHostingView<NotifyPanelView> == nil {
                notifyPanel.contentView = FirstMouseHostingView(
                    rootView: NotifyPanelView(store: store) { [weak self] in
                        self?.store.dismissNotification()
                    })
            }
            if let host = notifyPanel.contentView {
                let size = host.fittingSize
                if size.height > 0, !size.equalTo(notifyPanel.frame.size) {
                    // Grow and shrink from the top edge, so the panel stays where the user put it.
                    let origin = notifyPositioned
                        ? NSPoint(x: notifyPanel.frame.minX, y: notifyPanel.frame.maxY - size.height)
                        : NSPoint(x: vf.maxX - size.width - margin, y: vf.maxY - size.height - margin)
                    notifyPositioned = true
                    notifyPanel.setFrame(NSRect(origin: origin, size: size), display: true)
                }
            }
            if !notifyPanel.isVisible { notifyPanel.orderFrontRegardless() }
        } else {
            notifyPanel.orderOut(nil)
        }
    }

    @objc private func toggleDebugMode() {
        store.debugVisible.toggle()
    }

    @objc private func closeAllPanels() {
        store.closeDebugPanel()
        store.closeNotifyPanel()
        syncWindows()
    }

    @objc private func showAskBox() {
        store.showAskBox()
        syncWindows()
        // The panel is non-activating, so bring the app forward once to let them start typing.
        NSApp.activate(ignoringOtherApps: true)
        notifyPanel.makeKeyAndOrderFront(nil)
    }

    @objc private func openContextFolder() {
        store.openMemoryFolderInFinder()
    }

    @objc private func dismissNote() {
        store.dismissNotification()
    }

    @objc private func quitApp() {
        NSApp.terminate(nil)
    }
}

@main
struct TinyJarvisHUDMain {
    static func main() {
        let app = NSApplication.shared
        let delegate = HudAppDelegate()
        app.delegate = delegate
        app.run()
    }
}
