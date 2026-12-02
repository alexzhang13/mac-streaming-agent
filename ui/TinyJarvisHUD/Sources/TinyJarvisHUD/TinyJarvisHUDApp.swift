import AppKit
import Combine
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
            } else {
                ContextViewerBody(store: store)
            }
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 10)
        .frame(width: store.activeTab == .metrics ? 288 : 396)
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 12, style: .continuous)
                .strokeBorder(Color.primary.opacity(0.12), lineWidth: 1)
        )
    }

    private var headerBar: some View {
        HStack(spacing: 6) {
            Circle()
                .fill(statusColor)
                .frame(width: 7, height: 7)
            Text("DEBUG MODE")
                .font(.system(size: 10, weight: .bold, design: .monospaced))
                .foregroundStyle(.secondary)
            Spacer()
            if let snap = store.snapshot {
                Text(snap.strategy.code)
                    .font(.system(size: 10, weight: .semibold, design: .monospaced))
                    .padding(.horizontal, 6)
                    .padding(.vertical, 2)
                    .background(statusColor.opacity(0.18))
                    .foregroundStyle(statusColor)
                    .clipShape(Capsule())
            }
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
                        Image(systemName: tab == .metrics ? "gauge.with.dots.needle.33percent" : "folder.fill")
                            .font(.system(size: 9, weight: .semibold))
                        Text(tab.rawValue)
                            .font(.system(size: 10, weight: active ? .semibold : .medium))
                        if tab == .context && !store.contextFiles.isEmpty {
                            Text("\(store.contextFiles.count)")
                                .font(.system(size: 9, weight: .semibold, design: .monospaced))
                                .foregroundStyle(.secondary)
                        }
                    }
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 4)
                    .background(
                        active ? Color.primary.opacity(0.11) : Color.clear,
                        in: RoundedRectangle(cornerRadius: 6, style: .continuous)
                    )
                    .foregroundStyle(active ? .primary : .secondary)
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
            let agentScore = clamp01(Double(snap.strategy.level) / 3.0)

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
                detail: snap.strategy.reason,
                tint: spectrumColor(agentScore)
            )
        } else {
            Text("Waiting for agent state…")
                .font(.system(size: 11, design: .monospaced))
                .foregroundStyle(.secondary)
        }
    }

    private var statusColor: Color {
        guard let lvl = store.snapshot?.strategy.level else { return .secondary }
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
                Spacer()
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

// MARK: - Non-activating Floating Panels & Menu Bar Controller

@MainActor
final class HudAppDelegate: NSObject, NSApplicationDelegate {
    private var store: HudStore!
    private var statusItem: NSStatusItem!
    private var debugPanel: NSPanel!
    private var notifyPanel: NSPanel!
    private var cancellables: Set<AnyCancellable> = []

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.accessory)

        let (stateURL, startDebug, memoryURL) = Self.parseArgs()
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
        let panel = NSPanel(
            contentRect: NSRect(x: 0, y: 0, width: 288, height: 165),
            styleMask: [.borderless, .nonactivatingPanel],
            backing: .buffered,
            defer: false
        )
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
        let host = NSHostingView(rootView: DebugMetricsView(store: store))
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
        let toggleDebug = NSMenuItem(title: "Toggle Debug Mode (Top-Left)", action: #selector(toggleDebugMode), keyEquivalent: "d")
        toggleDebug.target = self
        menu.addItem(toggleDebug)

        let openFolder = NSMenuItem(title: "Open Context Folder in Finder", action: #selector(openContextFolder), keyEquivalent: "o")
        openFolder.target = self
        menu.addItem(openFolder)

        let clearNote = NSMenuItem(title: "Dismiss Notification", action: #selector(dismissNote), keyEquivalent: "")
        clearNote.target = self
        menu.addItem(clearNote)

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

        store.$activeTab
            .receive(on: RunLoop.main)
            .sink { [weak self] _ in
                DispatchQueue.main.async { self?.syncWindows() }
            }
            .store(in: &cancellables)

        store.$selectedPreview
            .receive(on: RunLoop.main)
            .sink { [weak self] _ in
                DispatchQueue.main.async { self?.syncWindows() }
            }
            .store(in: &cancellables)
    }

    private func syncWindows() {
        guard let screen = NSScreen.main ?? NSScreen.screens.first else { return }
        let vf = screen.visibleFrame
        let margin: CGFloat = 14

        // Top-Left Debug Mode Panel
        if store.debugVisible {
            let size = debugPanel.contentView?.fittingSize ?? NSSize(width: 288, height: 175)
            let origin = NSPoint(x: vf.minX + margin, y: vf.maxY - size.height - margin)
            debugPanel.setFrame(NSRect(origin: origin, size: size), display: true)
            debugPanel.orderFrontRegardless()
        } else {
            debugPanel.orderOut(nil)
        }

        // Top-Right Notification Panel
        if let note = store.activeNotification {
            let view = NotificationPillView(notification: note) { [weak self] in
                self?.store.dismissNotification()
            }
            let host = NSHostingView(rootView: view)
            notifyPanel.contentView = host
            let size = host.fittingSize
            let origin = NSPoint(x: vf.maxX - size.width - margin, y: vf.maxY - size.height - margin)
            notifyPanel.setFrame(NSRect(origin: origin, size: size), display: true)
            notifyPanel.orderFrontRegardless()
        } else {
            notifyPanel.orderOut(nil)
        }
    }

    @objc private func toggleDebugMode() {
        store.debugVisible.toggle()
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
