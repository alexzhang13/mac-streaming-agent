import AppKit
import Combine
import SwiftUI

// MARK: - Top-Left Debug Mode HUD (ONLY the 5 essential live metrics)

struct DebugMetricsView: View {
    @ObservedObject var store: HudStore

    var body: some View {
        VStack(alignment: .leading, spacing: 7) {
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

            Divider().opacity(0.35)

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
        .padding(.horizontal, 12)
        .padding(.vertical, 10)
        .frame(width: 288)
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 12, style: .continuous)
                .strokeBorder(Color.primary.opacity(0.12), lineWidth: 1)
        )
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

        let (stateURL, startDebug) = Self.parseArgs()
        store = HudStore(stateURL: stateURL, initialDebug: startDebug)

        setupMenuBar()
        setupDebugPanel()
        setupNotifyPanel()
        bindUpdates()
        syncWindows()
    }

    private static func parseArgs() -> (URL, Bool) {
        let args = CommandLine.arguments
        var path = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(".macjarvis/hud_state.json")
        var debug = false
        var i = 1
        while i < args.count {
            if args[i] == "--debug" {
                debug = true
            } else if args[i] == "--state", i + 1 < args.count {
                path = URL(fileURLWithPath: args[i + 1])
                i += 1
            }
            i += 1
        }
        return (path, debug)
    }

    private func makeFloatingPanel(content: NSView) -> NSPanel {
        let panel = NSPanel(
            contentRect: NSRect(x: 0, y: 0, width: 280, height: 140),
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
        debugPanel.ignoresMouseEvents = true
    }

    private func setupNotifyPanel() {
        let host = NSHostingView(rootView: EmptyView())
        notifyPanel = makeFloatingPanel(content: host)
    }

    private func setupMenuBar() {
        statusItem = NSStatusBar.system.statusItem(withLength: NSStatusItem.squareLength)
        if let btn = statusItem.button {
            btn.image = NSImage(systemSymbolName: "sparkles", accessibilityDescription: "MacJarvis")
        }
        let menu = NSMenu()
        let toggleDebug = NSMenuItem(title: "Toggle Debug Mode (Top-Left)", action: #selector(toggleDebugMode), keyEquivalent: "d")
        toggleDebug.target = self
        menu.addItem(toggleDebug)

        let clearNote = NSMenuItem(title: "Dismiss Notification", action: #selector(dismissNote), keyEquivalent: "")
        clearNote.target = self
        menu.addItem(clearNote)

        menu.addItem(.separator())
        let quitItem = NSMenuItem(title: "Quit MacJarvis HUD", action: #selector(quitApp), keyEquivalent: "q")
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
    }

    private func syncWindows() {
        guard let screen = NSScreen.main ?? NSScreen.screens.first else { return }
        let vf = screen.visibleFrame
        let margin: CGFloat = 14

        // Top-Left Debug Mode Panel
        if store.debugVisible {
            let size = debugPanel.contentView?.fittingSize ?? NSSize(width: 268, height: 155)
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

    @objc private func dismissNote() {
        store.dismissNotification()
    }

    @objc private func quitApp() {
        NSApp.terminate(nil)
    }
}

@main
struct MacJarvisHUDMain {
    static func main() {
        let app = NSApplication.shared
        let delegate = HudAppDelegate()
        app.delegate = delegate
        app.run()
    }
}
