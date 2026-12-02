import AppKit
import SwiftUI

struct ScriptStep: Codable {
    var at_s: Double
    var page: String
    var heading: String
    var body: String
    var badge: String?
}

struct FakePage: Identifiable {
    let id: String
    let icon: String
    let title: String
}

private let kSidebarPages: [FakePage] = [
    FakePage(id: "Architecture Notes", icon: "doc.text", title: "Architecture Notes"),
    FakePage(id: "Debug Log — MLX Crash", icon: "exclamationmark.triangle", title: "Debug Log — MLX Crash"),
    FakePage(id: "Memory Budget", icon: "memorychip", title: "Memory Budget"),
    FakePage(id: "Release Checklist", icon: "checklist", title: "Release Checklist"),
]

@MainActor
final class WorkspaceModel: ObservableObject {
    @Published var activePage: String = "Architecture Notes"
    @Published var heading: String = "TinyJarvis Design Notes"
    @Published var displayedText: String = ""
    @Published var statusBadge: String = "Typing..."
    @Published var elapsedSeconds: Double = 0.0

    private var steps: [ScriptStep]
    private var nextStepIdx: Int = 0
    private var fullTargetText: String = ""
    private var revealChars: Int = 0
    private let startTime = CACurrentMediaTime()
    private var lastFrameT = CACurrentMediaTime()
    private var uiTimer: Timer?
    private let totalDuration: Double
    var onPageChange: ((String) -> Void)?

    init(steps: [ScriptStep], duration: Double) {
        self.steps = steps.sorted { $0.at_s < $1.at_s }
        self.totalDuration = duration
        startLoops()
    }

    private func startLoops() {
        // 60 Hz UI loop measures real main-thread frame pacing jitter while simulating typing.
        lastFrameT = CACurrentMediaTime()
        uiTimer = Timer.scheduledTimer(withTimeInterval: 1.0 / 60.0, repeats: true) { [weak self] _ in
            Task { @MainActor in
                self?.onTick()
            }
        }
    }

    private func onTick() {
        let now = CACurrentMediaTime()
        let frameMs = (now - lastFrameT) * 1000.0
        lastFrameT = now
        elapsedSeconds = now - startTime

        // Advance scripted steps
        while nextStepIdx < steps.count && elapsedSeconds >= steps[nextStepIdx].at_s {
            let step = steps[nextStepIdx]
            nextStepIdx += 1
            activePage = step.page
            heading = step.heading
            fullTargetText = step.body
            statusBadge = step.badge ?? "Editing"
            onPageChange?("\(step.page) — FakeNotion")
            // Reveal full text quickly so OCR captures every planted fact cleanly
            revealChars = min(fullTargetText.count, max(120, (fullTargetText.count * 3) / 4))
            displayedText = String(fullTargetText.prefix(revealChars))
            emitJSON([
                "event": "step",
                "t": round(elapsedSeconds * 100) / 100,
                "page": activePage,
                "heading": heading,
            ])
        }

        // Smooth simulated typing (~8 chars per frame until caught up)
        if revealChars < fullTargetText.count {
            revealChars = min(fullTargetText.count, revealChars + 6)
            displayedText = String(fullTargetText.prefix(revealChars))
        }

        // Emit UI frame latency ~10 times/sec (sampled) so stdout stays lightweight
        if Int(elapsedSeconds * 60) % 6 == 0 {
            emitJSON([
                "event": "ui_frame",
                "t": round(elapsedSeconds * 1000) / 1000,
                "frame_ms": round(frameMs * 1000) / 1000,
                "page": activePage,
            ])
        }

        if elapsedSeconds >= totalDuration {
            uiTimer?.invalidate()
            emitJSON(["event": "done", "t": round(elapsedSeconds * 100) / 100])
            NSApp.terminate(nil)
        }
    }
}

func emitJSON(_ dict: [String: Any]) {
    if let data = try? JSONSerialization.data(withJSONObject: dict),
       let line = String(data: data, encoding: .utf8) {
        print(line)
        fflush(stdout)
    }
}

struct FakeNotionView: View {
    @ObservedObject var model: WorkspaceModel

    var body: some View {
        HStack(spacing: 0) {
            // Notion-style left sidebar
            VStack(alignment: .leading, spacing: 8) {
                HStack(spacing: 8) {
                    RoundedRectangle(cornerRadius: 6)
                        .fill(Color.indigo)
                        .frame(width: 22, height: 22)
                        .overlay(Text("N").font(.system(size: 13, weight: .bold)).foregroundStyle(.white))
                    Text("Research Workspace")
                        .font(.system(size: 14, weight: .semibold))
                }
                .padding(.bottom, 10)

                Text("PAGES")
                    .font(.system(size: 11, weight: .semibold))
                    .foregroundStyle(.secondary)

                ForEach(kSidebarPages) { page in
                    HStack(spacing: 8) {
                        Image(systemName: page.icon)
                            .font(.system(size: 12))
                        Text(page.title)
                            .font(.system(size: 13, weight: model.activePage == page.id ? .semibold : .regular))
                            .lineLimit(1)
                    }
                    .padding(.horizontal, 8)
                    .padding(.vertical, 6)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(
                        model.activePage == page.id
                            ? Color.accentColor.opacity(0.16)
                            : Color.clear,
                        in: RoundedRectangle(cornerRadius: 6)
                    )
                }

                Spacer()

                HStack(spacing: 6) {
                    Circle().fill(Color.green).frame(width: 8, height: 8)
                    Text(model.statusBadge)
                        .font(.system(size: 12, design: .monospaced))
                        .foregroundStyle(.secondary)
                }
            }
            .padding(16)
            .frame(width: 225)
            .background(Color(nsColor: .windowBackgroundColor))

            Divider()

            // Main clean high-contrast document canvas (optimal for Retina Vision OCR)
            VStack(alignment: .leading, spacing: 14) {
                HStack {
                    Text("Research Workspace  /  \(model.activePage)")
                        .font(.system(size: 13))
                        .foregroundStyle(.secondary)
                    Spacer()
                    Text(String(format: "t=%.1fs", model.elapsedSeconds))
                        .font(.system(size: 12, design: .monospaced))
                        .foregroundStyle(.secondary)
                }

                Text(model.heading)
                    .font(.system(size: 26, weight: .bold))
                    .foregroundStyle(.primary)

                // Distinct per-page Notion-style callout banner (realistic visual diversity)
                HStack(spacing: 10) {
                    Image(systemName: pageIcon)
                        .font(.system(size: 15, weight: .semibold))
                        .foregroundStyle(.white)
                        .frame(width: 28, height: 28)
                        .background(pageAccent, in: RoundedRectangle(cornerRadius: 6))
                    Text("\(model.activePage)  •  \(model.statusBadge)")
                        .font(.system(size: 14, weight: .semibold))
                    Spacer()
                }
                .padding(10)
                .background(pageAccent.opacity(0.14), in: RoundedRectangle(cornerRadius: 8))

                Divider()

                Text(model.displayedText)
                    .font(.system(size: 16, weight: .regular))
                    .lineSpacing(6)
                    .foregroundStyle(.primary)
                    .frame(maxWidth: .infinity, alignment: .leading)

                Spacer()
            }
            .padding(28)
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .background(Color(nsColor: .textBackgroundColor))
        }
        .frame(width: 860, height: 580)
    }

    private var pageAccent: Color {
        switch model.activePage {
        case "Architecture Notes": return .blue
        case "Debug Log — MLX Crash": return .red
        case "Memory Budget": return .orange
        default: return .green
        }
    }

    private var pageIcon: String {
        switch model.activePage {
        case "Architecture Notes": return "doc.text"
        case "Debug Log — MLX Crash": return "exclamationmark.triangle"
        case "Memory Budget": return "memorychip"
        default: return "checklist"
        }
    }
}

@MainActor
final class FakeNotionDelegate: NSObject, NSApplicationDelegate {
    private var window: NSWindow!
    private var model: WorkspaceModel!

    func applicationDidFinishLaunching(_ notification: Notification) {
        // Accessory policy avoids stealing Cmd+Tab / focus aggressively while still creating a real CGWindow.
        NSApp.setActivationPolicy(.accessory)

        let (scriptPath, duration) = Self.parseArgs()
        let steps = Self.loadSteps(path: scriptPath)
        model = WorkspaceModel(steps: steps, duration: duration)

        let view = FakeNotionView(model: model)
        let host = NSHostingView(rootView: view)

        let rect = NSRect(x: 160, y: 180, width: 860, height: 580)
        window = NSWindow(
            contentRect: rect,
            styleMask: [.titled, .closable, .resizable],
            backing: .buffered,
            defer: false
        )
        window.title = "Architecture Notes — FakeNotion"
        window.contentView = host
        window.isReleasedWhenClosed = false
        window.orderFrontRegardless()
        model.onPageChange = { [weak self] newTitle in
            self?.window.title = newTitle
        }

        emitJSON([
            "event": "ready",
            "window_id": window.windowNumber,
            "pid": ProcessInfo.processInfo.processIdentifier,
            "title": window.title,
        ])
    }

    private static func parseArgs() -> (String?, Double) {
        let args = CommandLine.arguments
        var script: String? = nil
        var duration: Double = 30.0
        var i = 1
        while i < args.count {
            if args[i] == "--script", i + 1 < args.count {
                script = args[i + 1]
                i += 1
            } else if args[i] == "--duration", i + 1 < args.count {
                duration = Double(args[i + 1]) ?? 30.0
                i += 1
            }
            i += 1
        }
        return (script, duration)
    }

    private static func loadSteps(path: String?) -> [ScriptStep] {
        if let p = path,
           let data = try? Data(contentsOf: URL(fileURLWithPath: p)),
           let decoded = try? JSONDecoder().decode([ScriptStep].self, from: data) {
            return decoded
        }
        return [
            ScriptStep(
                at_s: 0.0,
                page: "Architecture Notes",
                heading: "StreamingLLM & Adaptive Yield Spec",
                body: """
                Core invariant: never degrade foreground responsiveness on 24 GB unified memory.

                1. StreamingLLM keeps 4 attention sink tokens and rotates surviving KV keys with a negative RoPE offset on eviction.
                2. Target reaction latency for instant pause yield is under 30 milliseconds on Apple Silicon.
                """,
                badge: "Writing notes"
            )
        ]
    }
}

@main
struct FakeNotionMain {
    static func main() {
        let app = NSApplication.shared
        let delegate = FakeNotionDelegate()
        app.delegate = delegate
        app.run()
    }
}
