import AppKit
import Combine
import Foundation

struct HudMetrics: Codable {
    var system_power_w: Double?
    var cpu_power_w: Double?
    var gpu_power_w: Double?
    var mem_used_gib: Double
    var mem_total_gib: Double
    var compress_mbps: Double
    var swapout_mbps: Double
    var mem_bw_power_w: Double?
    var gpu_active_pct: Double?
    var die_temp_c: Double?
    var fan_pct: Double?
    var pcpu_active_pct: Double?
    var on_battery: Bool
    var battery_pct: Int?
    var agent_cpu_pct: Double?
    var agent_power_w: Double?
    var agent_footprint_mb: Double
    var swap_used_gib: Double?
    var pressure_level: Int?
    var gpu_pstate: Double?
    var fan_rpm: Double?
    var ecpu_active_pct: Double?
}

struct HudPressure: Codable {
    var gpu: Double
    var memory: Double
    var thermal: Double
    var cpu: Double
    var overall: Double
}

struct HudStrategy: Codable {
    var code: String
    var name: String
    var label: String
    var level: Int
    var duty_cycle: Double
    var capture_profile: String
    var reason: String
    var tok_s: Double?
    var enforced: Bool?
    var running: String?
    var paused: Bool?

    var displayedCode: String { running ?? code }
    /// True when the agent is taking no turns at all, so the HUD can say so instead of
    /// leaving a paused agent looking identical to a broken one.
    var isPaused: Bool { paused ?? false }
    var displayedLevel: Int {
        guard enforced == false else { return level }
        return 0 // full-blast pins S0 even when the policy recommends a lower capability
    }
}

struct HudNotification: Codable, Equatable {
    var id: String
    var title: String
    var body: String
    var ts: Double
    var search_hint: String?
}

struct HudEvidence: Codable {
    var captured_at: Double
    var text: String
}

struct HudNotificationRecord: Codable, Identifiable {
    var id: String
    var title: String
    var body: String
    var ts: Double
    var evidence: [HudEvidence]
}

struct HudContextInfo: Codable {
    var window_tokens: Int
    var budget_tokens: Int
    var cache_bytes: Int?
    var inbox_pending: Int
    var index_db: String?
}

struct HudCaptureStatus: Codable {
    var in_flight: Bool
    var running: Bool
    var queued: Int
    var dropped: Int
    var last_capture_ms: Double?
    var in_flight_age_s: Double?
    var observation_age_s: Double?
    var last_error: String?
    var last_capture_error: String?
}

struct HudSnapshot: Codable {
    var ts: Double
    var debug_mode: Bool
    var mode: String
    var chip: String
    var has_fan: Bool
    var metrics: HudMetrics
    var strategy: HudStrategy
    var pressure: HudPressure?
    var memory_root: String?
    var context: HudContextInfo?
    var capture: HudCaptureStatus?
    var last_context: String
    var notification: HudNotification?
    var notification_history: [HudNotificationRecord]?
    var notification_log: String?
    var control_dir: String?
    var ask_dir: String?
    var context_reset_id: String?
    var context_reset_error: String?
    var debug_tab: String?
}

enum DebugTab: String, CaseIterable, Identifiable {
    case metrics = "Metrics"
    case history = "History"
    case context = "Context"
    case notifications = "Sent"

    var id: String { rawValue }
}

enum ContextCategory: String, CaseIterable, Identifiable {
    case all = "All"
    case notes = "Notes"
    case log = "Log"
    case sent = "Sent"
    case frames = "Frames"

    var id: String { rawValue }
}

struct ContextFileItem: Identifiable, Equatable {
    let id: String          // relative path inside memory folder
    let name: String
    let relativePath: String
    let url: URL
    let category: ContextCategory
    let sizeBytes: Int64
    let modifiedAt: Date
    let isImage: Bool
    let isReadOnly: Bool
}

struct ContextPreview: Equatable {
    let file: ContextFileItem
    let text: String?
    let truncated: Bool
    let totalLines: Int
    let image: NSImage?
}

@MainActor
final class HudStore: ObservableObject {
    @Published var snapshot: HudSnapshot?
    @Published var debugVisible: Bool
    @Published var dismissedNotificationId: String?
    @Published var activeTab: DebugTab = .metrics
    @Published var metricHistory = MetricHistoryBuffer()
    @Published var selectedCategory: ContextCategory = .all
    @Published var contextFiles: [ContextFileItem] = []
    @Published var selectedPreview: ContextPreview?
    @Published var contextTotalBytes: Int64 = 0
    @Published var contextResetPending = false
    @Published var policyStatus: String?
    @Published var contextResetStatus: String?
    /// One-off questions typed into the notification panel.
    @Published var askDraft: String = ""
    @Published var askPending = false
    @Published var askQuestion: String?
    @Published var askAnswer: String?
    @Published var askStatus: String?
    private var askRequestID: String?
    private var askRequestedAt: Date?
    private var contextResetRequestID: String?
    private var contextResetRequestedAt: Date?

    let stateURL: URL
    private let cliMemoryURL: URL?
    private var timer: Timer?
    private var cliForcedDebug: Bool
    private var lastForcedTab: String?
    private var lastIndexScan: Date = .distantPast

    private static let imageExts: Set<String> = ["jpg", "jpeg", "png", "webp"]
    private static let previewMaxBytes = 64 * 1024
    private static let pinnedNames: [String: Int] = [
        "now.md": 0,
        "user.md": 1,
        "README.md": 2,
    ]

    init(stateURL: URL, initialDebug: Bool, memoryURL: URL? = nil) {
        self.stateURL = stateURL
        self.cliMemoryURL = memoryURL
        self.debugVisible = initialDebug
        self.cliForcedDebug = initialDebug
        self.poll()
        self.timer = Timer.scheduledTimer(withTimeInterval: 0.5, repeats: true) { [weak self] _ in
            Task { @MainActor in
                self?.poll()
            }
        }
    }

    var memoryRootURL: URL {
        if let raw = snapshot?.memory_root, !raw.isEmpty {
            return URL(fileURLWithPath: raw)
        }
        if let cliMemoryURL {
            return cliMemoryURL
        }
        return FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(".tinyjarvis/memory")
    }

    var filteredContextFiles: [ContextFileItem] {
        if selectedCategory == .all {
            return contextFiles
        }
        return contextFiles.filter { $0.category == selectedCategory }
    }

    var activeNotification: HudNotification? {
        guard let n = snapshot?.notification else { return nil }
        if n.id == dismissedNotificationId { return nil }
        return n
    }

    /// The ask box sits in the notification panel and stays there with nothing to report, so a
    /// question can be asked at any time. "Close All Panels" puts it away until asked for again.
    @Published var askBoxVisible = true

    func closeNotifyPanel() {
        dismissNotification()
        askBoxVisible = false
    }

    func showAskBox() {
        askBoxVisible = true
    }

    func closeDebugPanel() {
        // A later snapshot must not reopen a panel the user explicitly closed.
        cliForcedDebug = true
        debugVisible = false
    }

    func dismissNotification() {
        if let id = snapshot?.notification?.id {
            dismissedNotificationId = id
        }
    }

    func selectTab(_ tab: DebugTab) {
        activeTab = tab
        if tab == .context {
            refreshContextIndex(force: true)
        }
    }

    /// Turn the resource policy's enforcement on or off in the running agent.
    ///
    /// The strategy keeps being computed and reported either way, so the HUD still shows what
    /// the policy would do; only whether the agent obeys it changes.
    func setPolicyEnforcement(_ enforced: Bool) {
        guard let path = snapshot?.control_dir else { return }
        let directory = URL(fileURLWithPath: path)
        do {
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            try Data((enforced ? "on" : "off").utf8)
                .write(to: directory.appendingPathComponent("policy.request"), options: .atomic)
            policyStatus = enforced ? "Policy on — backing off under load" : "Policy off — full speed"
        } catch {
            policyStatus = "Could not change policy: \(error.localizedDescription)"
        }
    }

    func resetContext() {
        guard let path = snapshot?.control_dir else { return }
        let requestID = UUID().uuidString.lowercased()
        let directory = URL(fileURLWithPath: path)
        do {
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            try Data(requestID.utf8).write(to: directory.appendingPathComponent("reset-context.request"), options: .atomic)
            contextResetRequestID = requestID
            contextResetRequestedAt = Date()
            contextResetPending = true
            contextResetStatus = "Reset requested…"
        } catch {
            contextResetStatus = "Could not request reset: \(error.localizedDescription)"
        }
    }

    /// Hand a question to the running agent and wait for its answer.
    ///
    /// Same protocol as `python -m core.agent --ask`: the question is written to a `.partial`
    /// and renamed to `.question` so the agent never reads a half-written file, and the answer
    /// comes back as `<id>.answer`. The agent answers unthrottled and ahead of background work.
    func submitAsk() {
        let text = askDraft.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty else { return }
        guard let path = snapshot?.ask_dir else {
            askStatus = "Restart the agent to ask from here."
            return
        }
        guard snapshot?.mode == "llm" else {
            askStatus = "No model is loaded; start the agent with --with-llm."
            return
        }
        let requestID = UUID().uuidString.lowercased().prefix(8).description
        let directory = URL(fileURLWithPath: path)
        do {
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            let partial = directory.appendingPathComponent("\(requestID).partial")
            try Data(text.utf8).write(to: partial, options: .atomic)
            try FileManager.default.moveItem(at: partial, to: directory.appendingPathComponent("\(requestID).question"))
            askRequestID = requestID
            askRequestedAt = Date()
            askPending = true
            askQuestion = text
            askAnswer = nil
            askStatus = nil
            askDraft = ""
        } catch {
            askStatus = "Could not ask: \(error.localizedDescription)"
        }
    }

    func clearAsk() {
        askRequestID = nil
        askRequestedAt = nil
        askPending = false
        askQuestion = nil
        askAnswer = nil
        askStatus = nil
    }

    /// Pick up the answer the agent wrote, if it is there yet.
    private func pollAsk() {
        guard askPending, let requestID = askRequestID, let path = snapshot?.ask_dir else { return }
        let answer = URL(fileURLWithPath: path).appendingPathComponent("\(requestID).answer")
        if let data = try? Data(contentsOf: answer), let text = String(data: data, encoding: .utf8) {
            askAnswer = text.trimmingCharacters(in: .whitespacesAndNewlines)
            askPending = false
            askStatus = nil
            askRequestID = nil
            try? FileManager.default.removeItem(at: answer)
        } else if let at = askRequestedAt, Date().timeIntervalSince(at) > 180 {
            askPending = false
            askRequestID = nil
            askStatus = "No answer in 3 minutes. Is the agent still running?"
        }
    }

    func openMemoryFolderInFinder() {
        let root = memoryRootURL
        if FileManager.default.fileExists(atPath: root.path) {
            NSWorkspace.shared.open(root)
        } else {
            NSWorkspace.shared.open(root.deletingLastPathComponent())
        }
    }

    func revealInFinder(_ item: ContextFileItem) {
        NSWorkspace.shared.activateFileViewerSelecting([item.url])
    }

    func openPreview(for item: ContextFileItem) {
        if item.isImage {
            let img = NSImage(contentsOf: item.url)
            selectedPreview = ContextPreview(file: item, text: nil, truncated: false, totalLines: 0, image: img)
            return
        }
        guard let fh = try? FileHandle(forReadingFrom: item.url) else {
            selectedPreview = ContextPreview(
                file: item,
                text: "(Unable to read file)",
                truncated: false,
                totalLines: 0,
                image: nil
            )
            return
        }
        defer { try? fh.close() }
        let rawData = (try? fh.read(upToCount: Self.previewMaxBytes)) ?? Data()
        let truncated = item.sizeBytes > Int64(Self.previewMaxBytes)
        let text = String(data: rawData, encoding: .utf8)
            ?? String(decoding: rawData, as: UTF8.self)
        let lineCount = text.isEmpty ? 0 : text.components(separatedBy: .newlines).count
        selectedPreview = ContextPreview(
            file: item,
            text: text.isEmpty ? "(empty file)" : text,
            truncated: truncated,
            totalLines: lineCount,
            image: nil
        )
    }

    func closePreview() {
        selectedPreview = nil
    }

    func refreshContextIndex(force: Bool = false) {
        let now = Date()
        if !force && now.timeIntervalSince(lastIndexScan) < 2.0 {
            return
        }
        lastIndexScan = now

        let root = memoryRootURL.standardizedFileURL
        let fm = FileManager.default
        guard fm.fileExists(atPath: root.path) else {
            contextFiles = []
            contextTotalBytes = 0
            return
        }

        let keys: Set<URLResourceKey> = [.isRegularFileKey, .fileSizeKey, .contentModificationDateKey]
        guard let enumerator = fm.enumerator(
            at: root,
            includingPropertiesForKeys: Array(keys),
            options: [.skipsHiddenFiles]
        ) else {
            return
        }

        let rootPrefix = root.path.hasSuffix("/") ? root.path : root.path + "/"
        var items: [ContextFileItem] = []
        var total: Int64 = 0

        for case let fileURL as URL in enumerator {
            guard let vals = try? fileURL.resourceValues(forKeys: keys),
                  vals.isRegularFile == true else {
                continue
            }
            let stdPath = fileURL.standardizedFileURL.path
            let rel = stdPath.hasPrefix(rootPrefix)
                ? String(stdPath.dropFirst(rootPrefix.count))
                : fileURL.lastPathComponent
            let ext = fileURL.pathExtension.lowercased()
            let isImg = Self.imageExts.contains(ext)
            let size = Int64(vals.fileSize ?? 0)
            let mtime = vals.contentModificationDate ?? .distantPast
            let topDir = rel.split(separator: "/").first.map(String.init) ?? ""

            let category: ContextCategory
            let readOnly: Bool
            if topDir == "log" {
                category = .log
                readOnly = true
            } else if topDir == "sent" {
                category = .sent
                readOnly = true
            } else if topDir == "screenshots" || isImg {
                category = .frames
                readOnly = true
            } else {
                category = .notes
                readOnly = false
            }

            total += size
            items.append(
                ContextFileItem(
                    id: rel,
                    name: fileURL.lastPathComponent,
                    relativePath: rel,
                    url: fileURL,
                    category: category,
                    sizeBytes: size,
                    modifiedAt: mtime,
                    isImage: isImg,
                    isReadOnly: readOnly
                )
            )
        }

        items.sort { a, b in
            let pa = Self.pinnedNames[a.relativePath]
            let pb = Self.pinnedNames[b.relativePath]
            if let pa, let pb { return pa < pb }
            if pa != nil { return true }
            if pb != nil { return false }
            if a.modifiedAt != b.modifiedAt { return a.modifiedAt > b.modifiedAt }
            return a.relativePath < b.relativePath
        }

        contextFiles = items
        contextTotalBytes = total

        // Keep open preview fresh if the viewed file changed on disk
        if let open = selectedPreview {
            if let updated = items.first(where: { $0.id == open.file.id }) {
                if updated.modifiedAt != open.file.modifiedAt || updated.sizeBytes != open.file.sizeBytes {
                    openPreview(for: updated)
                }
            } else {
                selectedPreview = nil
            }
        }
    }

    func poll() {
        if let data = try? Data(contentsOf: stateURL),
           let decoded = try? JSONDecoder().decode(HudSnapshot.self, from: data) {
            self.snapshot = decoded
            if metricHistory.shouldAppend(at: decoded.ts) {
                metricHistory.append(MetricHistorySample(snapshot: decoded))
            }
            if let requestID = contextResetRequestID, decoded.context_reset_id == requestID {
                contextResetPending = false
                contextResetStatus = decoded.context_reset_error.map { "Reset failed: \($0)" }
                    ?? "Context reset. Saved memory kept."
                contextResetRequestID = nil
                contextResetRequestedAt = nil
            }
            if decoded.debug_mode && !cliForcedDebug {
                self.debugVisible = true
                self.cliForcedDebug = true
            }
            if let reqTab = decoded.debug_tab?.lowercased(), reqTab != lastForcedTab {
                lastForcedTab = reqTab
                if reqTab == "context" {
                    self.selectTab(.context)
                } else if reqTab == "metrics" {
                    self.selectTab(.metrics)
                } else if reqTab == "history" {
                    self.selectTab(.history)
                }
            }
        }
        if contextResetPending, let requestedAt = contextResetRequestedAt,
           Date().timeIntervalSince(requestedAt) > 15 {
            contextResetPending = false
            contextResetStatus = "Awaiting agent; reset is still queued."
        }
        pollAsk()
        if debugVisible && activeTab == .context {
            refreshContextIndex(force: false)
        }
    }
}
