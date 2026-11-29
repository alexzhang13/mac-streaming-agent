import Foundation
import Combine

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
    var agent_footprint_mb: Double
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
}

struct HudNotification: Codable, Equatable {
    var id: String
    var title: String
    var body: String
    var ts: Double
    var search_hint: String?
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
    var last_context: String
    var notification: HudNotification?
}

@MainActor
final class HudStore: ObservableObject {
    @Published var snapshot: HudSnapshot?
    @Published var debugVisible: Bool
    @Published var dismissedNotificationId: String?

    let stateURL: URL
    private var timer: Timer?
    private var cliForcedDebug: Bool

    init(stateURL: URL, initialDebug: Bool) {
        self.stateURL = stateURL
        self.debugVisible = initialDebug
        self.cliForcedDebug = initialDebug
        self.poll()
        self.timer = Timer.scheduledTimer(withTimeInterval: 0.5, repeats: true) { [weak self] _ in
            Task { @MainActor in
                self?.poll()
            }
        }
    }

    var activeNotification: HudNotification? {
        guard let n = snapshot?.notification else { return nil }
        if n.id == dismissedNotificationId { return nil }
        return n
    }

    func dismissNotification() {
        if let id = snapshot?.notification?.id {
            dismissedNotificationId = id
        }
    }

    func poll() {
        guard let data = try? Data(contentsOf: stateURL),
              let decoded = try? JSONDecoder().decode(HudSnapshot.self, from: data) else {
            return
        }
        self.snapshot = decoded
        if decoded.debug_mode && !cliForcedDebug {
            self.debugVisible = true
            self.cliForcedDebug = true
        }
    }
}
