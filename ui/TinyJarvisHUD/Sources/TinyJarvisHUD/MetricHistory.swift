import Foundation

/// Numeric telemetry only. Retaining a sample never retains a screenshot, note or notification.
struct MetricHistorySample: Equatable {
    let timestamp: TimeInterval
    let values: [String: Double]

    init(timestamp: TimeInterval, values: [String: Double]) {
        self.timestamp = timestamp
        self.values = values.filter { $0.value.isFinite }
    }

    init(snapshot s: HudSnapshot) {
        let m = s.metrics
        var v: [String: Double] = [
            "power.system": m.system_power_w ?? .nan, "power.cpu": m.cpu_power_w ?? .nan,
            "power.gpu": m.gpu_power_w ?? .nan, "power.bus": m.mem_bw_power_w ?? .nan,
            "memory.used": m.mem_used_gib, "memory.total": m.mem_total_gib,
            "memory.headroom": max(0, m.mem_total_gib - m.mem_used_gib),
            "memory.swap": m.swap_used_gib ?? .nan,
            "flow.compress": m.compress_mbps, "flow.swapout": m.swapout_mbps,
            "cpu.p": m.pcpu_active_pct ?? .nan, "cpu.e": m.ecpu_active_pct ?? .nan,
            "gpu.active": m.gpu_active_pct ?? .nan, "gpu.pstate": m.gpu_pstate ?? .nan,
            "thermal.die": m.die_temp_c ?? .nan,
            "fan.rpm": m.fan_rpm ?? .nan, "fan.percent": m.fan_pct ?? .nan,
            "battery.percent": m.battery_pct.map(Double.init) ?? .nan,
            "battery.source": m.on_battery ? 1 : 0,
            "memory.pressure": m.pressure_level.map(Double.init) ?? .nan,
            "agent.memory": m.agent_footprint_mb, "agent.cpu": m.agent_cpu_pct ?? .nan,
            "agent.tps": s.strategy.tok_s ?? .nan, "policy.duty": s.strategy.duty_cycle * 100,
        ]
        if let p = s.pressure {
            v.merge(["pressure.cpu": p.cpu * 100, "pressure.gpu": p.gpu * 100,
                     "pressure.memory": p.memory * 100, "pressure.thermal": p.thermal * 100,
                     "pressure.overall": p.overall * 100]) { _, new in new }
        }
        if let c = s.context {
            v["agent.context"] = Double(c.window_tokens)
            v["agent.budget"] = Double(c.budget_tokens)
            v["agent.kv"] = c.cache_bytes.map { Double($0) / 1_048_576 }
            v["agent.pending"] = Double(c.inbox_pending)
        }
        self.init(timestamp: s.ts, values: v)
    }
}

struct MetricHistoryBuffer {
    static let retention: TimeInterval = 30 * 60
    static let capacity = 3601
    private(set) var samples: [MetricHistorySample] = []

    func shouldAppend(at timestamp: TimeInterval) -> Bool {
        guard timestamp.isFinite else { return false }
        guard let last = samples.last else { return true }
        return timestamp < last.timestamp || timestamp - last.timestamp >= 0.5
    }

    @discardableResult
    mutating func append(_ sample: MetricHistorySample) -> Bool {
        guard shouldAppend(at: sample.timestamp) else { return false }
        if let last = samples.last, sample.timestamp < last.timestamp { samples.removeAll(keepingCapacity: true) }
        samples.append(sample)
        let cutoff = sample.timestamp - Self.retention
        let expired = samples.prefix { $0.timestamp < cutoff }.count
        if expired > 0 { samples.removeFirst(expired) }
        if samples.count > Self.capacity { samples.removeFirst(samples.count - Self.capacity) }
        return true
    }

    mutating func clear() { samples.removeAll(keepingCapacity: true) }
}

struct MetricPlotPoint: Equatable {
    let timestamp: TimeInterval
    let value: Double
}

/// Break lines at unavailable readings or sensing gaps. Min/max buckets preserve visible spikes.
func metricPlotSegments(_ samples: [MetricHistorySample], key: String, limit: Int = 160) -> [[MetricPlotPoint]] {
    var segments: [[MetricPlotPoint]] = []
    var current: [MetricPlotPoint] = []
    func finish() {
        if !current.isEmpty { segments.append(current); current = [] }
    }
    for sample in samples {
        guard let value = sample.values[key] else { finish(); continue }
        if let previous = current.last, sample.timestamp - previous.timestamp > 3 { finish() }
        current.append(MetricPlotPoint(timestamp: sample.timestamp, value: value))
    }
    finish()
    return segments.map { points in
        guard points.count > limit else { return points }
        let stride = max(1, Int(ceil(Double(points.count) / Double(max(2, limit / 2)))))
        var kept = [points[0]]
        for index in Swift.stride(from: 0, to: points.count, by: stride) {
            let bucket = points[index..<min(index + stride, points.count)]
            let extremes = [bucket.min { $0.value < $1.value }!, bucket.max { $0.value < $1.value }!]
                .sorted { $0.timestamp < $1.timestamp }
            for point in extremes where kept.last?.timestamp != point.timestamp { kept.append(point) }
        }
        if kept.last?.timestamp != points.last!.timestamp { kept.append(points.last!) }
        return kept
    }
}
