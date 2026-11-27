import Foundation

enum Format {
    static func percent(_ value: Double) -> String {
        String(format: "%.0f%%", value * 100)
    }

    /// Memory sizes. 1024-based, matching the byte counts the Mach APIs return.
    static func bytes(_ value: Double) -> String {
        let units = ["B", "KB", "MB", "GB", "TB"]
        var magnitude = abs(value)
        var unit = 0
        while magnitude >= 1024, unit < units.count - 1 {
            magnitude /= 1024
            unit += 1
        }
        let sign = value < 0 ? "-" : ""
        if unit == 0 {
            return "\(sign)\(Int(magnitude)) \(units[unit])"
        }
        let digits = magnitude >= 100 ? 0 : 1
        return String(format: "%@%.\(digits)f %@", sign, magnitude, units[unit])
    }

    static func bytes(_ value: UInt64) -> String {
        bytes(Double(value))
    }

    static func rate(_ bytesPerSecond: Double) -> String {
        bytes(bytesPerSecond) + "/s"
    }

    /// Bandwidth uses decimal GB/s, the unit GPU memory figures are quoted in.
    static func gigabytesPerSecond(_ bytesPerSecond: Double) -> String {
        let gigabytes = bytesPerSecond / 1e9
        if gigabytes >= 100 { return String(format: "%.0f GB/s", gigabytes) }
        if gigabytes >= 10 { return String(format: "%.1f GB/s", gigabytes) }
        return String(format: "%.2f GB/s", gigabytes)
    }

    static func duration(_ seconds: Double) -> String {
        let magnitude = abs(seconds)
        let sign = seconds < 0 ? "-" : ""
        if magnitude < 1e-6 {
            return String(format: "%@%.0f ns", sign, magnitude * 1e9)
        }
        if magnitude < 1e-3 {
            return String(format: "%@%.0f µs", sign, magnitude * 1e6)
        }
        if magnitude < 1 {
            return String(format: "%@%.2f ms", sign, magnitude * 1e3)
        }
        return String(format: "%@%.2f s", sign, seconds)
    }

    static func idle(_ seconds: Double) -> String {
        if seconds < 1 { return "just now" }
        if seconds < 60 { return String(format: "%.0fs", seconds) }
        if seconds < 3600 { return String(format: "%.0fm %.0fs", seconds / 60, seconds.truncatingRemainder(dividingBy: 60)) }
        return String(format: "%.1fh", seconds / 3600)
    }

    static func thermal(_ state: ProcessInfo.ThermalState) -> String {
        switch state {
        case .nominal: return "Nominal"
        case .fair: return "Fair"
        case .serious: return "Serious"
        case .critical: return "Critical"
        @unknown default: return "Unknown"
        }
    }
}
