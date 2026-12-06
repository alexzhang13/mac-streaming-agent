import AppKit
import ApplicationServices
import CoreGraphics
import Darwin
import Foundation

enum WindowInspector {
    static func currentFootprintBytes() -> UInt64 {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size) / 4
        let kr = withUnsafeMutablePointer(to: &info) { ptr in
            ptr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { intPtr in
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), intPtr, &count)
            }
        }
        return kr == KERN_SUCCESS ? info.phys_footprint : 0
    }

    static func checkPermissions() -> PermissionsResponse {
        let front = NSWorkspace.shared.frontmostApplication
        return PermissionsResponse(
            screen_recording: CGPreflightScreenCaptureAccess(),
            accessibility: AXIsProcessTrusted(),
            frontmost_app: front?.localizedName,
            frontmost_bundle_id: front?.bundleIdentifier
        )
    }

    static func idleSeconds() -> Double {
        let secs = CGEventSource.secondsSinceLastEventType(
            .combinedSessionState,
            eventType: CGEventType(rawValue: ~0)!
        )
        return secs.isFinite && secs >= 0 ? secs : 0.0
    }

    /// Cumulative count of one event type this session. Content is never read: this is the
    /// number of events, not their identity, and needs no Accessibility permission. Keystrokes
    /// that matter are read later off the rendered screen by OCR, which cannot see a password
    /// field because macOS draws bullets there rather than characters.
    static func eventCount(_ type: CGEventType) -> UInt64 {
        // Measured 2026-12-03 in the long-lived daemon: .leftMouseDown, .rightMouseDown and
        // .scrollWheel all advance between snapshots, but .keyDown is frozen at whatever it read
        // first. Keystroke-derived data is gated behind Input Monitoring even as a bare count,
        // so key_events is reported but must not be trusted as a rate. What the user typed is
        // read off the rendered screen by OCR instead, which cannot see a password field.
        UInt64(CGEventSource.counterForEventType(.hidSystemState, eventType: type))
    }

    static func snapshot() -> HostActivitySnapshot {
        let t0 = DispatchTime.now().uptimeNanoseconds
        let frontApp = NSWorkspace.shared.frontmostApplication
        let frontPid = frontApp?.processIdentifier ?? -1

        var pidToBundle: [Int32: String] = [:]
        var pidToName: [Int32: String] = [:]
        for app in NSWorkspace.shared.runningApplications {
            pidToBundle[app.processIdentifier] = app.bundleIdentifier ?? ""
            pidToName[app.processIdentifier] = app.localizedName ?? ""
        }

        let rawList = CGWindowListCopyWindowInfo(
            [.optionOnScreenOnly, .excludeDesktopElements],
            kCGNullWindowID
        ) as? [[String: Any]] ?? []

        var windows: [WindowInfo] = []
        var zIndex = 0
        for entry in rawList {
            guard let layer = entry[kCGWindowLayer as String] as? Int, layer == 0 else {
                continue
            }
            guard let wid = entry[kCGWindowNumber as String] as? UInt32 else {
                continue
            }
            let pid = Int32(entry[kCGWindowOwnerPID as String] as? Int ?? 0)
            let ownerName = (entry[kCGWindowOwnerName as String] as? String)
                ?? pidToName[pid]
                ?? "Unknown"
            let bundleId = pidToBundle[pid] ?? ""
            let title = (entry[kCGWindowName as String] as? String) ?? ""
            let onScreen = (entry[kCGWindowIsOnscreen as String] as? Bool) ?? true

            let boundsDict = entry[kCGWindowBounds as String] as? [String: Any] ?? [:]
            let bounds = WindowBounds(
                x: boundsDict["X"] as? Double ?? 0,
                y: boundsDict["Y"] as? Double ?? 0,
                width: boundsDict["Width"] as? Double ?? 0,
                height: boundsDict["Height"] as? Double ?? 0
            )
            // Skip tiny utility overlays or zero-sized helper windows
            if bounds.width < 80 || bounds.height < 60 {
                continue
            }

            let info = WindowInfo(
                window_id: wid,
                pid: pid,
                app_name: ownerName,
                bundle_id: bundleId,
                title: title,
                bounds: bounds,
                is_frontmost: pid == frontPid,
                z_index: zIndex,
                on_screen: onScreen
            )
            windows.append(info)
            zIndex += 1
        }

        // Frontmost window is the highest z-order window belonging to frontPid,
        // falling back to the top-most normal window if frontApp has no layer-0 window.
        let frontWindow = windows.first(where: { $0.is_frontmost }) ?? windows.first

        let elapsedMs = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000.0
        return HostActivitySnapshot(
            timestamp: Date().timeIntervalSince1970,
            idle_seconds: idleSeconds(),
            key_events: eventCount(.keyDown),
            click_events: eventCount(.leftMouseDown) + eventCount(.rightMouseDown),
            scroll_events: eventCount(.scrollWheel),
            frontmost: frontWindow,
            windows: windows,
            process_rss_bytes: currentFootprintBytes(),
            elapsed_ms: (elapsedMs * 100).rounded() / 100
        )
    }
}
