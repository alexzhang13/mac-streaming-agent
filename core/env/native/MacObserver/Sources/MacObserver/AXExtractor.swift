import ApplicationServices
import Foundation

enum AXExtractor {
    private static let interestingRoles: Set<String> = [
        "AXStaticText",
        "AXTextArea",
        "AXTextField",
        "AXHeading",
        "AXLink",
        "AXWebArea",
        "AXCell",
        "AXDocument",
        "AXMenuItem",
        "AXButton",
    ]

    static func extract(pid: Int32, maxNodes: Int = 250, timeoutMs: Double = 50.0) -> AXSnapshot {
        let t0 = DispatchTime.now().uptimeNanoseconds
        guard AXIsProcessTrusted() else {
            return AXSnapshot(
                available: false,
                reason: "accessibility_not_trusted",
                pid: pid,
                focused_role: nil,
                title: nil,
                document_url: nil,
                text_blocks: [],
                node_count: 0,
                elapsed_ms: elapsedSince(t0)
            )
        }

        let appElement = AXUIElementCreateApplication(pid)
        AXUIElementSetMessagingTimeout(appElement, 0.05)

        var windowRef: CFTypeRef?
        let err = AXUIElementCopyAttributeValue(appElement, kAXFocusedWindowAttribute as CFString, &windowRef)
        guard err == .success, let windowObj = windowRef else {
            return AXSnapshot(
                available: true,
                reason: "no_focused_window_\(err.rawValue)",
                pid: pid,
                focused_role: nil,
                title: nil,
                document_url: nil,
                text_blocks: [],
                node_count: 0,
                elapsed_ms: elapsedSince(t0)
            )
        }

        let window = windowObj as! AXUIElement
        let title = copyString(window, kAXTitleAttribute as CFString)
        let documentURL = copyString(window, kAXDocumentAttribute as CFString)
            ?? copyString(window, "AXURL" as CFString)

        var focusedRole: String? = nil
        var focusedRef: CFTypeRef?
        if AXUIElementCopyAttributeValue(appElement, kAXFocusedUIElementAttribute as CFString, &focusedRef) == .success,
           let focusedEl = focusedRef {
            focusedRole = copyString(focusedEl as! AXUIElement, kAXRoleAttribute as CFString)
        }

        // Bounded BFS traversal to avoid freezing on giant DOM/Electron trees
        var queue: [(AXUIElement, Int)] = [(window, 0)]
        var head = 0
        var visited = 0
        var textBlocks: [String] = []
        var seenText: Set<String> = []
        let maxDepth = 12
        var totalChars = 0
        let maxChars = 16_000

        while head < queue.count && visited < maxNodes && totalChars < maxChars {
            if elapsedSince(t0) > timeoutMs {
                break
            }
            let (node, depth) = queue[head]
            head += 1
            visited += 1

            let role = copyString(node, kAXRoleAttribute as CFString) ?? ""
            if interestingRoles.contains(role) {
                for attr in [kAXValueAttribute as CFString, kAXTitleAttribute as CFString, kAXDescriptionAttribute as CFString] {
                    if let val = copyString(node, attr) {
                        let cleaned = val.trimmingCharacters(in: .whitespacesAndNewlines)
                        if cleaned.count >= 2 && !seenText.contains(cleaned) {
                            seenText.insert(cleaned)
                            let clipped = cleaned.count > 2000 ? String(cleaned.prefix(2000)) : cleaned
                            textBlocks.append(clipped)
                            totalChars += clipped.count
                        }
                    }
                }
            }

            if depth < maxDepth {
                var childrenRef: CFTypeRef?
                if AXUIElementCopyAttributeValue(node, kAXChildrenAttribute as CFString, &childrenRef) == .success,
                   let children = childrenRef as? [AXUIElement] {
                    for child in children.prefix(40) {
                        queue.append((child, depth + 1))
                    }
                }
            }
        }

        return AXSnapshot(
            available: true,
            reason: nil,
            pid: pid,
            focused_role: focusedRole,
            title: title,
            document_url: documentURL,
            text_blocks: textBlocks,
            node_count: visited,
            elapsed_ms: (elapsedSince(t0) * 100).rounded() / 100
        )
    }

    private static func copyString(_ element: AXUIElement, _ attr: CFString) -> String? {
        var value: CFTypeRef?
        let err = AXUIElementCopyAttributeValue(element, attr, &value)
        guard err == .success, let value else { return nil }
        if let str = value as? String {
            return str
        }
        if let url = value as? URL {
            return url.absoluteString
        }
        return nil
    }

    private static func elapsedSince(_ t0: UInt64) -> Double {
        Double(DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000.0
    }
}
