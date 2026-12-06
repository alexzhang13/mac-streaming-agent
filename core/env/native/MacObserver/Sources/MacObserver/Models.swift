import Foundation

struct WindowBounds: Codable {
    let x: Double
    let y: Double
    let width: Double
    let height: Double
}

struct WindowInfo: Codable {
    let window_id: UInt32
    let pid: Int32
    let app_name: String
    let bundle_id: String
    let title: String
    let bounds: WindowBounds
    let is_frontmost: Bool
    let z_index: Int
    let on_screen: Bool
}

struct PermissionsResponse: Codable {
    let screen_recording: Bool
    let accessibility: Bool
    let frontmost_app: String?
    let frontmost_bundle_id: String?
}

struct HostActivitySnapshot: Codable {
    let timestamp: Double
    let idle_seconds: Double
    // Cumulative COUNTS of input events, never which keys. CGEventSource's counters need no
    // Accessibility grant, so the agent learns typing tempo without ever seeing a keystroke.
    let key_events: UInt64
    let click_events: UInt64
    let scroll_events: UInt64
    let frontmost: WindowInfo?
    let windows: [WindowInfo]
    let process_rss_bytes: UInt64
    let elapsed_ms: Double
}

struct AXSnapshot: Codable {
    let available: Bool
    let reason: String?
    let pid: Int32
    let focused_role: String?
    let title: String?
    let document_url: String?
    let text_blocks: [String]
    let node_count: Int
    let elapsed_ms: Double
}

struct OCRLine: Codable {
    let text: String
    let confidence: Float
    let x: Double
    let y: Double
    let width: Double
    let height: Double
}

struct OCRSnapshot: Codable {
    let window_id: UInt32
    let skipped_unchanged: Bool
    let dhash: String?
    let dhash_distance: Int?
    let image_width: Int
    let image_height: Int
    let recognition_level: String
    let text: String
    let lines: [OCRLine]
    let line_count: Int
    let char_count: Int
    let mean_confidence: Float
    let capture_ms: Double
    let dhash_ms: Double
    let ocr_ms: Double
    let total_ms: Double
    let process_rss_bytes: UInt64
    let saved_image_path: String?
    let error: String?
}

struct DaemonRequest: Codable {
    let cmd: String
    let window_id: UInt32?
    let pid: Int32?
    let level: String?
    let max_width: Int?
    let prev_dhash: String?
    let dhash_threshold: Int?
    let save_image: String?
    let save_max_width: Int?
    let save_jpeg_quality: Double?
    let file_path: String?
    let max_nodes: Int?
    let include_lines: Bool?
}

struct ErrorResponse: Codable {
    let error: String
}
