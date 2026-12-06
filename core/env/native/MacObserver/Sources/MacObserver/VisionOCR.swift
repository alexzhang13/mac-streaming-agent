import CoreGraphics
import Foundation
import ImageIO
import ScreenCaptureKit
import UniformTypeIdentifiers
import Vision

enum VisionOCR {
    /// Compute a 64-bit perceptual difference hash (dHash) over a 9x8 grayscale downscale.
    static func computeDHash(_ image: CGImage) -> UInt64 {
        let width = 9
        let height = 8
        var pixels = [UInt8](repeating: 0, count: width * height)
        let colorSpace = CGColorSpaceCreateDeviceGray()
        guard let ctx = CGContext(
            data: &pixels,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: width,
            space: colorSpace,
            bitmapInfo: CGImageAlphaInfo.none.rawValue
        ) else {
            return 0
        }
        ctx.interpolationQuality = .low
        ctx.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))

        var hash: UInt64 = 0
        var bit: UInt64 = 0
        for row in 0..<height {
            let rowOffset = row * width
            for col in 0..<8 {
                if pixels[rowOffset + col] > pixels[rowOffset + col + 1] {
                    hash |= (1 << bit)
                }
                bit += 1
            }
        }
        return hash
    }

    static func hexString(_ hash: UInt64) -> String {
        String(format: "%016llx", hash)
    }

    static func hammingDistance(_ aHex: String, _ b: UInt64) -> Int? {
        guard let a = UInt64(aHex, radix: 16) else { return nil }
        return (a ^ b).nonzeroBitCount
    }

    static func captureWindowImage(windowID: UInt32, maxWidth: Int) async throws -> CGImage {
        let content = try await SCShareableContent.excludingDesktopWindows(true, onScreenWindowsOnly: true)
        guard let target = content.windows.first(where: { $0.windowID == windowID }) else {
            throw NSError(
                domain: "MacObserver",
                code: 404,
                userInfo: [NSLocalizedDescriptionKey: "Window \(windowID) not found in SCShareableContent"]
            )
        }

        let filter = SCContentFilter(desktopIndependentWindow: target)
        let config = SCStreamConfiguration()
        config.showsCursor = false
        config.scalesToFit = true

        let srcW = max(1, Int(target.frame.width * 2)) // Retina 2x nominal backing
        let srcH = max(1, Int(target.frame.height * 2))
        if maxWidth > 0 && srcW > maxWidth {
            let scale = Double(maxWidth) / Double(srcW)
            config.width = maxWidth
            config.height = max(1, Int(Double(srcH) * scale))
        } else {
            config.width = srcW
            config.height = srcH
        }

        return try await SCScreenshotManager.captureImage(
            contentFilter: filter,
            configuration: config
        )
    }

    static func runVisionOCR(
        image: CGImage,
        level: String
    ) throws -> (text: String, lines: [OCRLine], meanConfidence: Float) {
        let request = VNRecognizeTextRequest()
        if level == "accurate" {
            request.recognitionLevel = .accurate
            request.usesLanguageCorrection = true
        } else {
            request.recognitionLevel = .fast
            request.usesLanguageCorrection = false
        }
        request.minimumTextHeight = 0.0

        let handler = VNImageRequestHandler(cgImage: image, options: [:])
        try handler.perform([request])

        let observations = request.results ?? []
        var rawLines: [OCRLine] = []
        rawLines.reserveCapacity(observations.count)

        var confSum: Float = 0
        for obs in observations {
            guard let top = obs.topCandidates(1).first else { continue }
            let trimmed = top.string.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else { continue }
            let box = obs.boundingBox
            // Convert Vision normalized coords (bottom-left origin) to top-left origin.
            let topY = 1.0 - Double(box.origin.y + box.size.height)
            rawLines.append(OCRLine(
                text: trimmed,
                confidence: top.confidence,
                x: round4(Double(box.origin.x)),
                y: round4(topY),
                width: round4(Double(box.size.width)),
                height: round4(Double(box.size.height))
            ))
            confSum += top.confidence
        }

        let meanConf: Float = rawLines.isEmpty ? 0.0 : (confSum / Float(rawLines.count))
        let reconstructed = reconstructReadingOrder(rawLines)
        return (reconstructed, rawLines, meanConf)
    }

    /// Group bounding boxes into visual horizontal lines and sort top-to-bottom, left-to-right.
    private static func reconstructReadingOrder(_ items: [OCRLine]) -> String {
        guard !items.isEmpty else { return "" }
        let sortedByY = items.sorted { a, b in
            let ca = a.y + a.height * 0.5
            let cb = b.y + b.height * 0.5
            return ca < cb
        }

        var rows: [[OCRLine]] = []
        var rowCenters: [Double] = []
        var rowHeights: [Double] = []

        for item in sortedByY {
            let centerY = item.y + item.height * 0.5
            var placed = false
            if let lastCenter = rowCenters.last, let lastHeight = rowHeights.last {
                let tol = max(0.006, 0.55 * min(item.height, lastHeight))
                if abs(centerY - lastCenter) <= tol {
                    rows[rows.count - 1].append(item)
                    let count = Double(rows[rows.count - 1].count)
                    rowCenters[rowCenters.count - 1] = (lastCenter * (count - 1) + centerY) / count
                    rowHeights[rowHeights.count - 1] = max(lastHeight, item.height)
                    placed = true
                }
            }
            if !placed {
                rows.append([item])
                rowCenters.append(centerY)
                rowHeights.append(item.height)
            }
        }

        var outputLines: [String] = []
        outputLines.reserveCapacity(rows.count)
        for row in rows {
            let ordered = row.sorted { $0.x < $1.x }
            var line = ""
            var prevEndX: Double? = nil
            for box in ordered {
                if let prev = prevEndX {
                    let gap = box.x - prev
                    line += gap > 0.035 ? "  |  " : " "
                }
                line += box.text
                prevEndX = box.x + box.width
            }
            outputLines.append(line)
        }
        return outputLines.joined(separator: "\n")
    }

    static func saveImage(
        _ image: CGImage,
        to path: String,
        maxWidth: Int = 0,
        jpegQuality: Double = 0.75
    ) -> (path: String, width: Int, height: Int)? {
        let toSave = downscaleIfNeeded(image, maxWidth: maxWidth)
        let url = URL(fileURLWithPath: path)
        try? FileManager.default.createDirectory(
            at: url.deletingLastPathComponent(),
            withIntermediateDirectories: true
        )
        let ext = url.pathExtension.lowercased()
        let isJPEG = (ext == "jpg" || ext == "jpeg")
        let uti = (isJPEG ? UTType.jpeg.identifier : UTType.png.identifier) as CFString
        guard let dest = CGImageDestinationCreateWithURL(url as CFURL, uti, 1, nil) else {
            return nil
        }
        if isJPEG {
            let clamped = min(1.0, max(0.1, jpegQuality))
            let opts: [CFString: Any] = [kCGImageDestinationLossyCompressionQuality: clamped]
            CGImageDestinationAddImage(dest, toSave, opts as CFDictionary)
        } else {
            CGImageDestinationAddImage(dest, toSave, nil)
        }
        guard CGImageDestinationFinalize(dest) else { return nil }
        return (path, toSave.width, toSave.height)
    }

    static func captureAndOCR(
        windowID: UInt32,
        level: String = "fast",
        maxWidth: Int = 1440,
        prevDHash: String? = nil,
        dhashThreshold: Int = 4,
        saveImagePath: String? = nil,
        saveMaxWidth: Int = 0,
        saveJpegQuality: Double = 0.75,
        includeLines: Bool = false
    ) async -> OCRSnapshot {
        let totalStart = DispatchTime.now().uptimeNanoseconds

        guard CGPreflightScreenCaptureAccess() else {
            return errorSnapshot(
                windowID: windowID,
                level: level,
                totalStart: totalStart,
                message: "screen_recording_permission_denied"
            )
        }

        let image: CGImage
        let captureMs: Double
        do {
            let capStart = DispatchTime.now().uptimeNanoseconds
            image = try await captureWindowImage(windowID: windowID, maxWidth: maxWidth)
            captureMs = elapsedMs(capStart)
        } catch {
            return errorSnapshot(
                windowID: windowID,
                level: level,
                totalStart: totalStart,
                message: "capture_failed: \(error.localizedDescription)"
            )
        }

        let hashStart = DispatchTime.now().uptimeNanoseconds
        let dhashVal = computeDHash(image)
        let dhashHex = hexString(dhashVal)
        let dhashDist = prevDHash.flatMap { hammingDistance($0, dhashVal) }
        let dhashMs = elapsedMs(hashStart)

        if let dist = dhashDist, dist <= dhashThreshold {
            return OCRSnapshot(
                window_id: windowID,
                skipped_unchanged: true,
                dhash: dhashHex,
                dhash_distance: dist,
                image_width: image.width,
                image_height: image.height,
                recognition_level: level,
                text: "",
                lines: [],
                line_count: 0,
                char_count: 0,
                mean_confidence: 0,
                capture_ms: round2(captureMs),
                dhash_ms: round2(dhashMs),
                ocr_ms: 0,
                total_ms: round2(elapsedMs(totalStart)),
                process_rss_bytes: WindowInspector.currentFootprintBytes(),
                saved_image_path: nil,
                error: nil
            )
        }

        let savedInfo = saveImagePath.flatMap {
            saveImage(image, to: $0, maxWidth: saveMaxWidth, jpegQuality: saveJpegQuality)
        }
        let savedPath = savedInfo?.path
        let outW = savedInfo?.width ?? image.width
        let outH = savedInfo?.height ?? image.height

        if level == "off" {
            return OCRSnapshot(
                window_id: windowID,
                skipped_unchanged: false,
                dhash: dhashHex,
                dhash_distance: dhashDist,
                image_width: outW,
                image_height: outH,
                recognition_level: level,
                text: "",
                lines: [],
                line_count: 0,
                char_count: 0,
                mean_confidence: 0,
                capture_ms: round2(captureMs),
                dhash_ms: round2(dhashMs),
                ocr_ms: 0,
                total_ms: round2(elapsedMs(totalStart)),
                process_rss_bytes: WindowInspector.currentFootprintBytes(),
                saved_image_path: savedPath,
                error: nil
            )
        }

        do {
            let ocrStart = DispatchTime.now().uptimeNanoseconds
            let (text, lines, meanConf) = try runVisionOCR(image: image, level: level)
            let ocrMs = elapsedMs(ocrStart)
            return OCRSnapshot(
                window_id: windowID,
                skipped_unchanged: false,
                dhash: dhashHex,
                dhash_distance: dhashDist,
                image_width: outW,
                image_height: outH,
                recognition_level: level,
                text: text,
                lines: includeLines ? lines : [],
                line_count: lines.count,
                char_count: text.count,
                mean_confidence: (meanConf * 1000).rounded() / 1000,
                capture_ms: round2(captureMs),
                dhash_ms: round2(dhashMs),
                ocr_ms: round2(ocrMs),
                total_ms: round2(elapsedMs(totalStart)),
                process_rss_bytes: WindowInspector.currentFootprintBytes(),
                saved_image_path: savedPath,
                error: nil
            )
        } catch {
            return errorSnapshot(
                windowID: windowID,
                level: level,
                totalStart: totalStart,
                message: "ocr_failed: \(error.localizedDescription)"
            )
        }
    }

    static func ocrFile(path: String, level: String = "fast", maxWidth: Int = 0, includeLines: Bool = false) -> OCRSnapshot {
        let totalStart = DispatchTime.now().uptimeNanoseconds
        let url = URL(fileURLWithPath: path)
        let loadStart = DispatchTime.now().uptimeNanoseconds
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
              let rawImg = CGImageSourceCreateImageAtIndex(src, 0, nil) else {
            return errorSnapshot(windowID: 0, level: level, totalStart: totalStart, message: "image_load_failed")
        }
        let image = downscaleIfNeeded(rawImg, maxWidth: maxWidth)
        let captureMs = elapsedMs(loadStart)

        let hashStart = DispatchTime.now().uptimeNanoseconds
        let dhashHex = hexString(computeDHash(image))
        let dhashMs = elapsedMs(hashStart)

        do {
            let ocrStart = DispatchTime.now().uptimeNanoseconds
            let (text, lines, meanConf) = try runVisionOCR(image: image, level: level)
            let ocrMs = elapsedMs(ocrStart)
            return OCRSnapshot(
                window_id: 0,
                skipped_unchanged: false,
                dhash: dhashHex,
                dhash_distance: nil,
                image_width: image.width,
                image_height: image.height,
                recognition_level: level,
                text: text,
                lines: includeLines ? lines : [],
                line_count: lines.count,
                char_count: text.count,
                mean_confidence: (meanConf * 1000).rounded() / 1000,
                capture_ms: round2(captureMs),
                dhash_ms: round2(dhashMs),
                ocr_ms: round2(ocrMs),
                total_ms: round2(elapsedMs(totalStart)),
                process_rss_bytes: WindowInspector.currentFootprintBytes(),
                saved_image_path: nil,
                error: nil
            )
        } catch {
            return errorSnapshot(windowID: 0, level: level, totalStart: totalStart, message: "ocr_failed: \(error.localizedDescription)")
        }
    }

    private static func downscaleIfNeeded(_ image: CGImage, maxWidth: Int) -> CGImage {
        guard maxWidth > 0 && image.width > maxWidth else { return image }
        let scale = Double(maxWidth) / Double(image.width)
        let newW = maxWidth
        let newH = max(1, Int(Double(image.height) * scale))
        guard let cs = image.colorSpace ?? CGColorSpace(name: CGColorSpace.sRGB),
              let ctx = CGContext(
                  data: nil,
                  width: newW,
                  height: newH,
                  bitsPerComponent: 8,
                  bytesPerRow: 0,
                  space: cs,
                  bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
              ) else {
            return image
        }
        ctx.interpolationQuality = .medium
        ctx.draw(image, in: CGRect(x: 0, y: 0, width: newW, height: newH))
        return ctx.makeImage() ?? image
    }

    private static func errorSnapshot(windowID: UInt32, level: String, totalStart: UInt64, message: String) -> OCRSnapshot {
        OCRSnapshot(
            window_id: windowID,
            skipped_unchanged: false,
            dhash: nil,
            dhash_distance: nil,
            image_width: 0,
            image_height: 0,
            recognition_level: level,
            text: "",
            lines: [],
            line_count: 0,
            char_count: 0,
            mean_confidence: 0,
            capture_ms: 0,
            dhash_ms: 0,
            ocr_ms: 0,
            total_ms: round2(elapsedMs(totalStart)),
            process_rss_bytes: WindowInspector.currentFootprintBytes(),
            saved_image_path: nil,
            error: message
        )
    }

    private static func elapsedMs(_ t0: UInt64) -> Double {
        Double(DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000.0
    }

    private static func round2(_ v: Double) -> Double {
        (v * 100).rounded() / 100
    }

    private static func round4(_ v: Double) -> Double {
        (v * 10000).rounded() / 10000
    }
}
