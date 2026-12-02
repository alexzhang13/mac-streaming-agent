// Render frames.json through desktop.html in an offscreen WKWebView and encode an H.264 MP4.
// Usage: make_video <desktop.html> <frames.json> <out.mp4> [png_dir]
import AppKit
import AVFoundation
import WebKit

let args = CommandLine.arguments
guard args.count >= 4 else {
    FileHandle.standardError.write("usage: make_video desktop.html frames.json out.mp4 [png_dir]\n".data(using: .utf8)!)
    exit(2)
}
let htmlURL = URL(fileURLWithPath: args[1])
let framesData = try! Data(contentsOf: URL(fileURLWithPath: args[2]))
let frames = try! JSONSerialization.jsonObject(with: framesData) as! [[String: Any]]
let outURL = URL(fileURLWithPath: args[3])
let pngDir: URL? = args.count > 4 ? URL(fileURLWithPath: args[4]) : nil
if let d = pngDir { try? FileManager.default.createDirectory(at: d, withIntermediateDirectories: true) }

let W = 1280, H = 800          // CSS points
let VW = 1920, VH = 1200       // video pixels
let fps: Int32 = 30

final class Renderer: NSObject, WKNavigationDelegate {
    let web: WKWebView
    var writer: AVAssetWriter!
    var input: AVAssetWriterInput!
    var adaptor: AVAssetWriterInputPixelBufferAdaptor!
    var t = CMTime.zero
    var idx = 0

    override init() {
        let cfg = WKWebViewConfiguration()
        web = WKWebView(frame: NSRect(x: 0, y: 0, width: W, height: H), configuration: cfg)
        super.init()
        web.navigationDelegate = self
        try? FileManager.default.removeItem(at: outURL)
        writer = try! AVAssetWriter(outputURL: outURL, fileType: .mp4)
        input = AVAssetWriterInput(mediaType: .video, outputSettings: [
            AVVideoCodecKey: AVVideoCodecType.h264, AVVideoWidthKey: VW, AVVideoHeightKey: VH,
            AVVideoCompressionPropertiesKey: [AVVideoAverageBitRateKey: 6_000_000, AVVideoMaxKeyFrameIntervalKey: 60],
        ])
        input.expectsMediaDataInRealTime = false
        adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: input, sourcePixelBufferAttributes: [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32ARGB,
            kCVPixelBufferWidthKey as String: VW, kCVPixelBufferHeightKey as String: VH,
        ])
        writer.add(input)
        writer.startWriting()
        writer.startSession(atSourceTime: .zero)
        web.loadFileURL(htmlURL, allowingReadAccessTo: htmlURL.deletingLastPathComponent())
    }

    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) { next() }

    func next() {
        if idx >= frames.count { finish(); return }
        let f = frames[idx]
        let state = try! JSONSerialization.data(withJSONObject: f["state"]!)
        let js = "render(\(String(data: state, encoding: .utf8)!)); 0"
        web.evaluateJavaScript(js) { _, err in
            if let err = err { print("js error at frame \(self.idx): \(err)") }
            // let layout settle for one runloop tick before snapshotting
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.05) { self.snap(duration: (f["dur"] as? Double) ?? 1.0) }
        }
    }

    func snap(duration: Double) {
        let sc = WKSnapshotConfiguration()
        sc.rect = NSRect(x: 0, y: 0, width: W, height: H)
        sc.snapshotWidth = NSNumber(value: VW / 2)  // points; backing scale 2 → VW pixels
        web.takeSnapshot(with: sc) { image, err in
            guard let image = image, let cg = image.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
                print("snapshot failed: \(String(describing: err))"); exit(1)
            }
            if let d = self.pngDir {
                let rep = NSBitmapImageRep(cgImage: cg)
                try? rep.representation(using: .png, properties: [:])?.write(to: d.appendingPathComponent(String(format: "f%04d.png", self.idx)))
            }
            self.append(cg, duration: duration)
            self.idx += 1
            if self.idx % 25 == 0 { print("frame \(self.idx)/\(frames.count)") }
            self.next()
        }
    }
    var pngDir: URL? { return pngDirGlobal }

    func append(_ cg: CGImage, duration: Double) {
        var pb: CVPixelBuffer?
        CVPixelBufferPoolCreatePixelBuffer(nil, adaptor.pixelBufferPool!, &pb)
        guard let buf = pb else { print("no pixel buffer"); exit(1) }
        CVPixelBufferLockBaseAddress(buf, [])
        let ctx = CGContext(data: CVPixelBufferGetBaseAddress(buf), width: VW, height: VH, bitsPerComponent: 8,
                            bytesPerRow: CVPixelBufferGetBytesPerRow(buf), space: CGColorSpaceCreateDeviceRGB(),
                            bitmapInfo: CGImageAlphaInfo.noneSkipFirst.rawValue)!
        ctx.interpolationQuality = .high
        ctx.draw(cg, in: CGRect(x: 0, y: 0, width: VW, height: VH))
        CVPixelBufferUnlockBaseAddress(buf, [])
        while !input.isReadyForMoreMediaData { RunLoop.current.run(until: Date().addingTimeInterval(0.01)) }
        adaptor.append(buf, withPresentationTime: t)
        t = CMTimeAdd(t, CMTime(seconds: duration, preferredTimescale: 600))
    }

    func finish() {
        input.markAsFinished()
        writer.endSession(atSourceTime: t)
        writer.finishWriting {
            print("wrote \(outURL.path) (\(String(format: "%.1f", self.t.seconds)) s, \(frames.count) frames)")
            exit(self.writer.status == .completed ? 0 : 1)
        }
    }
}

let pngDirGlobal = pngDir
let app = NSApplication.shared
app.setActivationPolicy(.prohibited)
let renderer = Renderer()
app.run()
