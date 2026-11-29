import AppKit
import Foundation
import WebKit

// Usage: swift svg2png.swift <input.svg> <output.png> <width> <height>
guard CommandLine.arguments.count >= 5,
      let width = Double(CommandLine.arguments[3]),
      let height = Double(CommandLine.arguments[4]) else {
    fputs("Usage: svg2png <input.svg> <output.png> <width> <height>\n", stderr)
    exit(1)
}

let svgPath = CommandLine.arguments[1]
let pngPath = CommandLine.arguments[2]
let svgText = try String(contentsOfFile: svgPath, encoding: .utf8)

let app = NSApplication.shared
app.setActivationPolicy(.prohibited)

class Renderer: NSObject, WKNavigationDelegate {
    let webView: WKWebView
    let outPath: String
    let size: NSSize

    init(svg: String, outPath: String, width: Double, height: Double) {
        self.outPath = outPath
        self.size = NSSize(width: width, height: height)
        let config = WKWebViewConfiguration()
        self.webView = WKWebView(frame: NSRect(origin: .zero, size: size), configuration: config)
        super.init()
        self.webView.navigationDelegate = self
        let html = """
        <!doctype html>
        <html>
        <head><style>
        html, body { margin: 0; padding: 0; width: \(Int(width))px; height: \(Int(height))px; overflow: hidden; background: transparent; }
        svg { display: block; width: \(Int(width))px; height: \(Int(height))px; }
        </style></head>
        <body>\(svg)</body>
        </html>
        """
        self.webView.loadHTMLString(html, baseURL: nil)
    }

    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        let snapConfig = WKSnapshotConfiguration()
        snapConfig.rect = NSRect(origin: .zero, size: self.size)
        snapConfig.snapshotWidth = NSNumber(value: Int(self.size.width * 2))
        webView.takeSnapshot(with: snapConfig) { image, error in
            if let error = error {
                fputs("Snapshot error: \(error)\n", stderr)
                exit(1)
            }
            guard let image = image,
                  let tiff = image.tiffRepresentation,
                  let rep = NSBitmapImageRep(data: tiff),
                  let png = rep.representation(using: .png, properties: [:]) else {
                fputs("PNG encode error\n", stderr)
                exit(1)
            }
            do {
                try png.write(to: URL(fileURLWithPath: self.outPath))
                exit(0)
            } catch {
                fputs("Write error: \(error)\n", stderr)
                exit(1)
            }
        }
    }
}

let renderer = Renderer(svg: svgText, outPath: pngPath, width: width, height: height)
_ = renderer
app.run()
