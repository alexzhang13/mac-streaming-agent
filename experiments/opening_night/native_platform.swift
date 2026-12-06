// A source-only native demo window. The actual TinyJarvis HUD is a separate app.
import AppKit
import WebKit

final class DemoDelegate: NSObject, NSApplicationDelegate, NSWindowDelegate {
    var window: NSWindow!
    var advanceURL: URL?
    func applicationDidFinishLaunching(_ notification: Notification) {
        let menu = NSMenu()
        let appItem = NSMenuItem()
        menu.addItem(appItem)
        let submenu = NSMenu()
        submenu.addItem(withTitle: "Quit Opening Night", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        appItem.submenu = submenu
        let sceneItem = NSMenuItem()
        sceneItem.title = "Scenario"
        let sceneMenu = NSMenu(title: "Scenario")
        let next = NSMenuItem(title: "Next Scene", action: #selector(nextScene), keyEquivalent: "n")
        next.target = self
        sceneMenu.addItem(next)
        sceneItem.submenu = sceneMenu
        menu.addItem(sceneItem)
        NSApp.mainMenu = menu
        window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 1000, height: 740),
                          styleMask: [.titled, .closable, .miniaturizable, .resizable],
                          backing: .buffered, defer: false)
        window.title = "Opening Night — Demo Platform"
        window.delegate = self
        let web = WKWebView(frame: window.contentView!.bounds)
        web.autoresizingMask = [.width, .height]
        window.contentView = web
        let url = URL(string: CommandLine.arguments.dropFirst().first ?? "http://127.0.0.1:8765/workspace")!
        guard url.host == "127.0.0.1", url.scheme == "http" else { fatalError("Local source workspace only") }
        var endpoint = URLComponents(url: url, resolvingAgainstBaseURL: false)!
        endpoint.path = "/api/advance"
        endpoint.query = nil
        advanceURL = endpoint.url
        web.load(URLRequest(url: url))
        window.center()
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }
    @objc func nextScene() {
        guard let advanceURL else { return }
        var request = URLRequest(url: advanceURL)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = Data("{}".utf8)
        URLSession.shared.dataTask(with: request).resume()
    }
    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }
}
let app = NSApplication.shared
let delegate = DemoDelegate()
app.delegate = delegate
app.setActivationPolicy(.regular)
app.run()
