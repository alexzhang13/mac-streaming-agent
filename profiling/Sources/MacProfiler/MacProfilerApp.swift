import AppKit
import SwiftUI

struct MacProfilerApp: App {
    @State private var model = ProfilerModel()

    init() {
        NSApplication.shared.setActivationPolicy(.regular)
    }

    var body: some Scene {
        Window("Mac Profiler", id: "profiler") {
            ContentView(model: model)
                .onAppear {
                    NSApp.activate()
                    model.start()
                }
        }
        .defaultSize(width: 1220, height: 820)
        .windowResizability(.automatic)
    }
}
