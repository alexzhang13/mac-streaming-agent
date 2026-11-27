import Foundation

@main
enum Entry {
    static func main() {
        if CommandLine.arguments.contains("--once") {
            SampleOnce.run()
            return
        }
        MacProfilerApp.main()
    }
}
