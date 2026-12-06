import Foundation

let encoder: JSONEncoder = {
    let e = JSONEncoder()
    e.outputFormatting = [.withoutEscapingSlashes]
    return e
}()

func emitJSON<T: Encodable>(_ value: T) {
    if let data = try? encoder.encode(value), let str = String(data: data, encoding: .utf8) {
        print(str)
        fflush(stdout)
    }
}

func argValue(_ args: [String], _ flag: String) -> String? {
    guard let idx = args.firstIndex(of: flag), idx + 1 < args.count else { return nil }
    return args[idx + 1]
}

@main
struct MacObserverCLI {
    static func main() async {
        let args = Array(CommandLine.arguments.dropFirst())

        if args.contains("--permissions") {
            emitJSON(WindowInspector.checkPermissions())
            return
        }

        if args.contains("--once") {
            emitJSON(WindowInspector.snapshot())
            return
        }

        if let pidStr = argValue(args, "--ax-pid"), let pid = Int32(pidStr) {
            let maxNodes = Int(argValue(args, "--max-nodes") ?? "250") ?? 250
            emitJSON(AXExtractor.extract(pid: pid, maxNodes: maxNodes))
            return
        }

        if let widStr = argValue(args, "--ocr-window"), let wid = UInt32(widStr) {
            let level = argValue(args, "--level") ?? "fast"
            let maxWidth = Int(argValue(args, "--max-width") ?? "1440") ?? 1440
            let prevDHash = argValue(args, "--prev-dhash")
            let threshold = Int(argValue(args, "--dhash-threshold") ?? "4") ?? 4
            let saveImage = argValue(args, "--save-image")
            let saveMaxWidth = Int(argValue(args, "--save-max-width") ?? "0") ?? 0
            let saveJpegQuality = Double(argValue(args, "--save-jpeg-quality") ?? "0.75") ?? 0.75
            let includeLines = args.contains("--include-lines")
            let result = await VisionOCR.captureAndOCR(
                windowID: wid,
                level: level,
                maxWidth: maxWidth,
                prevDHash: prevDHash,
                dhashThreshold: threshold,
                saveImagePath: saveImage,
                saveMaxWidth: saveMaxWidth,
                saveJpegQuality: saveJpegQuality,
                includeLines: includeLines
            )
            emitJSON(result)
            return
        }

        if let filePath = argValue(args, "--ocr-file") {
            let level = argValue(args, "--level") ?? "fast"
            let maxWidth = Int(argValue(args, "--max-width") ?? "0") ?? 0
            let includeLines = args.contains("--include-lines")
            let result = VisionOCR.ocrFile(
                path: filePath,
                level: level,
                maxWidth: maxWidth,
                includeLines: includeLines
            )
            emitJSON(result)
            return
        }

        if args.contains("--daemon") {
            await runDaemon()
            return
        }

        emitJSON(ErrorResponse(error: "Usage: MacObserver [--permissions | --once | --ax-pid PID | --ocr-window WID | --ocr-file PATH | --daemon]"))
    }

    /// Exit when the agent that started us is gone.
    ///
    /// The daemon normally notices because `readLine` hits EOF on a closed stdin. That only
    /// works between requests: capture and Vision OCR run on this same loop, and a request that
    /// stalls -- a refused screen-recording grant makes ScreenCaptureKit do exactly that -- never
    /// returns to `readLine`. Two such daemons were found reparented to launchd, each burning
    /// ~17% CPU, long after their agent had died. A separate thread watches for the parent going
    /// away, so this holds even while the main loop is stuck and even if the agent was SIGKILLed.
    static func exitWhenOrphaned(pollSeconds: Double = 2.0) {
        let parent = getppid()
        let thread = Thread {
            while true {
                Thread.sleep(forTimeInterval: pollSeconds)
                // Reparented to launchd (1), or the original parent is no longer our parent.
                if getppid() != parent || getppid() == 1 {
                    exit(0)
                }
            }
        }
        thread.stackSize = 64 << 10
        thread.start()
    }

    static func runDaemon() async {
        exitWhenOrphaned()
        let decoder = JSONDecoder()
        while let line = readLine(strippingNewline: true) {
            let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmed.isEmpty { continue }
            guard let data = trimmed.data(using: .utf8),
                  let req = try? decoder.decode(DaemonRequest.self, from: data) else {
                emitJSON(ErrorResponse(error: "invalid_json_request"))
                continue
            }

            switch req.cmd {
            case "quit", "exit":
                return
            case "permissions":
                autoreleasepool {
                    emitJSON(WindowInspector.checkPermissions())
                }
            case "snapshot":
                autoreleasepool {
                    emitJSON(WindowInspector.snapshot())
                }
            case "ax":
                autoreleasepool {
                    let pid = req.pid ?? 0
                    let maxNodes = req.max_nodes ?? 250
                    emitJSON(AXExtractor.extract(pid: pid, maxNodes: maxNodes))
                }
            case "ocr_window":
                let wid = req.window_id ?? 0
                let res = await VisionOCR.captureAndOCR(
                    windowID: wid,
                    level: req.level ?? "fast",
                    maxWidth: req.max_width ?? 1440,
                    prevDHash: req.prev_dhash,
                    dhashThreshold: req.dhash_threshold ?? 4,
                    saveImagePath: req.save_image,
                    saveMaxWidth: req.save_max_width ?? 0,
                    saveJpegQuality: req.save_jpeg_quality ?? 0.75,
                    includeLines: req.include_lines ?? false
                )
                emitJSON(res)
            case "ocr_file":
                autoreleasepool {
                    let path = req.file_path ?? ""
                    let res = VisionOCR.ocrFile(
                        path: path,
                        level: req.level ?? "fast",
                        maxWidth: req.max_width ?? 0,
                        includeLines: req.include_lines ?? false
                    )
                    emitJSON(res)
                }
            default:
                emitJSON(ErrorResponse(error: "unknown_cmd_\(req.cmd)"))
            }
        }
    }
}
