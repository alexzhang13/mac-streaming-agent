import Foundation
import Metal

func printUsage() {
    print("""
    MacMetalLLM — Zero-allocation native Metal runner for Qwen3.5-4B-MLX-4bit

    Commands:
      convert --in <model.safetensors> --out <weights.mmetal> [--layers 32] [--vocab 248320] [--interval 4]
      bench   --weights <weights.mmetal> [--kv-mode bf16|q8] [--gdn fp16|fp32] [--budget 8192]
              [--sink 11] [--prefill-len 128] [--steps 100] [--ring-len 8192] [--yield-layers 0]
      run     --weights <weights.mmetal> --tokens <id1,id2,...> [--gen 32] [--kv-mode bf16|q8]
              [--gdn fp16|fp32] [--budget 8192] [--sink 11] [--dump-logits <path>]
    """)
}

func parseArgs(_ args: [String]) -> (cmd: String, flags: [String: String]) {
    guard args.count >= 2 else { return ("", [:]) }
    let cmd = args[1]
    var flags: [String: String] = [:]
    var i = 2
    while i < args.count {
        let a = args[i]
        if a.hasPrefix("--"), i + 1 < args.count {
            flags[String(a.dropFirst(2))] = args[i + 1]
            i += 2
        } else {
            i += 1
        }
    }
    return (cmd, flags)
}

@main
struct MacMetalLLMCLI {
    static func main() throws {
        try runMain()
    }
}

func runMain() throws {
    let (cmd, flags) = parseArgs(CommandLine.arguments)
    guard !cmd.isEmpty else { printUsage(); return }

    switch cmd {
    case "convert":
        guard let inPath = flags["in"], let outPath = flags["out"] else {
            printUsage(); exit(1)
        }
        var cfg = ModelConfig()
        if let v = flags["layers"].flatMap(Int.init)   { cfg.numHiddenLayers = v }
        if let v = flags["vocab"].flatMap(Int.init)    { cfg.vocabSize = v }
        if let v = flags["interval"].flatMap(Int.init) { cfg.fullAttnInterval = v }
        if let v = flags["hidden"].flatMap(Int.init)   { cfg.hiddenSize = v }
        if let v = flags["inter"].flatMap(Int.init)    { cfg.intermediateSize = v }

        let t0 = CFAbsoluteTimeGetCurrent()
        try WeightStore.convertSafetensorsToMMetal(safetensorsPath: inPath, outputPath: outPath, config: cfg)
        let dt = CFAbsoluteTimeGetCurrent() - t0
        let attrs = try FileManager.default.attributesOfItem(atPath: outPath)
        let szMB = Double((attrs[.size] as? UInt64) ?? 0) / (1024 * 1024)
        let rssMB = Double(processPhysFootprintBytes()) / (1024 * 1024)
        print(String(format: "Converted %@ -> %@ (%.1f MiB) in %.2fs | peak phys=%.1f MiB",
                     inPath, outPath, szMB, dt, rssMB))

    case "bench":
        guard let wPath = flags["weights"] else { printUsage(); exit(1) }
        guard let device = MTLCreateSystemDefaultDevice() else {
            fatalError("No Metal GPU available")
        }
        var opts = EngineOptions()
        if let v = flags["kv-mode"], let m = KVQuantMode(rawValue: v) { opts.kvMode = m }
        if let v = flags["gdn"], let g = GDNStatePrecision(rawValue: v) { opts.gdnPrecision = g }
        if let v = flags["budget"].flatMap(Int.init) { opts.kvBudget = v }
        if let v = flags["sink"].flatMap(Int.init)   { opts.sinkSize = v }
        if let v = flags["yield-layers"].flatMap(Int.init) { opts.yieldEveryNLayers = v }
        let ringLen = flags["ring-len"].flatMap(Int.init) ?? 128
        let steps   = flags["steps"].flatMap(Int.init) ?? 80
        let warmup  = flags["warmup"].flatMap(Int.init) ?? 10
        let loadMode = flags["load-mode"] ?? "mmap"

        let tLoad0 = CFAbsoluteTimeGetCurrent()
        let weights = (loadMode == "resident")
            ? try WeightStore.loadResident(path: wPath, device: device)
            : try WeightStore.loadMmap(path: wPath, device: device)
        let engine  = try Qwen35Engine(weights: weights, device: device, options: opts)
        let tLoad = (CFAbsoluteTimeGetCurrent() - tLoad0) * 1000.0

        let physInitMB = Double(processPhysFootprintBytes()) / (1024 * 1024)

        // Position ring cache at target occupancy (e.g., 128 short or 8192 wrapped!)
        if ringLen > 1 {
            let start = (ringLen >= opts.kvBudget) ? min(opts.sinkSize + 137, opts.kvBudget - 1) : opts.sinkSize
            engine.setRingStateForBenchmark(length: ringLen, ringStart: start)
        }

        // Warmup (faults in clean mmap weight pages once!)
        var tok: UInt32 = 100
        for _ in 0..<warmup {
            tok = engine.stepToken(tok)
        }
        let physWarmMB = Double(processPhysFootprintBytes()) / (1024 * 1024)

        // Timed steady-state decode loop (0 allocations!)
        var timesMs: [Double] = []
        var gpuTimesMs: [Double] = []
        timesMs.reserveCapacity(steps)
        gpuTimesMs.reserveCapacity(steps)
        let tAll0 = CFAbsoluteTimeGetCurrent()
        for _ in 0..<steps {
            let ts = CFAbsoluteTimeGetCurrent()
            tok = engine.stepToken(tok)
            timesMs.append((CFAbsoluteTimeGetCurrent() - ts) * 1000.0)
            gpuTimesMs.append(engine.lastGpuMs)
        }
        let tAll = CFAbsoluteTimeGetCurrent() - tAll0
        let physEndMB = Double(processPhysFootprintBytes()) / (1024 * 1024)

        let sorted = timesMs.sorted()
        let sortedGpu = gpuTimesMs.sorted()
        let medMs = sorted[sorted.count / 2]
        let p95Ms = sorted[Int(Double(sorted.count) * 0.95)]
        let medGpuMs = sortedGpu[sortedGpu.count / 2]
        let meanGpuMs = gpuTimesMs.reduce(0, +) / Double(steps)
        let meanMs = (tAll * 1000.0) / Double(steps)
        let tokPerSec = Double(steps) / tAll

        let json: [String: Any] = [
            "device": device.name,
            "load_mode": loadMode,
            "weights_mb": Double(weights.totalBytes) / (1024 * 1024),
            "is_mmap": weights.isMmap,
            "load_and_compile_ms": tLoad,
            "kv_mode": opts.kvMode.rawValue,
            "gdn_precision": opts.gdnPrecision.rawValue,
            "kv_budget": opts.kvBudget,
            "ring_len": ringLen,
            "yield_every_n_layers": opts.yieldEveryNLayers,
            "static_scratch_mb": Double(engine.staticScratchBytes) / (1024 * 1024),
            "static_gdn_mb": Double(engine.staticGdnBytes) / (1024 * 1024),
            "static_kv_mb": Double(engine.staticKvBytes) / (1024 * 1024),
            "phys_init_mb": physInitMB,
            "phys_after_warmup_mb": physWarmMB,
            "phys_end_mb": physEndMB,
            "phys_delta_decode_mb": physEndMB - physWarmMB,
            "steps": steps,
            "evictions": engine.totalEvictions,
            "mean_ms_per_tok": meanMs,
            "median_ms_per_tok": medMs,
            "p95_ms_per_tok": p95Ms,
            "mean_gpu_ms": meanGpuMs,
            "median_gpu_ms": medGpuMs,
            "gpu_tok_per_sec": 1000.0 / medGpuMs,
            "tok_per_sec": tokPerSec,
            "last_token": Int(tok)
        ]
        let data = try JSONSerialization.data(withJSONObject: json, options: [.prettyPrinted, .sortedKeys])
        print(String(data: data, encoding: .utf8)!)

    case "run":
        guard let wPath = flags["weights"], let tokStr = flags["tokens"] else {
            printUsage(); exit(1)
        }
        guard let device = MTLCreateSystemDefaultDevice() else { fatalError("No Metal GPU") }
        var opts = EngineOptions()
        if let v = flags["kv-mode"], let m = KVQuantMode(rawValue: v) { opts.kvMode = m }
        if let v = flags["gdn"], let g = GDNStatePrecision(rawValue: v) { opts.gdnPrecision = g }
        if let v = flags["budget"].flatMap(Int.init) { opts.kvBudget = v }
        if let v = flags["sink"].flatMap(Int.init)   { opts.sinkSize = v }
        let genSteps = flags["gen"].flatMap(Int.init) ?? 16
        let dumpPath = flags["dump-logits"]

        let promptTokens = tokStr.split(separator: ",").compactMap { UInt32($0.trimmingCharacters(in: .whitespaces)) }
        let weights = try WeightStore.loadMmap(path: wPath, device: device)
        let engine = try Qwen35Engine(weights: weights, device: device, options: opts)

        var lastTok: UInt32 = 0
        for (i, t) in promptTokens.enumerated() {
            let needLogits = (i == promptTokens.count - 1)
            lastTok = engine.stepToken(t, computeLogits: needLogits)
        }

        if let dp = dumpPath {
            let logits = engine.copyLogits()
            let data = logits.withUnsafeBufferPointer { Data(buffer: $0) }
            try data.write(to: URL(fileURLWithPath: dp))
        }

        var generated: [UInt32] = []
        if genSteps > 0 {
            generated.append(lastTok)
            for _ in 1..<genSteps {
                if Int(lastTok) == weights.config.eosTokenId { break }
                lastTok = engine.stepToken(lastTok, computeLogits: true)
                generated.append(lastTok)
            }
        }
        let outJson: [String: Any] = [
            "prompt_len": promptTokens.count,
            "generated_tokens": generated.map { Int($0) },
            "kv_len": engine.kvLength,
            "kv_ring_start": engine.kvRingStart,
            "evictions": engine.totalEvictions,
            "phys_mb": Double(processPhysFootprintBytes()) / (1024 * 1024)
        ]
        let data = try JSONSerialization.data(withJSONObject: outJson, options: [.prettyPrinted, .sortedKeys])
        print(String(data: data, encoding: .utf8)!)

    case "profile":
        guard let wPath = flags["weights"] else { printUsage(); exit(1) }
        guard let device = MTLCreateSystemDefaultDevice() else { fatalError("No Metal GPU") }
        var opts = EngineOptions()
        if let v = flags["kv-mode"], let m = KVQuantMode(rawValue: v) { opts.kvMode = m }
        if let v = flags["gdn"], let g = GDNStatePrecision(rawValue: v) { opts.gdnPrecision = g }
        if let v = flags["budget"].flatMap(Int.init) { opts.kvBudget = v }
        let ringLen = flags["ring-len"].flatMap(Int.init) ?? 8192
        let loadMode = flags["load-mode"] ?? "resident"
        let weights = (loadMode == "resident")
            ? try WeightStore.loadResident(path: wPath, device: device)
            : try WeightStore.loadMmap(path: wPath, device: device)
        let engine = try Qwen35Engine(weights: weights, device: device, options: opts)
        engine.setRingStateForBenchmark(length: ringLen, ringStart: min(opts.sinkSize + 137, opts.kvBudget - 1))
        for _ in 0..<5 { _ = engine.stepToken(100) }
        // Take minimum across 5 profiled tokens to filter out external GPU jitter!
        var best: [String: Double] = [:]
        for i in 0..<5 {
            let p = engine.profileOneToken(UInt32(100 + i))
            if best.isEmpty || (p["total_gpu_ms"]! < best["total_gpu_ms"]!) { best = p }
        }
        let data = try JSONSerialization.data(withJSONObject: best, options: [.prettyPrinted, .sortedKeys])
        print(String(data: data, encoding: .utf8)!)

    case "run-batch":
        // Example: run-batch --weights <w.mmetal> --prompts "1,2,3;4,5,6,7;8,9" --budgets "128,64,64" --gen 16
        guard let wPath = flags["weights"], let pStr = flags["prompts"] else { printUsage(); exit(1) }
        guard let device = MTLCreateSystemDefaultDevice() else { fatalError("No Metal GPU") }
        let prompts: [[UInt32]] = pStr.split(separator: ";").map { seq in
            seq.split(separator: ",").compactMap { UInt32($0.trimmingCharacters(in: .whitespaces)) }
        }
        var pCfg = SubAgentPoolConfig()
        if let v = flags["kv-mode"], let m = KVQuantMode(rawValue: v) { pCfg.kvMode = m }
        if let v = flags["gdn"], let g = GDNStatePrecision(rawValue: v) { pCfg.gdnPrecision = g }
        if let v = flags["sink"].flatMap(Int.init) { pCfg.sinkSize = v }
        if let bStr = flags["budgets"] {
            pCfg.slotBudgets = bStr.split(separator: ",").compactMap { Int($0.trimmingCharacters(in: .whitespaces)) }
        } else {
            pCfg.slotBudgets = Array(repeating: 2048, count: prompts.count)
        }
        let genSteps = flags["gen"].flatMap(Int.init) ?? 16
        let loadMode = flags["load-mode"] ?? "mmap"

        let weights = (loadMode == "resident")
            ? try WeightStore.loadResident(path: wPath, device: device)
            : try WeightStore.loadMmap(path: wPath, device: device)
        let router = try SubAgentRouter(weights: weights, device: device, config: pCfg)
        for i in 0..<prompts.count { router.resetSlot(i) }

        // Prefill heterogeneous-length prompts! Notice: when some prompts finish earlier than others,
        // active set shrinks dynamically and routes automatically between B>1 and B=1!
        let maxPLen = prompts.map { $0.count }.max() ?? 0
        var lastToks = [UInt32](repeating: 0, count: prompts.count)
        var routesSeen: [String] = []
        for stepIdx in 0..<maxPLen {
            var active: [(slotId: Int, tokenId: UInt32)] = []
            var needAnyLogits = false
            for i in 0..<prompts.count {
                if stepIdx < prompts[i].count {
                    active.append((i, prompts[i][stepIdx]))
                    if stepIdx == prompts[i].count - 1 { needAnyLogits = true }
                }
            }
            let next = router.step(active: active, computeLogits: needAnyLogits)
            if routesSeen.last != router.lastRoute { routesSeen.append(router.lastRoute) }
            if needAnyLogits {
                for (bi, pair) in active.enumerated() {
                    if stepIdx == prompts[pair.slotId].count - 1 {
                        lastToks[pair.slotId] = next[bi]
                    }
                }
            }
        }

        // Lockstep concurrent decode for all B sub-agents
        var generated: [[Int]] = Array(repeating: [], count: prompts.count)
        if genSteps > 0 {
            for i in 0..<prompts.count { generated[i].append(Int(lastToks[i])) }
            for _ in 1..<genSteps {
                let active = (0..<prompts.count).map { ($0, lastToks[$0]) }
                let next = router.step(active: active, computeLogits: true)
                if routesSeen.last != router.lastRoute { routesSeen.append(router.lastRoute) }
                for i in 0..<prompts.count {
                    lastToks[i] = next[i]
                    generated[i].append(Int(next[i]))
                }
            }
        }
        let outJson: [String: Any] = [
            "batch_size": prompts.count,
            "routes_used": routesSeen,
            "generated_tokens": generated,
            "kv_lengths": router.slots.prefix(prompts.count).map { $0.kvLength },
            "evictions": router.slots.prefix(prompts.count).map { $0.totalEvictions },
            "phys_mb": Double(processPhysFootprintBytes()) / (1024 * 1024)
        ]
        let data = try JSONSerialization.data(withJSONObject: outJson, options: [.prettyPrinted, .sortedKeys])
        print(String(data: data, encoding: .utf8)!)

    case "bench-batch":
        // Benchmark concurrent sub-agents: e.g. --budgets "8192,2048,2048,2048" --active 4 --ring-lens "8192,1024,1024,1024"
        guard let wPath = flags["weights"] else { printUsage(); exit(1) }
        guard let device = MTLCreateSystemDefaultDevice() else { fatalError("No Metal GPU") }
        var pCfg = SubAgentPoolConfig()
        if let v = flags["kv-mode"], let m = KVQuantMode(rawValue: v) { pCfg.kvMode = m }
        if let v = flags["gdn"], let g = GDNStatePrecision(rawValue: v) { pCfg.gdnPrecision = g }
        if let v = flags["sink"].flatMap(Int.init) { pCfg.sinkSize = v }
        if let v = flags["yield-layers"].flatMap(Int.init) { pCfg.yieldEveryNLayers = v }
        if let bStr = flags["budgets"] {
            pCfg.slotBudgets = bStr.split(separator: ",").compactMap { Int($0.trimmingCharacters(in: .whitespaces)) }
        }
        let activeCount = min(flags["active"].flatMap(Int.init) ?? pCfg.slotBudgets.count, pCfg.slotBudgets.count)
        let ringLens: [Int]
        if let rStr = flags["ring-lens"] {
            ringLens = rStr.split(separator: ",").compactMap { Int($0.trimmingCharacters(in: .whitespaces)) }
        } else {
            ringLens = pCfg.slotBudgets
        }
        let steps = flags["steps"].flatMap(Int.init) ?? 50
        let warmup = flags["warmup"].flatMap(Int.init) ?? 8
        let loadMode = flags["load-mode"] ?? "mmap"

        let tLoad0 = CFAbsoluteTimeGetCurrent()
        let weights = (loadMode == "resident")
            ? try WeightStore.loadResident(path: wPath, device: device)
            : try WeightStore.loadMmap(path: wPath, device: device)
        let router = try SubAgentRouter(weights: weights, device: device, config: pCfg)
        let tLoad = (CFAbsoluteTimeGetCurrent() - tLoad0) * 1000.0

        for i in 0..<activeCount {
            router.setSlotRingForBenchmark(i, length: ringLens[min(i, ringLens.count - 1)])
        }

        var toks: [UInt32] = (0..<activeCount).map { UInt32(100 + $0 * 17) }
        for _ in 0..<warmup {
            toks = router.step(active: (0..<activeCount).map { ($0, toks[$0]) })
        }
        let physWarmMB = Double(processPhysFootprintBytes()) / (1024 * 1024)

        var timesMs: [Double] = []
        var gpuMs: [Double] = []
        timesMs.reserveCapacity(steps); gpuMs.reserveCapacity(steps)
        let tAll0 = CFAbsoluteTimeGetCurrent()
        for _ in 0..<steps {
            let ts = CFAbsoluteTimeGetCurrent()
            toks = router.step(active: (0..<activeCount).map { ($0, toks[$0]) })
            timesMs.append((CFAbsoluteTimeGetCurrent() - ts) * 1000.0)
            gpuMs.append(router.lastGpuMs)
        }
        let tAll = CFAbsoluteTimeGetCurrent() - tAll0
        let physEndMB = Double(processPhysFootprintBytes()) / (1024 * 1024)

        let sorted = timesMs.sorted()
        let sortedGpu = gpuMs.sorted()
        let medMs = sorted[sorted.count / 2]
        let medGpuMs = sortedGpu[sortedGpu.count / 2]
        let aggTps = (Double(steps * activeCount)) / tAll
        let medAggTps = (1000.0 * Double(activeCount)) / medMs
        let medGpuAggTps = (1000.0 * Double(activeCount)) / medGpuMs

        let json: [String: Any] = [
            "route": router.lastRoute,
            "load_mode": loadMode,
            "kv_mode": pCfg.kvMode.rawValue,
            "gdn_precision": pCfg.gdnPrecision.rawValue,
            "slot_budgets": pCfg.slotBudgets,
            "active_subagents": activeCount,
            "ring_lens": Array(ringLens.prefix(activeCount)),
            "yield_every_n_layers": pCfg.yieldEveryNLayers,
            "load_and_compile_ms": tLoad,
            "static_scratch_mb": Double(router.staticScratchBytes) / (1024 * 1024),
            "static_gdn_mb": Double(router.staticGdnBytes) / (1024 * 1024),
            "static_kv_mb": Double(router.staticKvBytes) / (1024 * 1024),
            "phys_after_warmup_mb": physWarmMB,
            "phys_end_mb": physEndMB,
            "phys_delta_decode_mb": physEndMB - physWarmMB,
            "median_ms_per_step": medMs,
            "median_gpu_ms_per_step": medGpuMs,
            "per_agent_tok_per_sec": 1000.0 / medMs,
            "aggregate_tok_per_sec": aggTps,
            "median_aggregate_tok_per_sec": medAggTps,
            "gpu_aggregate_tok_per_sec": medGpuAggTps,
            "total_evictions": router.slots.prefix(activeCount).reduce(0) { $0 + $1.totalEvictions }
        ]
        let data = try JSONSerialization.data(withJSONObject: json, options: [.prettyPrinted, .sortedKeys])
        print(String(data: data, encoding: .utf8)!)

    case "profile-batch":
        guard let wPath = flags["weights"] else { printUsage(); exit(1) }
        guard let device = MTLCreateSystemDefaultDevice() else { fatalError("No Metal GPU") }
        var pCfg = SubAgentPoolConfig()
        if let v = flags["kv-mode"], let m = KVQuantMode(rawValue: v) { pCfg.kvMode = m }
        if let v = flags["gdn"], let g = GDNStatePrecision(rawValue: v) { pCfg.gdnPrecision = g }
        let bCount = flags["active"].flatMap(Int.init) ?? 4
        let rLen = flags["ring-len"].flatMap(Int.init) ?? 128
        pCfg.slotBudgets = Array(repeating: max(256, rLen), count: bCount)
        let weights = try WeightStore.loadMmap(path: wPath, device: device)
        let router = try SubAgentRouter(weights: weights, device: device, config: pCfg)
        for i in 0..<bCount { router.setSlotRingForBenchmark(i, length: rLen) }
        let active = (0..<bCount).map { ($0, UInt32(100 + $0 * 7)) }
        for _ in 0..<3 { _ = router.step(active: active) }
        let prof = router.profileBatch(active: active)
        let total = prof.values.reduce(0, +)
        print(String(format: "B=%d profile total = %.2f ms", bCount, total))
        for k in prof.keys.sorted() {
            print(String(format: "  %-16s : %6.3f ms (%4.1f%%)", (k as NSString).utf8String!, prof[k]!, 100.0 * prof[k]! / total))
        }

    default:
        printUsage()
        exit(1)
    }
}
