import Foundation
import Metal
import Darwin

enum KVQuantMode: String {
    case bf16
    case q8
}

enum GDNStatePrecision: String {
    case fp32
    case fp16
}

struct EngineOptions {
    var kvBudget: Int = 8192
    var sinkSize: Int = 11
    var kvMode: KVQuantMode = .bf16
    var gdnPrecision: GDNStatePrecision = .fp16
    var yieldEveryNLayers: Int = 0   // 0 = 1 command buffer/token; >0 = split cmdbuf every N layers for GPU yield!
}

/// Read macOS kernel-level physical memory footprint (`ri_phys_footprint`) for this process.
func processPhysFootprintBytes() -> UInt64 {
    var info = rusage_info_v4()
    let ret = withUnsafeMutablePointer(to: &info) { ptr in
        ptr.withMemoryRebound(to: rusage_info_t?.self, capacity: 1) { rptr in
            proc_pid_rusage(getpid(), RUSAGE_INFO_V4, rptr)
        }
    }
    return ret == 0 ? info.ri_phys_footprint : 0
}

/// Zero-allocation native Metal inference engine for Qwen3.5-4B-MLX-4bit.
/// All buffers (scratch, GDN recurrent states, StreamingLLM KV ring buffers, RoPE LUT)
/// are statically pre-allocated ONCE at init; 0 bytes are allocated during decode!
final class Qwen35Engine {
    let device: MTLDevice
    let queue: MTLCommandQueue
    let weights: WeightStore
    let cfg: ModelConfig
    let opts: EngineOptions

    // Compiled compute pipelines (10 kernels)
    private let pEmbed: MTLComputePipelineState
    private let pRmsNorm: MTLComputePipelineState
    private let pFusedRmsQmv: MTLComputePipelineState
    private let pFusedMlpSwiglu: MTLComputePipelineState
    private let pQmvRes: MTLComputePipelineState
    private let pLmHead: MTLComputePipelineState
    private let pGdnPrep: MTLComputePipelineState
    private let pGdnStep: MTLComputePipelineState
    private let pAttnPrep: MTLComputePipelineState
    private let pSdpaP1: MTLComputePipelineState
    private let pSdpaP2Gate: MTLComputePipelineState
    private let pArgmax1: MTLComputePipelineState
    private let pArgmax2: MTLComputePipelineState

    // Pre-resolved weight byte offsets (zero dictionary lookups during decode!)
    struct GdnLayerOffsets {
        let inNorm: Int
        let inAllW, inAllS, inAllB: Int
        let convW, aLog, dtBias, gdnNorm: Int
        let outW, outS, outB: Int
        let postNorm: Int
        let gateW, gateS, gateB: Int
        let upW, upS, upB: Int
        let downW, downS, downB: Int
        let gdnSlot: Int
    }
    struct AttnLayerOffsets {
        let inNorm: Int
        let qkvW, qkvS, qkvB: Int
        let qNorm, kNorm: Int
        let oW, oS, oB: Int
        let postNorm: Int
        let gateW, gateS, gateB: Int
        let upW, upS, upB: Int
        let downW, downS, downB: Int
        let attnSlot: Int
    }
    enum LayerPlan {
        case gdn(GdnLayerOffsets)
        case attn(AttnLayerOffsets)
    }
    var layerPlans: [LayerPlan] = []
    let embedWOff, embedSOff, embedBOff, finalNormOff: Int

    // Static scratch buffers (allocated ONCE, ~5 MB total!)
    private let xBuf: MTLBuffer            // [hiddenSize] bf16
    private let xNormBuf: MTLBuffer        // [hiddenSize] bf16 (only for final norm -> lm_head)
    private let gdnProjBuf: MTLBuffer      // [12352] bf16
    private let gdnQBuf: MTLBuffer         // [2048] bf16
    private let gdnKBuf: MTLBuffer         // [2048] bf16
    private let gdnVBuf: MTLBuffer         // [4096] bf16
    private let gdnGBuf: MTLBuffer         // [32] f32
    private let gdnBetaBuf: MTLBuffer      // [32] f32
    private let gdnOutBuf: MTLBuffer       // [4096] bf16
    private let attnProjBuf: MTLBuffer     // [10240] bf16
    private let attnQBuf: MTLBuffer        // [4096] bf16
    private let attnOutBuf: MTLBuffer      // [4096] bf16
    private let mlpMidBuf: MTLBuffer       // [intermediateSize] bf16
    private let sdpaPartOBuf: MTLBuffer    // [16 * maxSplits * 256] f32
    private let sdpaPartMBuf: MTLBuffer    // [16 * maxSplits] f32
    private let sdpaPartLBuf: MTLBuffer    // [16 * maxSplits] f32
    private let logitsBuf: MTLBuffer       // [vocabSize] f32
    private let argmaxValsBuf: MTLBuffer   // [256] f32
    private let argmaxIdxsBuf: MTLBuffer   // [256] u32
    private let nextTokBuf: MTLBuffer      // [1] u32

    // Static RoPE LUT (`[budget, 32]` fp16 cos & sin = 1 MiB total for 8K budget!)
    let cosLutBuf: MTLBuffer
    let sinLutBuf: MTLBuffer

    // Static In-Place GDN States (all 24 GDN layers in 2 contiguous buffers)
    let gdnConvStateBuf: MTLBuffer // [numGdn, 3, 8192] bf16
    let gdnSsmStateBuf: MTLBuffer  // [numGdn, 32, 128, 128] fp32 or fp16
    let gdnConvLayerStride: Int
    let gdnSsmLayerStride: Int
    let numGdnLayers: Int
    let numAttnLayers: Int

    // Static Pre-Allocated StreamingLLM Ring-Buffer KV Cache (all 8 FullAttn layers)
    let kvKBuf: MTLBuffer          // bf16: [numAttn, 4, budget, 256]*2B | q8: [numAttn, 4, budget, 256]*1B
    let kvVBuf: MTLBuffer
    let kvKScaleBuf: MTLBuffer?    // q8 only: [numAttn, 4, budget, 8]*2B
    let kvVScaleBuf: MTLBuffer?
    let kvLayerStride: Int
    let kvScaleLayerStride: Int

    // Dynamic scalar state (ZERO GPU allocations!)
    private(set) var kvLength: Int = 0
    private(set) var kvRingStart: Int = 0
    private(set) var gdnConvPos: Int = 0
    private(set) var totalTokensProcessed: Int = 0
    private(set) var totalEvictions: Int = 0
    private(set) var lastGpuMs: Double = 0.0
    private let maxSplits: Int = 32

    // Atomic yield callback for adaptive compute preemption between layer blocks
    var shouldYield: (() -> Void)? = nil

    // Parameter structs matching MSL layout
    private struct EmbedParams { var token_id, hidden_size, packed_k, num_groups: UInt32 }
    private struct RmsNormParams { var dim: UInt32; var eps: Float }
    private struct QmvParams { var N, K, packed_k, num_groups: UInt32; var eps: Float; var add_res: UInt32 }
    private struct GdnPrepParams { var conv_pos: UInt32 }
    private struct AttnPrepParams { var pos_q, phys_slot, budget: UInt32; var eps: Float }
    private struct SdpaParams { var length, ring_start, keep, budget, num_splits: UInt32; var scale: Float }
    private struct ArgmaxParams { var vocab_size, num_blocks: UInt32 }

    let staticScratchBytes: Int
    let staticGdnBytes: Int
    let staticKvBytes: Int

    init(weights: WeightStore, device: MTLDevice, options: EngineOptions = EngineOptions()) throws {
        self.device = device
        guard let q = device.makeCommandQueue() else {
            throw NSError(domain: "Qwen35Engine", code: 1, userInfo: [NSLocalizedDescriptionKey: "Failed to create MTLCommandQueue"])
        }
        self.queue = q
        self.weights = weights
        self.cfg = weights.config
        self.opts = options
        self.kvRingStart = min(options.sinkSize, options.kvBudget)

        // Compile Metal shader library once
        let compileOpts = MTLCompileOptions()
        if #available(macOS 15.0, *) {
            compileOpts.mathMode = .fast
        }
        let lib = try device.makeLibrary(source: MetalShaders.source, options: compileOpts)
        func makePipe(_ name: String) throws -> MTLComputePipelineState {
            guard let fn = lib.makeFunction(name: name) else {
                throw NSError(domain: "Qwen35Engine", code: 2, userInfo: [NSLocalizedDescriptionKey: "Missing kernel: \(name)"])
            }
            return try device.makeComputePipelineState(function: fn)
        }

        self.pEmbed         = try makePipe("embed_q4_lookup")
        self.pRmsNorm       = try makePipe("rmsnorm_bf16")
        self.pFusedRmsQmv   = try makePipe("fused_rmsnorm_qmv4")
        self.pFusedMlpSwiglu = try makePipe("fused_rmsnorm_qmv4_swiglu")
        self.pQmvRes        = try makePipe("qmv4_residual")
        self.pLmHead        = try makePipe("qmv4_lm_head")
        self.pGdnPrep       = try makePipe("fused_gdn_prep_inplace")
        self.pGdnStep       = try makePipe(options.gdnPrecision == .fp16 ? "fused_gdn_step_norm_fp16" : "fused_gdn_step_norm_fp32")
        self.pAttnPrep      = try makePipe(options.kvMode == .q8 ? "fused_attn_prep_ring_q8" : "fused_attn_prep_ring_bf16")
        self.pSdpaP1        = try makePipe(options.kvMode == .q8 ? "ring_sdpa_q8_p1" : "ring_sdpa_bf16_p1")
        self.pSdpaP2Gate    = try makePipe("ring_sdpa_p2_sigmoid_gate")
        self.pArgmax1       = try makePipe("argmax_stage1")
        self.pArgmax2       = try makePipe("argmax_stage2")

        // Resolve all weight offsets up front
        self.embedWOff    = try weights.slice("embed.weight").offset
        self.embedSOff    = try weights.slice("embed.scales").offset
        self.embedBOff    = try weights.slice("embed.biases").offset
        self.finalNormOff = try weights.slice("final_norm").offset

        var gdnIdx = 0
        var attnIdx = 0
        for l in 0..<cfg.numHiddenLayers {
            if cfg.isFullAttn(l) {
                layerPlans.append(.attn(AttnLayerOffsets(
                    inNorm:   try weights.slice("L\(l).in_norm").offset,
                    qkvW:     try weights.slice("L\(l).qkv.weight").offset,
                    qkvS:     try weights.slice("L\(l).qkv.scales").offset,
                    qkvB:     try weights.slice("L\(l).qkv.biases").offset,
                    qNorm:    try weights.slice("L\(l).q_norm").offset,
                    kNorm:    try weights.slice("L\(l).k_norm").offset,
                    oW:       try weights.slice("L\(l).o.weight").offset,
                    oS:       try weights.slice("L\(l).o.scales").offset,
                    oB:       try weights.slice("L\(l).o.biases").offset,
                    postNorm: try weights.slice("L\(l).post_norm").offset,
                    gateW:    try weights.slice("L\(l).gate.weight").offset,
                    gateS:    try weights.slice("L\(l).gate.scales").offset,
                    gateB:    try weights.slice("L\(l).gate.biases").offset,
                    upW:      try weights.slice("L\(l).up.weight").offset,
                    upS:      try weights.slice("L\(l).up.scales").offset,
                    upB:      try weights.slice("L\(l).up.biases").offset,
                    downW:    try weights.slice("L\(l).down.weight").offset,
                    downS:    try weights.slice("L\(l).down.scales").offset,
                    downB:    try weights.slice("L\(l).down.biases").offset,
                    attnSlot: attnIdx
                )))
                attnIdx += 1
            } else {
                layerPlans.append(.gdn(GdnLayerOffsets(
                    inNorm:   try weights.slice("L\(l).in_norm").offset,
                    inAllW:   try weights.slice("L\(l).in_all.weight").offset,
                    inAllS:   try weights.slice("L\(l).in_all.scales").offset,
                    inAllB:   try weights.slice("L\(l).in_all.biases").offset,
                    convW:    try weights.slice("L\(l).conv_w").offset,
                    aLog:     try weights.slice("L\(l).A_log").offset,
                    dtBias:   try weights.slice("L\(l).dt_bias").offset,
                    gdnNorm:  try weights.slice("L\(l).gdn_norm").offset,
                    outW:     try weights.slice("L\(l).out.weight").offset,
                    outS:     try weights.slice("L\(l).out.scales").offset,
                    outB:     try weights.slice("L\(l).out.biases").offset,
                    postNorm: try weights.slice("L\(l).post_norm").offset,
                    gateW:    try weights.slice("L\(l).gate.weight").offset,
                    gateS:    try weights.slice("L\(l).gate.scales").offset,
                    gateB:    try weights.slice("L\(l).gate.biases").offset,
                    upW:      try weights.slice("L\(l).up.weight").offset,
                    upS:      try weights.slice("L\(l).up.scales").offset,
                    upB:      try weights.slice("L\(l).up.biases").offset,
                    downW:    try weights.slice("L\(l).down.weight").offset,
                    downS:    try weights.slice("L\(l).down.scales").offset,
                    downB:    try weights.slice("L\(l).down.biases").offset,
                    gdnSlot:  gdnIdx
                )))
                gdnIdx += 1
            }
        }
        self.numGdnLayers = max(gdnIdx, 1)
        self.numAttnLayers = max(attnIdx, 1)

        func alloc(_ bytes: Int, priv: Bool = false) -> MTLBuffer {
            let sz = max(bytes, 64)
            let mode: MTLResourceOptions = priv ? .storageModePrivate : .storageModeShared
            let b = device.makeBuffer(length: sz, options: mode)!
            if !priv { memset(b.contents(), 0, sz) }
            return b
        }

        // 1. Static scratch arena (~2.6 MB total!)
        self.xBuf          = alloc(cfg.hiddenSize * 2)
        self.xNormBuf      = alloc(cfg.hiddenSize * 2)
        self.gdnProjBuf    = alloc(12352 * 2)
        self.gdnQBuf       = alloc(2048 * 2)
        self.gdnKBuf       = alloc(2048 * 2)
        self.gdnVBuf       = alloc(4096 * 2)
        self.gdnGBuf       = alloc(32 * 4)
        self.gdnBetaBuf    = alloc(32 * 4)
        self.gdnOutBuf     = alloc(4096 * 2)
        self.attnProjBuf   = alloc(10240 * 2)
        self.attnQBuf      = alloc(4096 * 2)
        self.attnOutBuf    = alloc(4096 * 2)
        self.mlpMidBuf     = alloc(cfg.intermediateSize * 2)
        self.sdpaPartOBuf  = alloc(16 * maxSplits * 256 * 4)
        self.sdpaPartMBuf  = alloc(16 * maxSplits * 4)
        self.sdpaPartLBuf  = alloc(16 * maxSplits * 4)
        self.logitsBuf     = alloc(cfg.vocabSize * 4)
        self.argmaxValsBuf = alloc(256 * 4)
        self.argmaxIdxsBuf = alloc(256 * 4)
        self.nextTokBuf    = alloc(16)

        // 2. Static RoPE cos/sin LUT ([budget, 32] fp16)
        let lutElems = options.kvBudget * (cfg.rotaryDim / 2)
        self.cosLutBuf = alloc(lutElems * 2)
        self.sinLutBuf = alloc(lutElems * 2)
        let cosPtr = cosLutBuf.contents().bindMemory(to: Float16.self, capacity: lutElems)
        let sinPtr = sinLutBuf.contents().bindMemory(to: Float16.self, capacity: lutElems)
        let halfRot = cfg.rotaryDim / 2
        var invFreq = [Double](repeating: 0, count: halfRot)
        for i in 0..<halfRot {
            invFreq[i] = 1.0 / pow(cfg.ropeTheta, Double(2 * i) / Double(cfg.rotaryDim))
        }
        for pos in 0..<options.kvBudget {
            for i in 0..<halfRot {
                let ang = Double(pos) * invFreq[i]
                cosPtr[pos * halfRot + i] = Float16(cos(ang))
                sinPtr[pos * halfRot + i] = Float16(sin(ang))
            }
        }

        // 3. Static GDN state buffers
        self.gdnConvLayerStride = 3 * 8192 * 2
        let elemSize = (options.gdnPrecision == .fp16) ? 2 : 4
        self.gdnSsmLayerStride = 32 * 128 * 128 * elemSize
        self.gdnConvStateBuf = alloc(numGdnLayers * gdnConvLayerStride)
        self.gdnSsmStateBuf  = alloc(numGdnLayers * gdnSsmLayerStride)

        // 4. Static StreamingLLM Ring-Buffer KV Cache
        if options.kvMode == .q8 {
            self.kvLayerStride      = cfg.numKvHeads * options.kvBudget * cfg.headDim * 1
            self.kvScaleLayerStride = cfg.numKvHeads * options.kvBudget * (cfg.headDim / 32) * 2
            self.kvKBuf      = alloc(numAttnLayers * kvLayerStride)
            self.kvVBuf      = alloc(numAttnLayers * kvLayerStride)
            self.kvKScaleBuf = alloc(numAttnLayers * kvScaleLayerStride)
            self.kvVScaleBuf = alloc(numAttnLayers * kvScaleLayerStride)
        } else {
            self.kvLayerStride      = cfg.numKvHeads * options.kvBudget * cfg.headDim * 2
            self.kvScaleLayerStride = 0
            self.kvKBuf      = alloc(numAttnLayers * kvLayerStride)
            self.kvVBuf      = alloc(numAttnLayers * kvLayerStride)
            self.kvKScaleBuf = nil
            self.kvVScaleBuf = nil
        }

        self.staticScratchBytes = xBuf.length + xNormBuf.length + gdnProjBuf.length + gdnQBuf.length +
            gdnKBuf.length + gdnVBuf.length + gdnGBuf.length + gdnBetaBuf.length + gdnOutBuf.length +
            attnProjBuf.length + attnQBuf.length + attnOutBuf.length + mlpMidBuf.length +
            sdpaPartOBuf.length + sdpaPartMBuf.length + sdpaPartLBuf.length + logitsBuf.length +
            argmaxValsBuf.length + argmaxIdxsBuf.length + nextTokBuf.length + cosLutBuf.length + sinLutBuf.length
        self.staticGdnBytes = gdnConvStateBuf.length + gdnSsmStateBuf.length
        self.staticKvBytes = kvKBuf.length + kvVBuf.length + (kvKScaleBuf?.length ?? 0) + (kvVScaleBuf?.length ?? 0)
    }

    func resetState() {
        memset(gdnConvStateBuf.contents(), 0, gdnConvStateBuf.length)
        memset(gdnSsmStateBuf.contents(), 0, gdnSsmStateBuf.length)
        kvLength = 0
        kvRingStart = min(opts.sinkSize, opts.kvBudget)
        gdnConvPos = 0
        totalTokensProcessed = 0
        totalEvictions = 0
    }

    /// Directly set ring cache occupancy (useful for benchmarking 8K steady-state decode without 8192 prefill steps!).
    func setRingStateForBenchmark(length: Int, ringStart: Int) {
        self.kvLength = min(length, opts.kvBudget)
        self.kvRingStart = ringStart
    }

    /// Run ONE single decode token through all 32 layers + tied LM head + GPU argmax!
    /// Allocates 0 bytes on GPU. Returns greedy next token ID (and optionally copies logits).
    func stepToken(_ tokenId: UInt32, computeLogits: Bool = true) -> UInt32 {
        // O(1) StreamingLLM Ring-Buffer pointer update (0.000 ms, 0 B copied!)
        let physSlot: Int
        let posQ: Int
        if kvLength < opts.kvBudget {
            physSlot = kvLength
            posQ = kvLength
            kvLength += 1
        } else {
            // Evict oldest window token in O(1)!
            physSlot = kvRingStart
            kvRingStart += 1
            if kvRingStart >= opts.kvBudget { kvRingStart = opts.sinkSize }
            posQ = opts.kvBudget - 1
            totalEvictions += 1
        }
        let curConvPos = gdnConvPos
        gdnConvPos = (gdnConvPos + 1) % 3
        totalTokensProcessed += 1

        // Adaptive split count for FlashDecoding based on active KV length
        let numSplits: Int
        if kvLength <= 128 { numSplits = 1 }
        else if kvLength <= 512 { numSplits = 4 }
        else if kvLength <= 2048 { numSplits = 16 }
        else { numSplits = 32 }

        let wBuf = weights.buffer
        var cmdBuf = queue.makeCommandBuffer()!
        var enc = cmdBuf.makeComputeCommandEncoder()!
        var accumGpuSec: Double = 0.0

        func flushForYield() {
            enc.endEncoding()
            cmdBuf.commit()
            cmdBuf.waitUntilCompleted()
            if cmdBuf.gpuEndTime > cmdBuf.gpuStartTime {
                accumGpuSec += (cmdBuf.gpuEndTime - cmdBuf.gpuStartTime)
            }
            shouldYield?()
            cmdBuf = queue.makeCommandBuffer()!
            enc = cmdBuf.makeComputeCommandEncoder()!
        }

        // 0. Embedding lookup (4-bit affine) -> xBuf
        do {
            var ep = EmbedParams(
                token_id: tokenId,
                hidden_size: UInt32(cfg.hiddenSize),
                packed_k: UInt32(cfg.hiddenSize / 8),
                num_groups: UInt32(cfg.hiddenSize / 64)
            )
            enc.setComputePipelineState(pEmbed)
            enc.setBuffer(wBuf, offset: embedWOff, index: 0)
            enc.setBuffer(wBuf, offset: embedSOff, index: 1)
            enc.setBuffer(wBuf, offset: embedBOff, index: 2)
            enc.setBuffer(xBuf, offset: 0, index: 3)
            enc.setBytes(&ep, length: MemoryLayout<EmbedParams>.size, index: 4)
            enc.dispatchThreads(MTLSize(width: cfg.hiddenSize / 8, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        }

        // 1..32 Transformer layers
        for (layerIdx, plan) in layerPlans.enumerated() {
            if opts.yieldEveryNLayers > 0 && layerIdx > 0 && (layerIdx % opts.yieldEveryNLayers == 0) {
                flushForYield()
            }

            switch plan {
            case .gdn(let L):
                // 1a. Fused RMSNorm + packed in_proj_{qkv,z,b,a} (2560 -> 12352)
                do {
                    var qp = QmvParams(N: 12352, K: UInt32(cfg.hiddenSize),
                                       packed_k: UInt32(cfg.hiddenSize / 8),
                                       num_groups: UInt32(cfg.hiddenSize / 64),
                                       eps: cfg.rmsNormEps, add_res: 0)
                    enc.setComputePipelineState(pFusedRmsQmv)
                    enc.setBuffer(xBuf, offset: 0, index: 0)
                    enc.setBuffer(wBuf, offset: L.inNorm, index: 1)
                    enc.setBuffer(wBuf, offset: L.inAllW, index: 2)
                    enc.setBuffer(wBuf, offset: L.inAllS, index: 3)
                    enc.setBuffer(wBuf, offset: L.inAllB, index: 4)
                    enc.setBuffer(gdnProjBuf, offset: 0, index: 5)
                    enc.setBytes(&qp, length: MemoryLayout<QmvParams>.size, index: 6)
                    enc.dispatchThreadgroups(MTLSize(width: (12352 + 15) / 16, height: 1, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                }
                // 1b. Fused GDN Prep (in-place ring conv_state + Conv1d + SiLU + L2-norm + beta/g)
                do {
                    var gp = GdnPrepParams(conv_pos: UInt32(curConvPos))
                    enc.setComputePipelineState(pGdnPrep)
                    enc.setBuffer(gdnProjBuf, offset: 0, index: 0)
                    enc.setBuffer(gdnConvStateBuf, offset: L.gdnSlot * gdnConvLayerStride, index: 1)
                    enc.setBuffer(wBuf, offset: L.convW, index: 2)
                    enc.setBuffer(wBuf, offset: L.aLog, index: 3)
                    enc.setBuffer(wBuf, offset: L.dtBias, index: 4)
                    enc.setBuffer(gdnQBuf, offset: 0, index: 5)
                    enc.setBuffer(gdnKBuf, offset: 0, index: 6)
                    enc.setBuffer(gdnVBuf, offset: 0, index: 7)
                    enc.setBuffer(gdnGBuf, offset: 0, index: 8)
                    enc.setBuffer(gdnBetaBuf, offset: 0, index: 9)
                    enc.setBytes(&gp, length: MemoryLayout<GdnPrepParams>.size, index: 10)
                    enc.dispatchThreadgroups(MTLSize(width: 64, height: 1, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
                }
                // 1c. Fused GDN Recurrence (IN-PLACE!) + RMSNormGated(out, z)
                do {
                    enc.setComputePipelineState(pGdnStep)
                    enc.setBuffer(gdnQBuf, offset: 0, index: 0)
                    enc.setBuffer(gdnKBuf, offset: 0, index: 1)
                    enc.setBuffer(gdnVBuf, offset: 0, index: 2)
                    enc.setBuffer(gdnGBuf, offset: 0, index: 3)
                    enc.setBuffer(gdnBetaBuf, offset: 0, index: 4)
                    enc.setBuffer(gdnProjBuf, offset: 0, index: 5)
                    enc.setBuffer(wBuf, offset: L.gdnNorm, index: 6)
                    enc.setBuffer(gdnSsmStateBuf, offset: L.gdnSlot * gdnSsmLayerStride, index: 7)
                    enc.setBuffer(gdnOutBuf, offset: 0, index: 8)
                    enc.dispatchThreadgroups(MTLSize(width: 32, height: 1, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                }
                // 1d. out_proj (4096 -> 2560) + residual add into xBuf
                do {
                    var qp = QmvParams(N: UInt32(cfg.hiddenSize), K: 4096, packed_k: 512, num_groups: 64, eps: 0, add_res: 1)
                    enc.setComputePipelineState(pQmvRes)
                    enc.setBuffer(gdnOutBuf, offset: 0, index: 0)
                    enc.setBuffer(wBuf, offset: L.outW, index: 1)
                    enc.setBuffer(wBuf, offset: L.outS, index: 2)
                    enc.setBuffer(wBuf, offset: L.outB, index: 3)
                    enc.setBuffer(xBuf, offset: 0, index: 4)
                    enc.setBytes(&qp, length: MemoryLayout<QmvParams>.size, index: 5)
                    enc.dispatchThreadgroups(MTLSize(width: (cfg.hiddenSize + 3) / 4, height: 1, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                }
                // 1e. Fused MLP: RMSNorm + gate_proj + up_proj + SwiGLU
                encodeMlp(enc: enc, wBuf: wBuf, postNorm: L.postNorm,
                          gateW: L.gateW, gateS: L.gateS, gateB: L.gateB,
                          upW: L.upW, upS: L.upS, upB: L.upB,
                          downW: L.downW, downS: L.downS, downB: L.downB)

            case .attn(let L):
                // 2a. Fused RMSNorm + packed qkv_proj (2560 -> 10240)
                do {
                    var qp = QmvParams(N: 10240, K: UInt32(cfg.hiddenSize),
                                       packed_k: UInt32(cfg.hiddenSize / 8),
                                       num_groups: UInt32(cfg.hiddenSize / 64),
                                       eps: cfg.rmsNormEps, add_res: 0)
                    enc.setComputePipelineState(pFusedRmsQmv)
                    enc.setBuffer(xBuf, offset: 0, index: 0)
                    enc.setBuffer(wBuf, offset: L.inNorm, index: 1)
                    enc.setBuffer(wBuf, offset: L.qkvW, index: 2)
                    enc.setBuffer(wBuf, offset: L.qkvS, index: 3)
                    enc.setBuffer(wBuf, offset: L.qkvB, index: 4)
                    enc.setBuffer(attnProjBuf, offset: 0, index: 5)
                    enc.setBytes(&qp, length: MemoryLayout<QmvParams>.size, index: 6)
                    enc.dispatchThreadgroups(MTLSize(width: (10240 + 15) / 16, height: 1, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                }
                // 2b. Fused q_norm + RoPE(q) + k_norm + IN-PLACE ring KV write (BF16 or Q8)
                let kvOff = L.attnSlot * kvLayerStride
                let kvScaleOff = L.attnSlot * kvScaleLayerStride
                do {
                    var ap = AttnPrepParams(pos_q: UInt32(posQ), phys_slot: UInt32(physSlot),
                                            budget: UInt32(opts.kvBudget), eps: cfg.rmsNormEps)
                    enc.setComputePipelineState(pAttnPrep)
                    enc.setBuffer(attnProjBuf, offset: 0, index: 0)
                    enc.setBuffer(wBuf, offset: L.qNorm, index: 1)
                    enc.setBuffer(wBuf, offset: L.kNorm, index: 2)
                    enc.setBuffer(cosLutBuf, offset: 0, index: 3)
                    enc.setBuffer(sinLutBuf, offset: 0, index: 4)
                    enc.setBuffer(attnQBuf, offset: 0, index: 5)
                    if opts.kvMode == .q8 {
                        enc.setBuffer(kvKBuf, offset: kvOff, index: 6)
                        enc.setBuffer(kvKScaleBuf!, offset: kvScaleOff, index: 7)
                        enc.setBuffer(kvVBuf, offset: kvOff, index: 8)
                        enc.setBuffer(kvVScaleBuf!, offset: kvScaleOff, index: 9)
                        enc.setBytes(&ap, length: MemoryLayout<AttnPrepParams>.size, index: 10)
                    } else {
                        enc.setBuffer(kvKBuf, offset: kvOff, index: 6)
                        enc.setBuffer(kvVBuf, offset: kvOff, index: 7)
                        enc.setBytes(&ap, length: MemoryLayout<AttnPrepParams>.size, index: 8)
                    }
                    enc.dispatchThreadgroups(MTLSize(width: 24, height: 1, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
                }
                // 2c. Ring-Buffer GQA-4 SDPA Pass 1
                var sp = SdpaParams(
                    length: UInt32(kvLength),
                    ring_start: UInt32(kvRingStart),
                    keep: UInt32(opts.sinkSize),
                    budget: UInt32(opts.kvBudget),
                    num_splits: UInt32(numSplits),
                    scale: 1.0 / sqrt(Float(cfg.headDim))
                )
                do {
                    enc.setComputePipelineState(pSdpaP1)
                    enc.setBuffer(attnQBuf, offset: 0, index: 0)
                    if opts.kvMode == .q8 {
                        enc.setBuffer(kvKBuf, offset: kvOff, index: 1)
                        enc.setBuffer(kvKScaleBuf!, offset: kvScaleOff, index: 2)
                        enc.setBuffer(kvVBuf, offset: kvOff, index: 3)
                        enc.setBuffer(kvVScaleBuf!, offset: kvScaleOff, index: 4)
                        enc.setBuffer(cosLutBuf, offset: 0, index: 5)
                        enc.setBuffer(sinLutBuf, offset: 0, index: 6)
                        enc.setBuffer(sdpaPartOBuf, offset: 0, index: 7)
                        enc.setBuffer(sdpaPartMBuf, offset: 0, index: 8)
                        enc.setBuffer(sdpaPartLBuf, offset: 0, index: 9)
                        enc.setBytes(&sp, length: MemoryLayout<SdpaParams>.size, index: 10)
                    } else {
                        enc.setBuffer(kvKBuf, offset: kvOff, index: 1)
                        enc.setBuffer(kvVBuf, offset: kvOff, index: 2)
                        enc.setBuffer(cosLutBuf, offset: 0, index: 3)
                        enc.setBuffer(sinLutBuf, offset: 0, index: 4)
                        enc.setBuffer(sdpaPartOBuf, offset: 0, index: 5)
                        enc.setBuffer(sdpaPartMBuf, offset: 0, index: 6)
                        enc.setBuffer(sdpaPartLBuf, offset: 0, index: 7)
                        enc.setBytes(&sp, length: MemoryLayout<SdpaParams>.size, index: 8)
                    }
                    enc.dispatchThreadgroups(MTLSize(width: numSplits, height: cfg.numKvHeads, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 32, height: 2, depth: 1))
                }
                // 2d. Ring SDPA Pass 2 + FUSED `* sigmoid(gate)`
                do {
                    enc.setComputePipelineState(pSdpaP2Gate)
                    enc.setBuffer(sdpaPartOBuf, offset: 0, index: 0)
                    enc.setBuffer(sdpaPartMBuf, offset: 0, index: 1)
                    enc.setBuffer(sdpaPartLBuf, offset: 0, index: 2)
                    enc.setBuffer(attnProjBuf, offset: 0, index: 3)
                    enc.setBuffer(attnOutBuf, offset: 0, index: 4)
                    enc.setBytes(&sp, length: MemoryLayout<SdpaParams>.size, index: 5)
                    enc.dispatchThreadgroups(MTLSize(width: cfg.numAttnHeads, height: 1, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: cfg.headDim, height: 1, depth: 1))
                }
                // 2e. o_proj (4096 -> 2560) + residual add into xBuf
                do {
                    var qp = QmvParams(N: UInt32(cfg.hiddenSize), K: 4096, packed_k: 512, num_groups: 64, eps: 0, add_res: 1)
                    enc.setComputePipelineState(pQmvRes)
                    enc.setBuffer(attnOutBuf, offset: 0, index: 0)
                    enc.setBuffer(wBuf, offset: L.oW, index: 1)
                    enc.setBuffer(wBuf, offset: L.oS, index: 2)
                    enc.setBuffer(wBuf, offset: L.oB, index: 3)
                    enc.setBuffer(xBuf, offset: 0, index: 4)
                    enc.setBytes(&qp, length: MemoryLayout<QmvParams>.size, index: 5)
                    enc.dispatchThreadgroups(MTLSize(width: (cfg.hiddenSize + 3) / 4, height: 1, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                }
                // 2f. Fused MLP
                encodeMlp(enc: enc, wBuf: wBuf, postNorm: L.postNorm,
                          gateW: L.gateW, gateS: L.gateS, gateB: L.gateB,
                          upW: L.upW, upS: L.upS, upB: L.upB,
                          downW: L.downW, downS: L.downS, downB: L.downB)
            }
        }

        // 3. Final RMSNorm + Tied LM Head + GPU Argmax (skipped on non-final prefill tokens!)
        if computeLogits {
            var rp = RmsNormParams(dim: UInt32(cfg.hiddenSize), eps: cfg.rmsNormEps)
            enc.setComputePipelineState(pRmsNorm)
            enc.setBuffer(xBuf, offset: 0, index: 0)
            enc.setBuffer(wBuf, offset: finalNormOff, index: 1)
            enc.setBuffer(xNormBuf, offset: 0, index: 2)
            enc.setBytes(&rp, length: MemoryLayout<RmsNormParams>.size, index: 3)
            enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

            var lmp = QmvParams(N: UInt32(cfg.vocabSize), K: UInt32(cfg.hiddenSize),
                                packed_k: UInt32(cfg.hiddenSize / 8),
                                num_groups: UInt32(cfg.hiddenSize / 64),
                                eps: 0, add_res: 0)
            enc.setComputePipelineState(pLmHead)
            enc.setBuffer(xNormBuf, offset: 0, index: 0)
            enc.setBuffer(wBuf, offset: embedWOff, index: 1)
            enc.setBuffer(wBuf, offset: embedSOff, index: 2)
            enc.setBuffer(wBuf, offset: embedBOff, index: 3)
            enc.setBuffer(logitsBuf, offset: 0, index: 4)
            enc.setBytes(&lmp, length: MemoryLayout<QmvParams>.size, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: (cfg.vocabSize + 15) / 16, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

            var ap = ArgmaxParams(vocab_size: UInt32(cfg.vocabSize), num_blocks: 256)
            enc.setComputePipelineState(pArgmax1)
            enc.setBuffer(logitsBuf, offset: 0, index: 0)
            enc.setBuffer(argmaxValsBuf, offset: 0, index: 1)
            enc.setBuffer(argmaxIdxsBuf, offset: 0, index: 2)
            enc.setBytes(&ap, length: MemoryLayout<ArgmaxParams>.size, index: 3)
            enc.dispatchThreadgroups(MTLSize(width: 256, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

            enc.setComputePipelineState(pArgmax2)
            enc.setBuffer(argmaxValsBuf, offset: 0, index: 0)
            enc.setBuffer(argmaxIdxsBuf, offset: 0, index: 1)
            enc.setBuffer(nextTokBuf, offset: 0, index: 2)
            enc.setBytes(&ap, length: MemoryLayout<ArgmaxParams>.size, index: 3)
            enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }

        enc.endEncoding()
        cmdBuf.commit()
        cmdBuf.waitUntilCompleted()
        if cmdBuf.gpuEndTime > cmdBuf.gpuStartTime {
            accumGpuSec += (cmdBuf.gpuEndTime - cmdBuf.gpuStartTime)
        }
        self.lastGpuMs = accumGpuSec * 1000.0

        if computeLogits {
            return nextTokBuf.contents().load(as: UInt32.self)
        }
        return 0
    }

    /// Read current `logits` pointer (valid after `stepToken(_, computeLogits: true)`).
    func copyLogits(count: Int? = nil) -> [Float] {
        let n = min(count ?? cfg.vocabSize, cfg.vocabSize)
        let ptr = logitsBuf.contents().bindMemory(to: Float.self, capacity: n)
        return Array(UnsafeBufferPointer(start: ptr, count: n))
    }

    /// Profile per-component GPU execution time (in ms) across one full 32-layer decode token.
    func profileOneToken(_ tokenId: UInt32) -> [String: Double] {
        let physSlot: Int
        let posQ: Int
        if kvLength < opts.kvBudget {
            physSlot = kvLength; posQ = kvLength; kvLength += 1
        } else {
            physSlot = kvRingStart
            kvRingStart = (kvRingStart + 1 >= opts.kvBudget) ? opts.sinkSize : (kvRingStart + 1)
            posQ = opts.kvBudget - 1
            totalEvictions += 1
        }
        let curConvPos = gdnConvPos
        gdnConvPos = (gdnConvPos + 1) % 3
        let numSplits = (kvLength <= 128) ? 1 : (kvLength <= 512 ? 4 : (kvLength <= 2048 ? 16 : 32))
        let wBuf = weights.buffer

        func timed(_ body: (MTLComputeCommandEncoder) -> Void) -> Double {
            let cb = queue.makeCommandBuffer()!
            let e = cb.makeComputeCommandEncoder()!
            body(e)
            e.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()
            return (cb.gpuEndTime - cb.gpuStartTime) * 1000.0
        }

        var tEmbed = 0.0, tGdnIn = 0.0, tGdnCore = 0.0, tGdnOut = 0.0
        var tAttnQkv = 0.0, tAttnPrep = 0.0, tAttnSdpa = 0.0, tAttnOut = 0.0
        var tMlpGateUp = 0.0, tMlpDown = 0.0, tLmHead = 0.0

        tEmbed += timed { enc in
            var ep = EmbedParams(token_id: tokenId, hidden_size: UInt32(cfg.hiddenSize),
                                 packed_k: UInt32(cfg.hiddenSize / 8), num_groups: UInt32(cfg.hiddenSize / 64))
            enc.setComputePipelineState(pEmbed)
            enc.setBuffer(wBuf, offset: embedWOff, index: 0)
            enc.setBuffer(wBuf, offset: embedSOff, index: 1)
            enc.setBuffer(wBuf, offset: embedBOff, index: 2)
            enc.setBuffer(xBuf, offset: 0, index: 3)
            enc.setBytes(&ep, length: MemoryLayout<EmbedParams>.size, index: 4)
            enc.dispatchThreads(MTLSize(width: cfg.hiddenSize / 8, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        }

        for plan in layerPlans {
            switch plan {
            case .gdn(let L):
                tGdnIn += timed { enc in
                    var qp = QmvParams(N: 12352, K: UInt32(cfg.hiddenSize), packed_k: UInt32(cfg.hiddenSize / 8),
                                       num_groups: UInt32(cfg.hiddenSize / 64), eps: cfg.rmsNormEps, add_res: 0)
                    enc.setComputePipelineState(pFusedRmsQmv)
                    enc.setBuffer(xBuf, offset: 0, index: 0); enc.setBuffer(wBuf, offset: L.inNorm, index: 1)
                    enc.setBuffer(wBuf, offset: L.inAllW, index: 2); enc.setBuffer(wBuf, offset: L.inAllS, index: 3)
                    enc.setBuffer(wBuf, offset: L.inAllB, index: 4); enc.setBuffer(gdnProjBuf, offset: 0, index: 5)
                    enc.setBytes(&qp, length: MemoryLayout<QmvParams>.size, index: 6)
                    enc.dispatchThreadgroups(MTLSize(width: (12352 + 15) / 16, height: 1, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                }
                tGdnCore += timed { enc in
                    var gp = GdnPrepParams(conv_pos: UInt32(curConvPos))
                    enc.setComputePipelineState(pGdnPrep)
                    enc.setBuffer(gdnProjBuf, offset: 0, index: 0)
                    enc.setBuffer(gdnConvStateBuf, offset: L.gdnSlot * gdnConvLayerStride, index: 1)
                    enc.setBuffer(wBuf, offset: L.convW, index: 2); enc.setBuffer(wBuf, offset: L.aLog, index: 3)
                    enc.setBuffer(wBuf, offset: L.dtBias, index: 4); enc.setBuffer(gdnQBuf, offset: 0, index: 5)
                    enc.setBuffer(gdnKBuf, offset: 0, index: 6); enc.setBuffer(gdnVBuf, offset: 0, index: 7)
                    enc.setBuffer(gdnGBuf, offset: 0, index: 8); enc.setBuffer(gdnBetaBuf, offset: 0, index: 9)
                    enc.setBytes(&gp, length: MemoryLayout<GdnPrepParams>.size, index: 10)
                    enc.dispatchThreadgroups(MTLSize(width: 64, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))

                    enc.setComputePipelineState(pGdnStep)
                    enc.setBuffer(gdnQBuf, offset: 0, index: 0); enc.setBuffer(gdnKBuf, offset: 0, index: 1)
                    enc.setBuffer(gdnVBuf, offset: 0, index: 2); enc.setBuffer(gdnGBuf, offset: 0, index: 3)
                    enc.setBuffer(gdnBetaBuf, offset: 0, index: 4); enc.setBuffer(gdnProjBuf, offset: 0, index: 5)
                    enc.setBuffer(wBuf, offset: L.gdnNorm, index: 6)
                    enc.setBuffer(gdnSsmStateBuf, offset: L.gdnSlot * gdnSsmLayerStride, index: 7)
                    enc.setBuffer(gdnOutBuf, offset: 0, index: 8)
                    enc.dispatchThreadgroups(MTLSize(width: 32, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                }
                tGdnOut += timed { enc in
                    var qp = QmvParams(N: UInt32(cfg.hiddenSize), K: 4096, packed_k: 512, num_groups: 64, eps: 0, add_res: 1)
                    enc.setComputePipelineState(pQmvRes)
                    enc.setBuffer(gdnOutBuf, offset: 0, index: 0); enc.setBuffer(wBuf, offset: L.outW, index: 1)
                    enc.setBuffer(wBuf, offset: L.outS, index: 2); enc.setBuffer(wBuf, offset: L.outB, index: 3)
                    enc.setBuffer(xBuf, offset: 0, index: 4); enc.setBytes(&qp, length: MemoryLayout<QmvParams>.size, index: 5)
                    enc.dispatchThreadgroups(MTLSize(width: (cfg.hiddenSize + 3) / 4, height: 1, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                }
                tMlpGateUp += timed { enc in
                    var gp = QmvParams(N: UInt32(cfg.intermediateSize), K: UInt32(cfg.hiddenSize),
                                       packed_k: UInt32(cfg.hiddenSize / 8), num_groups: UInt32(cfg.hiddenSize / 64),
                                       eps: cfg.rmsNormEps, add_res: 0)
                    enc.setComputePipelineState(pFusedMlpSwiglu)
                    enc.setBuffer(xBuf, offset: 0, index: 0); enc.setBuffer(wBuf, offset: L.postNorm, index: 1)
                    enc.setBuffer(wBuf, offset: L.gateW, index: 2); enc.setBuffer(wBuf, offset: L.gateS, index: 3)
                    enc.setBuffer(wBuf, offset: L.gateB, index: 4); enc.setBuffer(wBuf, offset: L.upW, index: 5)
                    enc.setBuffer(wBuf, offset: L.upS, index: 6); enc.setBuffer(wBuf, offset: L.upB, index: 7)
                    enc.setBuffer(mlpMidBuf, offset: 0, index: 8); enc.setBytes(&gp, length: MemoryLayout<QmvParams>.size, index: 9)
                    enc.dispatchThreadgroups(MTLSize(width: (cfg.intermediateSize + 7) / 8, height: 1, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                }
                tMlpDown += timed { enc in
                    var dp = QmvParams(N: UInt32(cfg.hiddenSize), K: UInt32(cfg.intermediateSize),
                                       packed_k: UInt32(cfg.intermediateSize / 8), num_groups: UInt32(cfg.intermediateSize / 64),
                                       eps: 0, add_res: 1)
                    enc.setComputePipelineState(pQmvRes)
                    enc.setBuffer(mlpMidBuf, offset: 0, index: 0); enc.setBuffer(wBuf, offset: L.downW, index: 1)
                    enc.setBuffer(wBuf, offset: L.downS, index: 2); enc.setBuffer(wBuf, offset: L.downB, index: 3)
                    enc.setBuffer(xBuf, offset: 0, index: 4); enc.setBytes(&dp, length: MemoryLayout<QmvParams>.size, index: 5)
                    enc.dispatchThreadgroups(MTLSize(width: (cfg.hiddenSize + 3) / 4, height: 1, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                }

            case .attn(let L):
                let kvOff = L.attnSlot * kvLayerStride
                let kvScaleOff = L.attnSlot * kvScaleLayerStride
                tAttnQkv += timed { enc in
                    var qp = QmvParams(N: 10240, K: UInt32(cfg.hiddenSize), packed_k: UInt32(cfg.hiddenSize / 8),
                                       num_groups: UInt32(cfg.hiddenSize / 64), eps: cfg.rmsNormEps, add_res: 0)
                    enc.setComputePipelineState(pFusedRmsQmv)
                    enc.setBuffer(xBuf, offset: 0, index: 0); enc.setBuffer(wBuf, offset: L.inNorm, index: 1)
                    enc.setBuffer(wBuf, offset: L.qkvW, index: 2); enc.setBuffer(wBuf, offset: L.qkvS, index: 3)
                    enc.setBuffer(wBuf, offset: L.qkvB, index: 4); enc.setBuffer(attnProjBuf, offset: 0, index: 5)
                    enc.setBytes(&qp, length: MemoryLayout<QmvParams>.size, index: 6)
                    enc.dispatchThreadgroups(MTLSize(width: (10240 + 15) / 16, height: 1, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                }
                tAttnPrep += timed { enc in
                    var ap = AttnPrepParams(pos_q: UInt32(posQ), phys_slot: UInt32(physSlot), budget: UInt32(opts.kvBudget), eps: cfg.rmsNormEps)
                    enc.setComputePipelineState(pAttnPrep)
                    enc.setBuffer(attnProjBuf, offset: 0, index: 0); enc.setBuffer(wBuf, offset: L.qNorm, index: 1)
                    enc.setBuffer(wBuf, offset: L.kNorm, index: 2); enc.setBuffer(cosLutBuf, offset: 0, index: 3)
                    enc.setBuffer(sinLutBuf, offset: 0, index: 4); enc.setBuffer(attnQBuf, offset: 0, index: 5)
                    if opts.kvMode == .q8 {
                        enc.setBuffer(kvKBuf, offset: kvOff, index: 6); enc.setBuffer(kvKScaleBuf!, offset: kvScaleOff, index: 7)
                        enc.setBuffer(kvVBuf, offset: kvOff, index: 8); enc.setBuffer(kvVScaleBuf!, offset: kvScaleOff, index: 9)
                        enc.setBytes(&ap, length: MemoryLayout<AttnPrepParams>.size, index: 10)
                    } else {
                        enc.setBuffer(kvKBuf, offset: kvOff, index: 6); enc.setBuffer(kvVBuf, offset: kvOff, index: 7)
                        enc.setBytes(&ap, length: MemoryLayout<AttnPrepParams>.size, index: 8)
                    }
                    enc.dispatchThreadgroups(MTLSize(width: 24, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
                }
                tAttnSdpa += timed { enc in
                    var sp = SdpaParams(length: UInt32(kvLength), ring_start: UInt32(kvRingStart), keep: UInt32(opts.sinkSize),
                                        budget: UInt32(opts.kvBudget), num_splits: UInt32(numSplits), scale: 1.0 / sqrt(Float(cfg.headDim)))
                    enc.setComputePipelineState(pSdpaP1)
                    enc.setBuffer(attnQBuf, offset: 0, index: 0)
                    if opts.kvMode == .q8 {
                        enc.setBuffer(kvKBuf, offset: kvOff, index: 1); enc.setBuffer(kvKScaleBuf!, offset: kvScaleOff, index: 2)
                        enc.setBuffer(kvVBuf, offset: kvOff, index: 3); enc.setBuffer(kvVScaleBuf!, offset: kvScaleOff, index: 4)
                        enc.setBuffer(cosLutBuf, offset: 0, index: 5); enc.setBuffer(sinLutBuf, offset: 0, index: 6)
                        enc.setBuffer(sdpaPartOBuf, offset: 0, index: 7); enc.setBuffer(sdpaPartMBuf, offset: 0, index: 8)
                        enc.setBuffer(sdpaPartLBuf, offset: 0, index: 9); enc.setBytes(&sp, length: MemoryLayout<SdpaParams>.size, index: 10)
                    } else {
                        enc.setBuffer(kvKBuf, offset: kvOff, index: 1); enc.setBuffer(kvVBuf, offset: kvOff, index: 2)
                        enc.setBuffer(cosLutBuf, offset: 0, index: 3); enc.setBuffer(sinLutBuf, offset: 0, index: 4)
                        enc.setBuffer(sdpaPartOBuf, offset: 0, index: 5); enc.setBuffer(sdpaPartMBuf, offset: 0, index: 6)
                        enc.setBuffer(sdpaPartLBuf, offset: 0, index: 7); enc.setBytes(&sp, length: MemoryLayout<SdpaParams>.size, index: 8)
                    }
                    enc.dispatchThreadgroups(MTLSize(width: numSplits, height: cfg.numKvHeads, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 32, height: 2, depth: 1))
                    enc.setComputePipelineState(pSdpaP2Gate)
                    enc.setBuffer(sdpaPartOBuf, offset: 0, index: 0); enc.setBuffer(sdpaPartMBuf, offset: 0, index: 1)
                    enc.setBuffer(sdpaPartLBuf, offset: 0, index: 2); enc.setBuffer(attnProjBuf, offset: 0, index: 3)
                    enc.setBuffer(attnOutBuf, offset: 0, index: 4); enc.setBytes(&sp, length: MemoryLayout<SdpaParams>.size, index: 5)
                    enc.dispatchThreadgroups(MTLSize(width: cfg.numAttnHeads, height: 1, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: cfg.headDim, height: 1, depth: 1))
                }
                tAttnOut += timed { enc in
                    var qp = QmvParams(N: UInt32(cfg.hiddenSize), K: 4096, packed_k: 512, num_groups: 64, eps: 0, add_res: 1)
                    enc.setComputePipelineState(pQmvRes)
                    enc.setBuffer(attnOutBuf, offset: 0, index: 0); enc.setBuffer(wBuf, offset: L.oW, index: 1)
                    enc.setBuffer(wBuf, offset: L.oS, index: 2); enc.setBuffer(wBuf, offset: L.oB, index: 3)
                    enc.setBuffer(xBuf, offset: 0, index: 4); enc.setBytes(&qp, length: MemoryLayout<QmvParams>.size, index: 5)
                    enc.dispatchThreadgroups(MTLSize(width: (cfg.hiddenSize + 3) / 4, height: 1, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                }
                tMlpGateUp += timed { enc in
                    var gp = QmvParams(N: UInt32(cfg.intermediateSize), K: UInt32(cfg.hiddenSize),
                                       packed_k: UInt32(cfg.hiddenSize / 8), num_groups: UInt32(cfg.hiddenSize / 64),
                                       eps: cfg.rmsNormEps, add_res: 0)
                    enc.setComputePipelineState(pFusedMlpSwiglu)
                    enc.setBuffer(xBuf, offset: 0, index: 0); enc.setBuffer(wBuf, offset: L.postNorm, index: 1)
                    enc.setBuffer(wBuf, offset: L.gateW, index: 2); enc.setBuffer(wBuf, offset: L.gateS, index: 3)
                    enc.setBuffer(wBuf, offset: L.gateB, index: 4); enc.setBuffer(wBuf, offset: L.upW, index: 5)
                    enc.setBuffer(wBuf, offset: L.upS, index: 6); enc.setBuffer(wBuf, offset: L.upB, index: 7)
                    enc.setBuffer(mlpMidBuf, offset: 0, index: 8); enc.setBytes(&gp, length: MemoryLayout<QmvParams>.size, index: 9)
                    enc.dispatchThreadgroups(MTLSize(width: (cfg.intermediateSize + 7) / 8, height: 1, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                }
                tMlpDown += timed { enc in
                    var dp = QmvParams(N: UInt32(cfg.hiddenSize), K: UInt32(cfg.intermediateSize),
                                       packed_k: UInt32(cfg.intermediateSize / 8), num_groups: UInt32(cfg.intermediateSize / 64),
                                       eps: 0, add_res: 1)
                    enc.setComputePipelineState(pQmvRes)
                    enc.setBuffer(mlpMidBuf, offset: 0, index: 0); enc.setBuffer(wBuf, offset: L.downW, index: 1)
                    enc.setBuffer(wBuf, offset: L.downS, index: 2); enc.setBuffer(wBuf, offset: L.downB, index: 3)
                    enc.setBuffer(xBuf, offset: 0, index: 4); enc.setBytes(&dp, length: MemoryLayout<QmvParams>.size, index: 5)
                    enc.dispatchThreadgroups(MTLSize(width: (cfg.hiddenSize + 3) / 4, height: 1, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                }
            }
        }

        tLmHead += timed { enc in
            var rp = RmsNormParams(dim: UInt32(cfg.hiddenSize), eps: cfg.rmsNormEps)
            enc.setComputePipelineState(pRmsNorm)
            enc.setBuffer(xBuf, offset: 0, index: 0); enc.setBuffer(wBuf, offset: finalNormOff, index: 1)
            enc.setBuffer(xNormBuf, offset: 0, index: 2); enc.setBytes(&rp, length: MemoryLayout<RmsNormParams>.size, index: 3)
            enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

            var lmp = QmvParams(N: UInt32(cfg.vocabSize), K: UInt32(cfg.hiddenSize),
                                packed_k: UInt32(cfg.hiddenSize / 8), num_groups: UInt32(cfg.hiddenSize / 64),
                                eps: 0, add_res: 0)
            enc.setComputePipelineState(pLmHead)
            enc.setBuffer(xNormBuf, offset: 0, index: 0); enc.setBuffer(wBuf, offset: embedWOff, index: 1)
            enc.setBuffer(wBuf, offset: embedSOff, index: 2); enc.setBuffer(wBuf, offset: embedBOff, index: 3)
            enc.setBuffer(logitsBuf, offset: 0, index: 4); enc.setBytes(&lmp, length: MemoryLayout<QmvParams>.size, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: (cfg.vocabSize + 15) / 16, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        }

        let tot = tEmbed + tGdnIn + tGdnCore + tGdnOut + tAttnQkv + tAttnPrep + tAttnSdpa + tAttnOut + tMlpGateUp + tMlpDown + tLmHead
        return [
            "embed_ms": tEmbed,
            "gdn_in_24x_ms": tGdnIn,
            "gdn_core_24x_ms": tGdnCore,
            "gdn_out_24x_ms": tGdnOut,
            "attn_qkv_8x_ms": tAttnQkv,
            "attn_prep_8x_ms": tAttnPrep,
            "attn_sdpa_8x_ms": tAttnSdpa,
            "attn_out_8x_ms": tAttnOut,
            "mlp_gateup_32x_ms": tMlpGateUp,
            "mlp_down_32x_ms": tMlpDown,
            "lm_head_ms": tLmHead,
            "total_gpu_ms": tot,
        ]
    }

    private func encodeMlp(
        enc: MTLComputeCommandEncoder, wBuf: MTLBuffer, postNorm: Int,
        gateW: Int, gateS: Int, gateB: Int,
        upW: Int, upS: Int, upB: Int,
        downW: Int, downS: Int, downB: Int
    ) {
        // Fused RMSNorm + gate_proj + up_proj + SwiGLU
        var gp = QmvParams(N: UInt32(cfg.intermediateSize), K: UInt32(cfg.hiddenSize),
                           packed_k: UInt32(cfg.hiddenSize / 8),
                           num_groups: UInt32(cfg.hiddenSize / 64),
                           eps: cfg.rmsNormEps, add_res: 0)
        enc.setComputePipelineState(pFusedMlpSwiglu)
        enc.setBuffer(xBuf, offset: 0, index: 0)
        enc.setBuffer(wBuf, offset: postNorm, index: 1)
        enc.setBuffer(wBuf, offset: gateW, index: 2)
        enc.setBuffer(wBuf, offset: gateS, index: 3)
        enc.setBuffer(wBuf, offset: gateB, index: 4)
        enc.setBuffer(wBuf, offset: upW, index: 5)
        enc.setBuffer(wBuf, offset: upS, index: 6)
        enc.setBuffer(wBuf, offset: upB, index: 7)
        enc.setBuffer(mlpMidBuf, offset: 0, index: 8)
        enc.setBytes(&gp, length: MemoryLayout<QmvParams>.size, index: 9)
        enc.dispatchThreadgroups(MTLSize(width: (cfg.intermediateSize + 7) / 8, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        // down_proj (9216 -> 2560) + residual add into xBuf
        var dp = QmvParams(N: UInt32(cfg.hiddenSize), K: UInt32(cfg.intermediateSize),
                           packed_k: UInt32(cfg.intermediateSize / 8),
                           num_groups: UInt32(cfg.intermediateSize / 64),
                           eps: 0, add_res: 1)
        enc.setComputePipelineState(pQmvRes)
        enc.setBuffer(mlpMidBuf, offset: 0, index: 0)
        enc.setBuffer(wBuf, offset: downW, index: 1)
        enc.setBuffer(wBuf, offset: downS, index: 2)
        enc.setBuffer(wBuf, offset: downB, index: 3)
        enc.setBuffer(xBuf, offset: 0, index: 4)
        enc.setBytes(&dp, length: MemoryLayout<QmvParams>.size, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: (cfg.hiddenSize + 3) / 4, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    }
}
