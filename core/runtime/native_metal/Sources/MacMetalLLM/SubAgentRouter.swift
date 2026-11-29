import Foundation
import Metal

/// Configuration for the Sub-Agent Slot Pool.
/// Supports heterogeneous KV budgets (e.g. Slot 0 = Main Agent @ 8192, Slots 1..3 = Sub-Agents @ 2048).
struct SubAgentPoolConfig {
    var slotBudgets: [Int] = [8192, 2048, 2048, 2048]
    var sinkSize: Int = 11
    var kvMode: KVQuantMode = .q8
    var gdnPrecision: GDNStatePrecision = .fp16
    var yieldEveryNLayers: Int = 0
}

/// Manages concurrent sub-agent slots and **explicitly routes** execution:
///   - `activeSlots.count == 1` -> routes to the lean `B = 1` single-agent kernels (`Shaders.swift`)
///   - `activeSlots.count >  1` -> routes to the dedicated `B > 1` weight-sharing kernels (`BatchShaders.swift`)
///
/// All slot KV ring buffers and GDN recurrent states live in ONE shared pool, so switching
/// dynamically between `B = 1` and `B = 2..8` requires ZERO state copies and ZERO allocations!
final class SubAgentRouter {
    let device: MTLDevice
    let queue: MTLCommandQueue
    let weights: WeightStore
    let cfg: ModelConfig
    let poolCfg: SubAgentPoolConfig
    let maxSlots: Int

    // Pre-resolved layer plans (shared format with Qwen35Engine)
    private let layerPlans: [Qwen35Engine.LayerPlan]
    private let embedWOff, embedSOff, embedBOff, finalNormOff: Int
    private let numGdnLayers: Int
    private let numAttnLayers: Int

    // B = 1 single-agent pipelines (Shaders.swift)
    private let s1Embed, s1Rms, s1FusedRmsQmv, s1FusedMlp, s1QmvRes, s1LmHead: MTLComputePipelineState
    private let s1GdnPrep, s1GdnStep, s1AttnPrep, s1SdpaP1, s1SdpaP2, s1Argmax1, s1Argmax2: MTLComputePipelineState

    // B > 1 concurrent sub-agent pipelines (BatchShaders.swift):
    //   - Regime 2 (B = 2, 3): register-unrolled scalar weight-sharing (4 rows/TG, ~13-16 ms!)
    //   - Regime 3 (B = 4..8): hardware 8x8 simdgroup_matrix MMA (32 rows/TG, flat up to B=8!)
    private let bEmbed, bRms: MTLComputePipelineState
    private let bSmallQmv, bSmallQmvF16, bSmallSwiglu, bSmallLmHead: [Int: MTLComputePipelineState]
    private let bMmaQmv, bMmaQmvF16, bMmaSwiglu, bMmaLmHead: MTLComputePipelineState
    private let bGdnPrep, bGdnStep, bAttnPrep, bSdpaP1, bSdpaP2, bArgmax1, bArgmax2: MTLComputePipelineState

    // Shared RoPE LUT sized to max(slotBudgets)
    private let cosLutBuf: MTLBuffer
    private let sinLutBuf: MTLBuffer

    // Unified GDN state pool: [maxSlots, numGdnLayers, ...]
    private let gdnConvPoolBuf: MTLBuffer
    private let gdnSsmPoolBuf: MTLBuffer
    private let gdnConvLayerBytes: Int
    private let gdnSsmLayerBytes: Int

    // Unified heterogeneous KV pool: [numAttnLayers, sum(slotBudgets) * 4 * 256]
    private let kvKPoolBuf: MTLBuffer
    private let kvVPoolBuf: MTLBuffer
    private let kvKScalePoolBuf: MTLBuffer?
    private let kvVScalePoolBuf: MTLBuffer?
    private let kvLayerBytes: Int
    private let kvScaleLayerBytes: Int
    private let slotKvElemOffsets: [Int]
    private let slotKvScaleOffsets: [Int]

    // Pre-allocated batched scratch buffers (sized to maxSlots)
    private let xBuf: MTLBuffer
    private let xNormBuf: MTLBuffer
    private let gdnProjBuf: MTLBuffer
    private let gdnQBuf: MTLBuffer
    private let gdnKBuf: MTLBuffer
    private let gdnVBuf: MTLBuffer
    private let gdnGBuf: MTLBuffer
    private let gdnBetaBuf: MTLBuffer
    private let gdnOutBuf: MTLBuffer
    private let attnProjBuf: MTLBuffer
    private let attnQBuf: MTLBuffer
    private let attnOutBuf: MTLBuffer
    private let mlpMidBuf: MTLBuffer
    private let sdpaPartOBuf: MTLBuffer
    private let sdpaPartMBuf: MTLBuffer
    private let sdpaPartLBuf: MTLBuffer
    private let logitsBuf: MTLBuffer
    private let argmaxValsBuf: MTLBuffer
    private let argmaxIdxsBuf: MTLBuffer
    private let nextToksBuf: MTLBuffer

    // Per-slot mutable scalar state (ZERO GPU allocations!)
    struct SlotState {
        var inUse: Bool = false
        var budget: Int
        var sinkSize: Int
        var kvLength: Int = 0
        var kvRingStart: Int
        var gdnConvPos: Int = 0
        var totalEvictions: Int = 0
    }
    private(set) var slots: [SlotState] = []

    private(set) var lastRoute: String = "none"
    private(set) var lastGpuMs: Double = 0.0
    private let maxSplits: Int = 32
    var shouldYield: (() -> Void)? = nil

    let staticScratchBytes: Int
    let staticGdnBytes: Int
    let staticKvBytes: Int

    // Struct mirrors for MSL
    private struct EmbedParams { var token_id, hidden_size, packed_k, num_groups: UInt32 }
    private struct RmsNormParams { var dim: UInt32; var eps: Float }
    private struct QmvParams { var N, K, packed_k, num_groups: UInt32; var eps: Float; var add_res: UInt32 }
    private struct GdnPrepParams { var conv_pos: UInt32 }
    private struct AttnPrepParams { var pos_q, phys_slot, budget: UInt32; var eps: Float }
    private struct SdpaParams { var length, ring_start, keep, budget, num_splits: UInt32; var scale: Float }
    private struct ArgmaxParams { var vocab_size, num_blocks: UInt32 }

    private struct SubAgentSlotMeta {
        var token_id, gdn_slot_idx, kv_elem_off, kv_scale_off: UInt32
        var kv_budget, kv_length, kv_ring_start, keep: UInt32
        var phys_slot, pos_q, conv_pos, num_splits: UInt32
    }
    private struct BatchEmbedParams { var B, hidden_size, packed_k, num_groups: UInt32 }
    private struct BatchRmsParams { var B, dim: UInt32; var eps: Float }
    private struct BatchQmvParams { var B, N, K, packed_k, num_groups, add_res: UInt32 }
    private struct BatchGdnParams { var B, num_gdn_layers, layer_idx: UInt32 }
    private struct BatchAttnParams { var B: UInt32; var eps, scale: Float; var max_splits: UInt32 }
    private struct BatchArgmaxParams { var B, vocab_size, num_blocks: UInt32 }

    init(weights: WeightStore, device: MTLDevice, config: SubAgentPoolConfig = SubAgentPoolConfig()) throws {
        precondition(!config.slotBudgets.isEmpty && config.slotBudgets.count <= 8,
                     "SubAgentRouter supports 1..8 concurrent sub-agent slots")
        self.device = device
        guard let q = device.makeCommandQueue() else {
            throw NSError(domain: "SubAgentRouter", code: 1, userInfo: [NSLocalizedDescriptionKey: "Failed creating MTLCommandQueue"])
        }
        self.queue = q
        self.weights = weights
        self.cfg = weights.config
        self.poolCfg = config
        self.maxSlots = config.slotBudgets.count

        // Compile BOTH shader libraries (B=1 fast path + B>1 sub-agent batch path)
        let compileOpts = MTLCompileOptions()
        if #available(macOS 15.0, *) { compileOpts.mathMode = .fast }
        let lib1 = try device.makeLibrary(source: MetalShaders.source, options: compileOpts)
        let libB = try device.makeLibrary(source: BatchMetalShaders.source, options: compileOpts)

        func pipe(_ lib: MTLLibrary, _ name: String) throws -> MTLComputePipelineState {
            guard let fn = lib.makeFunction(name: name) else {
                throw NSError(domain: "SubAgentRouter", code: 2, userInfo: [NSLocalizedDescriptionKey: "Missing kernel: \(name)"])
            }
            return try device.makeComputePipelineState(function: fn)
        }

        // B = 1 pipelines
        self.s1Embed       = try pipe(lib1, "embed_q4_lookup")
        self.s1Rms         = try pipe(lib1, "rmsnorm_bf16")
        self.s1FusedRmsQmv = try pipe(lib1, "fused_rmsnorm_qmv4")
        self.s1FusedMlp    = try pipe(lib1, "fused_rmsnorm_qmv4_swiglu")
        self.s1QmvRes      = try pipe(lib1, "qmv4_residual")
        self.s1LmHead      = try pipe(lib1, "qmv4_lm_head")
        self.s1GdnPrep     = try pipe(lib1, "fused_gdn_prep_inplace")
        self.s1GdnStep     = try pipe(lib1, config.gdnPrecision == .fp16 ? "fused_gdn_step_norm_fp16" : "fused_gdn_step_norm_fp32")
        self.s1AttnPrep    = try pipe(lib1, config.kvMode == .q8 ? "fused_attn_prep_ring_q8" : "fused_attn_prep_ring_bf16")
        self.s1SdpaP1      = try pipe(lib1, config.kvMode == .q8 ? "ring_sdpa_q8_p1" : "ring_sdpa_bf16_p1")
        self.s1SdpaP2      = try pipe(lib1, "ring_sdpa_p2_sigmoid_gate")
        self.s1Argmax1     = try pipe(lib1, "argmax_stage1")
        self.s1Argmax2     = try pipe(lib1, "argmax_stage2")

        // B > 1 pipelines: Regime 2 (B=2,3 scalar weight-sharing) + Regime 3 (B=4..8 hardware MMA)
        self.bEmbed    = try pipe(libB, "embed_q4_batch")
        self.bRms      = try pipe(libB, "rmsnorm_f16_batch")
        var sq: [Int: MTLComputePipelineState] = [:]
        var sqf: [Int: MTLComputePipelineState] = [:]
        var ssw: [Int: MTLComputePipelineState] = [:]
        var slm: [Int: MTLComputePipelineState] = [:]
        for bs in 2...4 {
            sq[bs]  = try pipe(libB, "qmv4_small_bf16_b\(bs)")
            sqf[bs] = try pipe(libB, "qmv4_small_f16_b\(bs)")
            ssw[bs] = try pipe(libB, "qmv4_swiglu_small_b\(bs)")
            slm[bs] = try pipe(libB, "qmv4_lm_head_small_b\(bs)")
        }
        self.bSmallQmv    = sq
        self.bSmallQmvF16 = sqf
        self.bSmallSwiglu = ssw
        self.bSmallLmHead = slm
        self.bMmaQmv      = try pipe(libB, "qmv4_mma_bf16_batch")
        self.bMmaQmvF16   = try pipe(libB, "qmv4_mma_f16_batch")
        self.bMmaSwiglu   = try pipe(libB, "qmv4_swiglu_mma_batch")
        self.bMmaLmHead   = try pipe(libB, "qmv4_lm_head_mma_batch")
        self.bGdnPrep  = try pipe(libB, "fused_gdn_prep_inplace_batch")
        self.bGdnStep  = try pipe(libB, config.gdnPrecision == .fp16 ? "fused_gdn_step_norm_fp16_batch" : "fused_gdn_step_norm_fp32_batch")
        self.bAttnPrep = try pipe(libB, config.kvMode == .q8 ? "fused_attn_prep_ring_q8_batch" : "fused_attn_prep_ring_bf16_batch")
        self.bSdpaP1   = try pipe(libB, config.kvMode == .q8 ? "ring_sdpa_q8_batch_p1" : "ring_sdpa_bf16_batch_p1")
        self.bSdpaP2   = try pipe(libB, "ring_sdpa_batch_p2_sigmoid_gate")
        self.bArgmax1  = try pipe(libB, "argmax_batch_stage1")
        self.bArgmax2  = try pipe(libB, "argmax_batch_stage2")

        // Resolve weight offsets once
        self.embedWOff    = try weights.slice("embed.weight").offset
        self.embedSOff    = try weights.slice("embed.scales").offset
        self.embedBOff    = try weights.slice("embed.biases").offset
        self.finalNormOff = try weights.slice("final_norm").offset

        var plans: [Qwen35Engine.LayerPlan] = []
        var gdnIdx = 0, attnIdx = 0
        for l in 0..<cfg.numHiddenLayers {
            if cfg.isFullAttn(l) {
                plans.append(.attn(.init(
                    inNorm: try weights.slice("L\(l).in_norm").offset,
                    qkvW: try weights.slice("L\(l).qkv.weight").offset,
                    qkvS: try weights.slice("L\(l).qkv.scales").offset,
                    qkvB: try weights.slice("L\(l).qkv.biases").offset,
                    qNorm: try weights.slice("L\(l).q_norm").offset,
                    kNorm: try weights.slice("L\(l).k_norm").offset,
                    oW: try weights.slice("L\(l).o.weight").offset,
                    oS: try weights.slice("L\(l).o.scales").offset,
                    oB: try weights.slice("L\(l).o.biases").offset,
                    postNorm: try weights.slice("L\(l).post_norm").offset,
                    gateW: try weights.slice("L\(l).gate.weight").offset,
                    gateS: try weights.slice("L\(l).gate.scales").offset,
                    gateB: try weights.slice("L\(l).gate.biases").offset,
                    upW: try weights.slice("L\(l).up.weight").offset,
                    upS: try weights.slice("L\(l).up.scales").offset,
                    upB: try weights.slice("L\(l).up.biases").offset,
                    downW: try weights.slice("L\(l).down.weight").offset,
                    downS: try weights.slice("L\(l).down.scales").offset,
                    downB: try weights.slice("L\(l).down.biases").offset,
                    attnSlot: attnIdx
                )))
                attnIdx += 1
            } else {
                plans.append(.gdn(.init(
                    inNorm: try weights.slice("L\(l).in_norm").offset,
                    inAllW: try weights.slice("L\(l).in_all.weight").offset,
                    inAllS: try weights.slice("L\(l).in_all.scales").offset,
                    inAllB: try weights.slice("L\(l).in_all.biases").offset,
                    convW: try weights.slice("L\(l).conv_w").offset,
                    aLog: try weights.slice("L\(l).A_log").offset,
                    dtBias: try weights.slice("L\(l).dt_bias").offset,
                    gdnNorm: try weights.slice("L\(l).gdn_norm").offset,
                    outW: try weights.slice("L\(l).out.weight").offset,
                    outS: try weights.slice("L\(l).out.scales").offset,
                    outB: try weights.slice("L\(l).out.biases").offset,
                    postNorm: try weights.slice("L\(l).post_norm").offset,
                    gateW: try weights.slice("L\(l).gate.weight").offset,
                    gateS: try weights.slice("L\(l).gate.scales").offset,
                    gateB: try weights.slice("L\(l).gate.biases").offset,
                    upW: try weights.slice("L\(l).up.weight").offset,
                    upS: try weights.slice("L\(l).up.scales").offset,
                    upB: try weights.slice("L\(l).up.biases").offset,
                    downW: try weights.slice("L\(l).down.weight").offset,
                    downS: try weights.slice("L\(l).down.scales").offset,
                    downB: try weights.slice("L\(l).down.biases").offset,
                    gdnSlot: gdnIdx
                )))
                gdnIdx += 1
            }
        }
        self.layerPlans = plans
        self.numGdnLayers = max(gdnIdx, 1)
        self.numAttnLayers = max(attnIdx, 1)

        func alloc(_ bytes: Int) -> MTLBuffer {
            let sz = max(bytes, 64)
            let b = device.makeBuffer(length: sz, options: .storageModeShared)!
            memset(b.contents(), 0, sz)
            return b
        }

        // 1. Batched scratch buffers (sized for maxSlots)
        let B = maxSlots
        self.xBuf          = alloc(B * cfg.hiddenSize * 2)
        self.xNormBuf      = alloc(B * cfg.hiddenSize * 4)
        self.gdnProjBuf    = alloc(B * 12352 * 2)
        self.gdnQBuf       = alloc(B * 2048 * 2)
        self.gdnKBuf       = alloc(B * 2048 * 2)
        self.gdnVBuf       = alloc(B * 4096 * 2)
        self.gdnGBuf       = alloc(B * 32 * 4)
        self.gdnBetaBuf    = alloc(B * 32 * 4)
        self.gdnOutBuf     = alloc(B * 4096 * 2)
        self.attnProjBuf   = alloc(B * 10240 * 2)
        self.attnQBuf      = alloc(B * 4096 * 2)
        self.attnOutBuf    = alloc(B * 4096 * 2)
        self.mlpMidBuf     = alloc(B * cfg.intermediateSize * 2)
        self.sdpaPartOBuf  = alloc(B * 16 * maxSplits * 256 * 4)
        self.sdpaPartMBuf  = alloc(B * 16 * maxSplits * 4)
        self.sdpaPartLBuf  = alloc(B * 16 * maxSplits * 4)
        self.logitsBuf     = alloc(B * cfg.vocabSize * 4)
        self.argmaxValsBuf = alloc(B * 256 * 4)
        self.argmaxIdxsBuf = alloc(B * 256 * 4)
        self.nextToksBuf   = alloc(B * 4)

        // 2. Shared RoPE LUT sized to max(slotBudgets)
        let maxBudget = config.slotBudgets.max() ?? 8192
        let halfRot = cfg.rotaryDim / 2
        let lutElems = maxBudget * halfRot
        self.cosLutBuf = alloc(lutElems * 2)
        self.sinLutBuf = alloc(lutElems * 2)
        let cosPtr = cosLutBuf.contents().bindMemory(to: Float16.self, capacity: lutElems)
        let sinPtr = sinLutBuf.contents().bindMemory(to: Float16.self, capacity: lutElems)
        var invFreq = [Double](repeating: 0, count: halfRot)
        for i in 0..<halfRot { invFreq[i] = 1.0 / pow(cfg.ropeTheta, Double(2 * i) / Double(cfg.rotaryDim)) }
        for pos in 0..<maxBudget {
            for i in 0..<halfRot {
                let ang = Double(pos) * invFreq[i]
                cosPtr[pos * halfRot + i] = Float16(cos(ang))
                sinPtr[pos * halfRot + i] = Float16(sin(ang))
            }
        }

        // 3. Pooled GDN states: [maxSlots, numGdnLayers, ...]
        self.gdnConvLayerBytes = 3 * 8192 * 2
        let ssmElem = (config.gdnPrecision == .fp16) ? 2 : 4
        self.gdnSsmLayerBytes = 32 * 128 * 128 * ssmElem
        self.gdnConvPoolBuf = alloc(maxSlots * numGdnLayers * gdnConvLayerBytes)
        self.gdnSsmPoolBuf  = alloc(maxSlots * numGdnLayers * gdnSsmLayerBytes)

        // 4. Pooled heterogeneous KV ring buffers: [numAttnLayers, sum(slotBudgets)]
        var elemOffs: [Int] = []
        var scaleOffs: [Int] = []
        var curElem = 0
        var curScale = 0
        for b in config.slotBudgets {
            elemOffs.append(curElem)
            scaleOffs.append(curScale)
            curElem  += cfg.numKvHeads * b * cfg.headDim
            curScale += cfg.numKvHeads * b * (cfg.headDim / 32)
        }
        self.slotKvElemOffsets = elemOffs
        self.slotKvScaleOffsets = scaleOffs
        let kvElemSize = (config.kvMode == .q8) ? 1 : 2
        self.kvLayerBytes = curElem * kvElemSize
        self.kvScaleLayerBytes = (config.kvMode == .q8) ? (curScale * 2) : 0
        self.kvKPoolBuf = alloc(numAttnLayers * kvLayerBytes)
        self.kvVPoolBuf = alloc(numAttnLayers * kvLayerBytes)
        if config.kvMode == .q8 {
            self.kvKScalePoolBuf = alloc(numAttnLayers * kvScaleLayerBytes)
            self.kvVScalePoolBuf = alloc(numAttnLayers * kvScaleLayerBytes)
        } else {
            self.kvKScalePoolBuf = nil
            self.kvVScalePoolBuf = nil
        }

        for b in config.slotBudgets {
            let sk = min(config.sinkSize, b)
            self.slots.append(SlotState(inUse: false, budget: b, sinkSize: sk, kvLength: 0, kvRingStart: sk, gdnConvPos: 0, totalEvictions: 0))
        }

        self.staticScratchBytes = xBuf.length + xNormBuf.length + gdnProjBuf.length + gdnQBuf.length +
            gdnKBuf.length + gdnVBuf.length + gdnGBuf.length + gdnBetaBuf.length + gdnOutBuf.length +
            attnProjBuf.length + attnQBuf.length + attnOutBuf.length + mlpMidBuf.length +
            sdpaPartOBuf.length + sdpaPartMBuf.length + sdpaPartLBuf.length + logitsBuf.length +
            argmaxValsBuf.length + argmaxIdxsBuf.length + nextToksBuf.length + cosLutBuf.length + sinLutBuf.length
        self.staticGdnBytes = gdnConvPoolBuf.length + gdnSsmPoolBuf.length
        self.staticKvBytes = kvKPoolBuf.length + kvVPoolBuf.length + (kvKScalePoolBuf?.length ?? 0) + (kvVScalePoolBuf?.length ?? 0)
    }

    /// Reset a single sub-agent slot cleanly (zeros only that slot's GDN state, O(1) KV reset!).
    func resetSlot(_ slotId: Int) {
        let convSlotBytes = numGdnLayers * gdnConvLayerBytes
        let ssmSlotBytes  = numGdnLayers * gdnSsmLayerBytes
        memset(gdnConvPoolBuf.contents().advanced(by: slotId * convSlotBytes), 0, convSlotBytes)
        memset(gdnSsmPoolBuf.contents().advanced(by: slotId * ssmSlotBytes), 0, ssmSlotBytes)
        slots[slotId].kvLength = 0
        slots[slotId].kvRingStart = slots[slotId].sinkSize
        slots[slotId].gdnConvPos = 0
        slots[slotId].totalEvictions = 0
        slots[slotId].inUse = true
    }

    func setSlotRingForBenchmark(_ slotId: Int, length: Int) {
        let b = slots[slotId].budget
        let sk = slots[slotId].sinkSize
        slots[slotId].kvLength = min(length, b)
        slots[slotId].kvRingStart = (length >= b) ? min(sk + 37, b - 1) : sk
        slots[slotId].inUse = true
    }

    /// Advance one token for `active` sub-agents `(slotId, tokenId)`.
    /// **Explicitly routes**:
    ///   - `active.count == 1` -> `B = 1` single-agent fast path (`Shaders.swift`)
    ///   - `active.count >  1` -> `B > 1` weight-sharing sub-agent batch path (`BatchShaders.swift`)
    func step(active: [(slotId: Int, tokenId: UInt32)], computeLogits: Bool = true) -> [UInt32] {
        precondition(!active.isEmpty && active.count <= maxSlots)
        if active.count == 1 {
            self.lastRoute = "B=1_single_agent"
            return [stepSingle(slotId: active[0].slotId, tokenId: active[0].tokenId, computeLogits: computeLogits)]
        } else if active.count <= 4 {
            self.lastRoute = "B=\(active.count)_small_batch"
            return stepBatch(active: active, computeLogits: computeLogits)
        } else {
            self.lastRoute = "B=\(active.count)_mma_tensor"
            return stepBatch(active: active, computeLogits: computeLogits)
        }
    }

    func copyLogits(batchIndex: Int = 0) -> [Float] {
        let ptr = logitsBuf.contents().bindMemory(to: Float.self, capacity: maxSlots * cfg.vocabSize)
        return Array(UnsafeBufferPointer(start: ptr.advanced(by: batchIndex * cfg.vocabSize), count: cfg.vocabSize))
    }

    private func advanceSlotMeta(slotId: Int, tokenId: UInt32) -> SubAgentSlotMeta {
        var st = slots[slotId]
        let physSlot: Int
        let posQ: Int
        if st.kvLength < st.budget {
            physSlot = st.kvLength
            posQ = st.kvLength
            st.kvLength += 1
        } else {
            physSlot = st.kvRingStart
            st.kvRingStart += 1
            if st.kvRingStart >= st.budget { st.kvRingStart = st.sinkSize }
            posQ = st.budget - 1
            st.totalEvictions += 1
        }
        let curConvPos = st.gdnConvPos
        st.gdnConvPos = (st.gdnConvPos + 1) % 3
        st.inUse = true
        slots[slotId] = st

        let ns: Int
        if st.kvLength <= 128 { ns = 1 }
        else if st.kvLength <= 512 { ns = 4 }
        else if st.kvLength <= 2048 { ns = 16 }
        else { ns = 32 }

        return SubAgentSlotMeta(
            token_id: tokenId,
            gdn_slot_idx: UInt32(slotId),
            kv_elem_off: UInt32(slotKvElemOffsets[slotId]),
            kv_scale_off: UInt32(slotKvScaleOffsets[slotId]),
            kv_budget: UInt32(st.budget),
            kv_length: UInt32(st.kvLength),
            kv_ring_start: UInt32(st.kvRingStart),
            keep: UInt32(st.sinkSize),
            phys_slot: UInt32(physSlot),
            pos_q: UInt32(posQ),
            conv_pos: UInt32(curConvPos),
            num_splits: UInt32(ns)
        )
    }

    // =========================================================================
    // ROUTE 1: B = 1 Single-Agent Fast Path (exact Shaders.swift kernels!)
    // =========================================================================
    private func stepSingle(slotId: Int, tokenId: UInt32, computeLogits: Bool) -> UInt32 {
        let meta = advanceSlotMeta(slotId: slotId, tokenId: tokenId)
        let wBuf = weights.buffer
        let kvElemSize = (poolCfg.kvMode == .q8) ? 1 : 2

        var cmdBuf = queue.makeCommandBuffer()!
        var enc = cmdBuf.makeComputeCommandEncoder()!
        var accumGpuSec = 0.0

        func flushYield() {
            enc.endEncoding(); cmdBuf.commit(); cmdBuf.waitUntilCompleted()
            if cmdBuf.gpuEndTime > cmdBuf.gpuStartTime { accumGpuSec += (cmdBuf.gpuEndTime - cmdBuf.gpuStartTime) }
            shouldYield?()
            cmdBuf = queue.makeCommandBuffer()!; enc = cmdBuf.makeComputeCommandEncoder()!
        }

        // Embed
        do {
            var ep = EmbedParams(token_id: tokenId, hidden_size: UInt32(cfg.hiddenSize),
                                 packed_k: UInt32(cfg.hiddenSize / 8), num_groups: UInt32(cfg.hiddenSize / 64))
            enc.setComputePipelineState(s1Embed)
            enc.setBuffer(wBuf, offset: embedWOff, index: 0); enc.setBuffer(wBuf, offset: embedSOff, index: 1)
            enc.setBuffer(wBuf, offset: embedBOff, index: 2); enc.setBuffer(xBuf, offset: 0, index: 3)
            enc.setBytes(&ep, length: MemoryLayout<EmbedParams>.size, index: 4)
            enc.dispatchThreads(MTLSize(width: cfg.hiddenSize / 8, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        }

        for (layerIdx, plan) in layerPlans.enumerated() {
            if poolCfg.yieldEveryNLayers > 0 && layerIdx > 0 && (layerIdx % poolCfg.yieldEveryNLayers == 0) { flushYield() }
            switch plan {
            case .gdn(let L):
                let convOff = (slotId * numGdnLayers + L.gdnSlot) * gdnConvLayerBytes
                let ssmOff  = (slotId * numGdnLayers + L.gdnSlot) * gdnSsmLayerBytes
                do {
                    var qp = QmvParams(N: 12352, K: UInt32(cfg.hiddenSize), packed_k: UInt32(cfg.hiddenSize / 8),
                                       num_groups: UInt32(cfg.hiddenSize / 64), eps: cfg.rmsNormEps, add_res: 0)
                    enc.setComputePipelineState(s1FusedRmsQmv)
                    enc.setBuffer(xBuf, offset: 0, index: 0); enc.setBuffer(wBuf, offset: L.inNorm, index: 1)
                    enc.setBuffer(wBuf, offset: L.inAllW, index: 2); enc.setBuffer(wBuf, offset: L.inAllS, index: 3)
                    enc.setBuffer(wBuf, offset: L.inAllB, index: 4); enc.setBuffer(gdnProjBuf, offset: 0, index: 5)
                    enc.setBytes(&qp, length: MemoryLayout<QmvParams>.size, index: 6)
                    enc.dispatchThreadgroups(MTLSize(width: (12352 + 15) / 16, height: 1, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                }
                do {
                    var gp = GdnPrepParams(conv_pos: meta.conv_pos)
                    enc.setComputePipelineState(s1GdnPrep)
                    enc.setBuffer(gdnProjBuf, offset: 0, index: 0); enc.setBuffer(gdnConvPoolBuf, offset: convOff, index: 1)
                    enc.setBuffer(wBuf, offset: L.convW, index: 2); enc.setBuffer(wBuf, offset: L.aLog, index: 3)
                    enc.setBuffer(wBuf, offset: L.dtBias, index: 4); enc.setBuffer(gdnQBuf, offset: 0, index: 5)
                    enc.setBuffer(gdnKBuf, offset: 0, index: 6); enc.setBuffer(gdnVBuf, offset: 0, index: 7)
                    enc.setBuffer(gdnGBuf, offset: 0, index: 8); enc.setBuffer(gdnBetaBuf, offset: 0, index: 9)
                    enc.setBytes(&gp, length: MemoryLayout<GdnPrepParams>.size, index: 10)
                    enc.dispatchThreadgroups(MTLSize(width: 64, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
                }
                do {
                    enc.setComputePipelineState(s1GdnStep)
                    enc.setBuffer(gdnQBuf, offset: 0, index: 0); enc.setBuffer(gdnKBuf, offset: 0, index: 1)
                    enc.setBuffer(gdnVBuf, offset: 0, index: 2); enc.setBuffer(gdnGBuf, offset: 0, index: 3)
                    enc.setBuffer(gdnBetaBuf, offset: 0, index: 4); enc.setBuffer(gdnProjBuf, offset: 0, index: 5)
                    enc.setBuffer(wBuf, offset: L.gdnNorm, index: 6); enc.setBuffer(gdnSsmPoolBuf, offset: ssmOff, index: 7)
                    enc.setBuffer(gdnOutBuf, offset: 0, index: 8)
                    enc.dispatchThreadgroups(MTLSize(width: 32, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                }
                do {
                    var qp = QmvParams(N: UInt32(cfg.hiddenSize), K: 4096, packed_k: 512, num_groups: 64, eps: 0, add_res: 1)
                    enc.setComputePipelineState(s1QmvRes)
                    enc.setBuffer(gdnOutBuf, offset: 0, index: 0); enc.setBuffer(wBuf, offset: L.outW, index: 1)
                    enc.setBuffer(wBuf, offset: L.outS, index: 2); enc.setBuffer(wBuf, offset: L.outB, index: 3)
                    enc.setBuffer(xBuf, offset: 0, index: 4); enc.setBytes(&qp, length: MemoryLayout<QmvParams>.size, index: 5)
                    enc.dispatchThreadgroups(MTLSize(width: (cfg.hiddenSize + 3) / 4, height: 1, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                }
                encodeSingleMlp(enc, wBuf, L.postNorm, L.gateW, L.gateS, L.gateB, L.upW, L.upS, L.upB, L.downW, L.downS, L.downB)

            case .attn(let L):
                let kvOff = L.attnSlot * kvLayerBytes + slotKvElemOffsets[slotId] * kvElemSize
                let kvScaleOff = L.attnSlot * kvScaleLayerBytes + slotKvScaleOffsets[slotId] * 2
                do {
                    var qp = QmvParams(N: 10240, K: UInt32(cfg.hiddenSize), packed_k: UInt32(cfg.hiddenSize / 8),
                                       num_groups: UInt32(cfg.hiddenSize / 64), eps: cfg.rmsNormEps, add_res: 0)
                    enc.setComputePipelineState(s1FusedRmsQmv)
                    enc.setBuffer(xBuf, offset: 0, index: 0); enc.setBuffer(wBuf, offset: L.inNorm, index: 1)
                    enc.setBuffer(wBuf, offset: L.qkvW, index: 2); enc.setBuffer(wBuf, offset: L.qkvS, index: 3)
                    enc.setBuffer(wBuf, offset: L.qkvB, index: 4); enc.setBuffer(attnProjBuf, offset: 0, index: 5)
                    enc.setBytes(&qp, length: MemoryLayout<QmvParams>.size, index: 6)
                    enc.dispatchThreadgroups(MTLSize(width: (10240 + 15) / 16, height: 1, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                }
                do {
                    var ap = AttnPrepParams(pos_q: meta.pos_q, phys_slot: meta.phys_slot, budget: meta.kv_budget, eps: cfg.rmsNormEps)
                    enc.setComputePipelineState(s1AttnPrep)
                    enc.setBuffer(attnProjBuf, offset: 0, index: 0); enc.setBuffer(wBuf, offset: L.qNorm, index: 1)
                    enc.setBuffer(wBuf, offset: L.kNorm, index: 2); enc.setBuffer(cosLutBuf, offset: 0, index: 3)
                    enc.setBuffer(sinLutBuf, offset: 0, index: 4); enc.setBuffer(attnQBuf, offset: 0, index: 5)
                    if poolCfg.kvMode == .q8 {
                        enc.setBuffer(kvKPoolBuf, offset: kvOff, index: 6); enc.setBuffer(kvKScalePoolBuf!, offset: kvScaleOff, index: 7)
                        enc.setBuffer(kvVPoolBuf, offset: kvOff, index: 8); enc.setBuffer(kvVScalePoolBuf!, offset: kvScaleOff, index: 9)
                        enc.setBytes(&ap, length: MemoryLayout<AttnPrepParams>.size, index: 10)
                    } else {
                        enc.setBuffer(kvKPoolBuf, offset: kvOff, index: 6); enc.setBuffer(kvVPoolBuf, offset: kvOff, index: 7)
                        enc.setBytes(&ap, length: MemoryLayout<AttnPrepParams>.size, index: 8)
                    }
                    enc.dispatchThreadgroups(MTLSize(width: 24, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
                }
                var sp = SdpaParams(length: meta.kv_length, ring_start: meta.kv_ring_start, keep: meta.keep,
                                    budget: meta.kv_budget, num_splits: meta.num_splits, scale: 1.0 / sqrt(Float(cfg.headDim)))
                do {
                    enc.setComputePipelineState(s1SdpaP1)
                    enc.setBuffer(attnQBuf, offset: 0, index: 0)
                    if poolCfg.kvMode == .q8 {
                        enc.setBuffer(kvKPoolBuf, offset: kvOff, index: 1); enc.setBuffer(kvKScalePoolBuf!, offset: kvScaleOff, index: 2)
                        enc.setBuffer(kvVPoolBuf, offset: kvOff, index: 3); enc.setBuffer(kvVScalePoolBuf!, offset: kvScaleOff, index: 4)
                        enc.setBuffer(cosLutBuf, offset: 0, index: 5); enc.setBuffer(sinLutBuf, offset: 0, index: 6)
                        enc.setBuffer(sdpaPartOBuf, offset: 0, index: 7); enc.setBuffer(sdpaPartMBuf, offset: 0, index: 8)
                        enc.setBuffer(sdpaPartLBuf, offset: 0, index: 9); enc.setBytes(&sp, length: MemoryLayout<SdpaParams>.size, index: 10)
                    } else {
                        enc.setBuffer(kvKPoolBuf, offset: kvOff, index: 1); enc.setBuffer(kvVPoolBuf, offset: kvOff, index: 2)
                        enc.setBuffer(cosLutBuf, offset: 0, index: 3); enc.setBuffer(sinLutBuf, offset: 0, index: 4)
                        enc.setBuffer(sdpaPartOBuf, offset: 0, index: 5); enc.setBuffer(sdpaPartMBuf, offset: 0, index: 6)
                        enc.setBuffer(sdpaPartLBuf, offset: 0, index: 7); enc.setBytes(&sp, length: MemoryLayout<SdpaParams>.size, index: 8)
                    }
                    enc.dispatchThreadgroups(MTLSize(width: Int(meta.num_splits), height: cfg.numKvHeads, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 32, height: 2, depth: 1))
                    enc.setComputePipelineState(s1SdpaP2)
                    enc.setBuffer(sdpaPartOBuf, offset: 0, index: 0); enc.setBuffer(sdpaPartMBuf, offset: 0, index: 1)
                    enc.setBuffer(sdpaPartLBuf, offset: 0, index: 2); enc.setBuffer(attnProjBuf, offset: 0, index: 3)
                    enc.setBuffer(attnOutBuf, offset: 0, index: 4); enc.setBytes(&sp, length: MemoryLayout<SdpaParams>.size, index: 5)
                    enc.dispatchThreadgroups(MTLSize(width: cfg.numAttnHeads, height: 1, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: cfg.headDim, height: 1, depth: 1))
                }
                do {
                    var qp = QmvParams(N: UInt32(cfg.hiddenSize), K: 4096, packed_k: 512, num_groups: 64, eps: 0, add_res: 1)
                    enc.setComputePipelineState(s1QmvRes)
                    enc.setBuffer(attnOutBuf, offset: 0, index: 0); enc.setBuffer(wBuf, offset: L.oW, index: 1)
                    enc.setBuffer(wBuf, offset: L.oS, index: 2); enc.setBuffer(wBuf, offset: L.oB, index: 3)
                    enc.setBuffer(xBuf, offset: 0, index: 4); enc.setBytes(&qp, length: MemoryLayout<QmvParams>.size, index: 5)
                    enc.dispatchThreadgroups(MTLSize(width: (cfg.hiddenSize + 3) / 4, height: 1, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                }
                encodeSingleMlp(enc, wBuf, L.postNorm, L.gateW, L.gateS, L.gateB, L.upW, L.upS, L.upB, L.downW, L.downS, L.downB)
            }
        }

        if computeLogits {
            var rp = RmsNormParams(dim: UInt32(cfg.hiddenSize), eps: cfg.rmsNormEps)
            enc.setComputePipelineState(s1Rms)
            enc.setBuffer(xBuf, offset: 0, index: 0); enc.setBuffer(wBuf, offset: finalNormOff, index: 1)
            enc.setBuffer(xNormBuf, offset: 0, index: 2); enc.setBytes(&rp, length: MemoryLayout<RmsNormParams>.size, index: 3)
            enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

            var lmp = QmvParams(N: UInt32(cfg.vocabSize), K: UInt32(cfg.hiddenSize), packed_k: UInt32(cfg.hiddenSize / 8),
                                num_groups: UInt32(cfg.hiddenSize / 64), eps: 0, add_res: 0)
            enc.setComputePipelineState(s1LmHead)
            enc.setBuffer(xNormBuf, offset: 0, index: 0); enc.setBuffer(wBuf, offset: embedWOff, index: 1)
            enc.setBuffer(wBuf, offset: embedSOff, index: 2); enc.setBuffer(wBuf, offset: embedBOff, index: 3)
            enc.setBuffer(logitsBuf, offset: 0, index: 4); enc.setBytes(&lmp, length: MemoryLayout<QmvParams>.size, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: (cfg.vocabSize + 15) / 16, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

            var ap = ArgmaxParams(vocab_size: UInt32(cfg.vocabSize), num_blocks: 256)
            enc.setComputePipelineState(s1Argmax1)
            enc.setBuffer(logitsBuf, offset: 0, index: 0); enc.setBuffer(argmaxValsBuf, offset: 0, index: 1)
            enc.setBuffer(argmaxIdxsBuf, offset: 0, index: 2); enc.setBytes(&ap, length: MemoryLayout<ArgmaxParams>.size, index: 3)
            enc.dispatchThreadgroups(MTLSize(width: 256, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

            enc.setComputePipelineState(s1Argmax2)
            enc.setBuffer(argmaxValsBuf, offset: 0, index: 0); enc.setBuffer(argmaxIdxsBuf, offset: 0, index: 1)
            enc.setBuffer(nextToksBuf, offset: 0, index: 2); enc.setBytes(&ap, length: MemoryLayout<ArgmaxParams>.size, index: 3)
            enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }

        enc.endEncoding(); cmdBuf.commit(); cmdBuf.waitUntilCompleted()
        if cmdBuf.gpuEndTime > cmdBuf.gpuStartTime { accumGpuSec += (cmdBuf.gpuEndTime - cmdBuf.gpuStartTime) }
        self.lastGpuMs = accumGpuSec * 1000.0
        return computeLogits ? nextToksBuf.contents().load(as: UInt32.self) : 0
    }

    private func encodeSingleMlp(
        _ enc: MTLComputeCommandEncoder, _ wBuf: MTLBuffer, _ postNorm: Int,
        _ gW: Int, _ gS: Int, _ gB: Int, _ uW: Int, _ uS: Int, _ uB: Int, _ dW: Int, _ dS: Int, _ dB: Int
    ) {
        var gp = QmvParams(N: UInt32(cfg.intermediateSize), K: UInt32(cfg.hiddenSize),
                           packed_k: UInt32(cfg.hiddenSize / 8), num_groups: UInt32(cfg.hiddenSize / 64),
                           eps: cfg.rmsNormEps, add_res: 0)
        enc.setComputePipelineState(s1FusedMlp)
        enc.setBuffer(xBuf, offset: 0, index: 0); enc.setBuffer(wBuf, offset: postNorm, index: 1)
        enc.setBuffer(wBuf, offset: gW, index: 2); enc.setBuffer(wBuf, offset: gS, index: 3); enc.setBuffer(wBuf, offset: gB, index: 4)
        enc.setBuffer(wBuf, offset: uW, index: 5); enc.setBuffer(wBuf, offset: uS, index: 6); enc.setBuffer(wBuf, offset: uB, index: 7)
        enc.setBuffer(mlpMidBuf, offset: 0, index: 8); enc.setBytes(&gp, length: MemoryLayout<QmvParams>.size, index: 9)
        enc.dispatchThreadgroups(MTLSize(width: (cfg.intermediateSize + 7) / 8, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        var dp = QmvParams(N: UInt32(cfg.hiddenSize), K: UInt32(cfg.intermediateSize),
                           packed_k: UInt32(cfg.intermediateSize / 8), num_groups: UInt32(cfg.intermediateSize / 64),
                           eps: 0, add_res: 1)
        enc.setComputePipelineState(s1QmvRes)
        enc.setBuffer(mlpMidBuf, offset: 0, index: 0); enc.setBuffer(wBuf, offset: dW, index: 1)
        enc.setBuffer(wBuf, offset: dS, index: 2); enc.setBuffer(wBuf, offset: dB, index: 3)
        enc.setBuffer(xBuf, offset: 0, index: 4); enc.setBytes(&dp, length: MemoryLayout<QmvParams>.size, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: (cfg.hiddenSize + 3) / 4, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    }

    // =========================================================================
    // ROUTE 2: B > 1 Concurrent Sub-Agent Weight-Sharing Path (BatchShaders.swift)
    // =========================================================================
    private func stepBatch(active: [(slotId: Int, tokenId: UInt32)], computeLogits: Bool) -> [UInt32] {
        let B = active.count
        var metas: [SubAgentSlotMeta] = []
        metas.reserveCapacity(B)
        var maxActiveSplits = 1
        for (sid, tid) in active {
            let m = advanceSlotMeta(slotId: sid, tokenId: tid)
            if Int(m.num_splits) > maxActiveSplits { maxActiveSplits = Int(m.num_splits) }
            metas.append(m)
        }
        let metaBytes = metas.count * MemoryLayout<SubAgentSlotMeta>.stride
        let wBuf = weights.buffer

        var cmdBuf = queue.makeCommandBuffer()!
        var enc = cmdBuf.makeComputeCommandEncoder()!
        var accumGpuSec = 0.0

        func flushYield() {
            enc.endEncoding(); cmdBuf.commit(); cmdBuf.waitUntilCompleted()
            if cmdBuf.gpuEndTime > cmdBuf.gpuStartTime { accumGpuSec += (cmdBuf.gpuEndTime - cmdBuf.gpuStartTime) }
            shouldYield?()
            cmdBuf = queue.makeCommandBuffer()!; enc = cmdBuf.makeComputeCommandEncoder()!
        }

        func encodeRmsBatch(_ normOff: Int) {
            var rp = BatchRmsParams(B: UInt32(B), dim: UInt32(cfg.hiddenSize), eps: cfg.rmsNormEps)
            enc.setComputePipelineState(bRms)
            enc.setBuffer(xBuf, offset: 0, index: 0)
            enc.setBuffer(wBuf, offset: normOff, index: 1)
            enc.setBuffer(xNormBuf, offset: 0, index: 2)
            enc.setBytes(&rp, length: MemoryLayout<BatchRmsParams>.size, index: 3)
            enc.dispatchThreadgroups(MTLSize(width: B, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }

        let useSmall = (B <= 4)
        let rowsPerTG = useSmall ? 4 : 32
        let pQmv    = useSmall ? bSmallQmv[B]!    : bMmaQmv
        let pQmvF16 = useSmall ? bSmallQmvF16[B]! : bMmaQmvF16
        let pSwiglu = useSmall ? bSmallSwiglu[B]! : bMmaSwiglu
        let pLmHead = useSmall ? bSmallLmHead[B]! : bMmaLmHead

        func encodeQmvBatch(_ inBuf: MTLBuffer, _ wO: Int, _ sO: Int, _ bO: Int, _ outBuf: MTLBuffer, N: Int, K: Int, addRes: Bool, inputF32: Bool = false) {
            var qp = BatchQmvParams(B: UInt32(B), N: UInt32(N), K: UInt32(K),
                                    packed_k: UInt32(K / 8), num_groups: UInt32(K / 64), add_res: addRes ? 1 : 0)
            enc.setComputePipelineState(inputF32 ? pQmvF16 : pQmv)
            enc.setBuffer(inBuf, offset: 0, index: 0)
            enc.setBuffer(wBuf, offset: wO, index: 1); enc.setBuffer(wBuf, offset: sO, index: 2); enc.setBuffer(wBuf, offset: bO, index: 3)
            enc.setBuffer(outBuf, offset: 0, index: 4)
            enc.setBytes(&qp, length: MemoryLayout<BatchQmvParams>.size, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: (N + rowsPerTG - 1) / rowsPerTG, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        }

        func encodeMlpBatch(_ postNorm: Int, _ gW: Int, _ gS: Int, _ gB: Int,
                            _ uW: Int, _ uS: Int, _ uB: Int, _ dW: Int, _ dS: Int, _ dB: Int) {
            encodeRmsBatch(postNorm)
            var gp = BatchQmvParams(B: UInt32(B), N: UInt32(cfg.intermediateSize), K: UInt32(cfg.hiddenSize),
                                    packed_k: UInt32(cfg.hiddenSize / 8), num_groups: UInt32(cfg.hiddenSize / 64), add_res: 0)
            enc.setComputePipelineState(pSwiglu)
            enc.setBuffer(xNormBuf, offset: 0, index: 0)
            enc.setBuffer(wBuf, offset: gW, index: 1); enc.setBuffer(wBuf, offset: gS, index: 2); enc.setBuffer(wBuf, offset: gB, index: 3)
            enc.setBuffer(wBuf, offset: uW, index: 4); enc.setBuffer(wBuf, offset: uS, index: 5); enc.setBuffer(wBuf, offset: uB, index: 6)
            enc.setBuffer(mlpMidBuf, offset: 0, index: 7)
            enc.setBytes(&gp, length: MemoryLayout<BatchQmvParams>.size, index: 8)
            enc.dispatchThreadgroups(MTLSize(width: (cfg.intermediateSize + rowsPerTG - 1) / rowsPerTG, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            encodeQmvBatch(mlpMidBuf, dW, dS, dB, xBuf, N: cfg.hiddenSize, K: cfg.intermediateSize, addRes: true)
        }

        // 0. Batched Embed
        do {
            var ep = BatchEmbedParams(B: UInt32(B), hidden_size: UInt32(cfg.hiddenSize),
                                      packed_k: UInt32(cfg.hiddenSize / 8), num_groups: UInt32(cfg.hiddenSize / 64))
            enc.setComputePipelineState(bEmbed)
            enc.setBuffer(wBuf, offset: embedWOff, index: 0); enc.setBuffer(wBuf, offset: embedSOff, index: 1)
            enc.setBuffer(wBuf, offset: embedBOff, index: 2); enc.setBuffer(xBuf, offset: 0, index: 3)
            metas.withUnsafeBytes { enc.setBytes($0.baseAddress!, length: metaBytes, index: 4) }
            enc.setBytes(&ep, length: MemoryLayout<BatchEmbedParams>.size, index: 5)
            enc.dispatchThreads(MTLSize(width: cfg.hiddenSize / 8, height: B, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        }

        // 1..32 Layers (weights streamed ONCE for all B sub-agents!)
        for (layerIdx, plan) in layerPlans.enumerated() {
            if poolCfg.yieldEveryNLayers > 0 && layerIdx > 0 && (layerIdx % poolCfg.yieldEveryNLayers == 0) { flushYield() }
            switch plan {
            case .gdn(let L):
                encodeRmsBatch(L.inNorm)
                encodeQmvBatch(xNormBuf, L.inAllW, L.inAllS, L.inAllB, gdnProjBuf, N: 12352, K: cfg.hiddenSize, addRes: false, inputF32: true)

                var gp = BatchGdnParams(B: UInt32(B), num_gdn_layers: UInt32(numGdnLayers), layer_idx: UInt32(L.gdnSlot))
                enc.setComputePipelineState(bGdnPrep)
                enc.setBuffer(gdnProjBuf, offset: 0, index: 0); enc.setBuffer(gdnConvPoolBuf, offset: 0, index: 1)
                enc.setBuffer(wBuf, offset: L.convW, index: 2); enc.setBuffer(wBuf, offset: L.aLog, index: 3)
                enc.setBuffer(wBuf, offset: L.dtBias, index: 4); enc.setBuffer(gdnQBuf, offset: 0, index: 5)
                enc.setBuffer(gdnKBuf, offset: 0, index: 6); enc.setBuffer(gdnVBuf, offset: 0, index: 7)
                enc.setBuffer(gdnGBuf, offset: 0, index: 8); enc.setBuffer(gdnBetaBuf, offset: 0, index: 9)
                metas.withUnsafeBytes { enc.setBytes($0.baseAddress!, length: metaBytes, index: 10) }
                enc.setBytes(&gp, length: MemoryLayout<BatchGdnParams>.size, index: 11)
                enc.dispatchThreadgroups(MTLSize(width: 64, height: B, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))

                enc.setComputePipelineState(bGdnStep)
                enc.setBuffer(gdnQBuf, offset: 0, index: 0); enc.setBuffer(gdnKBuf, offset: 0, index: 1)
                enc.setBuffer(gdnVBuf, offset: 0, index: 2); enc.setBuffer(gdnGBuf, offset: 0, index: 3)
                enc.setBuffer(gdnBetaBuf, offset: 0, index: 4); enc.setBuffer(gdnProjBuf, offset: 0, index: 5)
                enc.setBuffer(wBuf, offset: L.gdnNorm, index: 6); enc.setBuffer(gdnSsmPoolBuf, offset: 0, index: 7)
                enc.setBuffer(gdnOutBuf, offset: 0, index: 8)
                metas.withUnsafeBytes { enc.setBytes($0.baseAddress!, length: metaBytes, index: 9) }
                enc.setBytes(&gp, length: MemoryLayout<BatchGdnParams>.size, index: 10)
                enc.dispatchThreadgroups(MTLSize(width: 32, height: B, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

                encodeQmvBatch(gdnOutBuf, L.outW, L.outS, L.outB, xBuf, N: cfg.hiddenSize, K: 4096, addRes: true)
                encodeMlpBatch(L.postNorm, L.gateW, L.gateS, L.gateB, L.upW, L.upS, L.upB, L.downW, L.downS, L.downB)

            case .attn(let L):
                let layerKvOff = L.attnSlot * kvLayerBytes
                let layerScaleOff = L.attnSlot * kvScaleLayerBytes
                encodeRmsBatch(L.inNorm)
                encodeQmvBatch(xNormBuf, L.qkvW, L.qkvS, L.qkvB, attnProjBuf, N: 10240, K: cfg.hiddenSize, addRes: false, inputF32: true)

                var ap = BatchAttnParams(B: UInt32(B), eps: cfg.rmsNormEps, scale: 1.0 / sqrt(Float(cfg.headDim)), max_splits: UInt32(maxSplits))
                enc.setComputePipelineState(bAttnPrep)
                enc.setBuffer(attnProjBuf, offset: 0, index: 0); enc.setBuffer(wBuf, offset: L.qNorm, index: 1)
                enc.setBuffer(wBuf, offset: L.kNorm, index: 2); enc.setBuffer(cosLutBuf, offset: 0, index: 3)
                enc.setBuffer(sinLutBuf, offset: 0, index: 4); enc.setBuffer(attnQBuf, offset: 0, index: 5)
                if poolCfg.kvMode == .q8 {
                    enc.setBuffer(kvKPoolBuf, offset: layerKvOff, index: 6); enc.setBuffer(kvKScalePoolBuf!, offset: layerScaleOff, index: 7)
                    enc.setBuffer(kvVPoolBuf, offset: layerKvOff, index: 8); enc.setBuffer(kvVScalePoolBuf!, offset: layerScaleOff, index: 9)
                    metas.withUnsafeBytes { enc.setBytes($0.baseAddress!, length: metaBytes, index: 10) }
                    enc.setBytes(&ap, length: MemoryLayout<BatchAttnParams>.size, index: 11)
                } else {
                    enc.setBuffer(kvKPoolBuf, offset: layerKvOff, index: 6); enc.setBuffer(kvVPoolBuf, offset: layerKvOff, index: 7)
                    metas.withUnsafeBytes { enc.setBytes($0.baseAddress!, length: metaBytes, index: 8) }
                    enc.setBytes(&ap, length: MemoryLayout<BatchAttnParams>.size, index: 9)
                }
                enc.dispatchThreadgroups(MTLSize(width: 24, height: B, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))

                enc.setComputePipelineState(bSdpaP1)
                enc.setBuffer(attnQBuf, offset: 0, index: 0)
                if poolCfg.kvMode == .q8 {
                    enc.setBuffer(kvKPoolBuf, offset: layerKvOff, index: 1); enc.setBuffer(kvKScalePoolBuf!, offset: layerScaleOff, index: 2)
                    enc.setBuffer(kvVPoolBuf, offset: layerKvOff, index: 3); enc.setBuffer(kvVScalePoolBuf!, offset: layerScaleOff, index: 4)
                    enc.setBuffer(cosLutBuf, offset: 0, index: 5); enc.setBuffer(sinLutBuf, offset: 0, index: 6)
                    enc.setBuffer(sdpaPartOBuf, offset: 0, index: 7); enc.setBuffer(sdpaPartMBuf, offset: 0, index: 8)
                    enc.setBuffer(sdpaPartLBuf, offset: 0, index: 9)
                    metas.withUnsafeBytes { enc.setBytes($0.baseAddress!, length: metaBytes, index: 10) }
                    enc.setBytes(&ap, length: MemoryLayout<BatchAttnParams>.size, index: 11)
                } else {
                    enc.setBuffer(kvKPoolBuf, offset: layerKvOff, index: 1); enc.setBuffer(kvVPoolBuf, offset: layerKvOff, index: 2)
                    enc.setBuffer(cosLutBuf, offset: 0, index: 3); enc.setBuffer(sinLutBuf, offset: 0, index: 4)
                    enc.setBuffer(sdpaPartOBuf, offset: 0, index: 5); enc.setBuffer(sdpaPartMBuf, offset: 0, index: 6)
                    enc.setBuffer(sdpaPartLBuf, offset: 0, index: 7)
                    metas.withUnsafeBytes { enc.setBytes($0.baseAddress!, length: metaBytes, index: 8) }
                    enc.setBytes(&ap, length: MemoryLayout<BatchAttnParams>.size, index: 9)
                }
                enc.dispatchThreadgroups(MTLSize(width: maxActiveSplits, height: cfg.numKvHeads, depth: B),
                                         threadsPerThreadgroup: MTLSize(width: 32, height: 2, depth: 1))

                enc.setComputePipelineState(bSdpaP2)
                enc.setBuffer(sdpaPartOBuf, offset: 0, index: 0); enc.setBuffer(sdpaPartMBuf, offset: 0, index: 1)
                enc.setBuffer(sdpaPartLBuf, offset: 0, index: 2); enc.setBuffer(attnProjBuf, offset: 0, index: 3)
                enc.setBuffer(attnOutBuf, offset: 0, index: 4)
                metas.withUnsafeBytes { enc.setBytes($0.baseAddress!, length: metaBytes, index: 5) }
                enc.setBytes(&ap, length: MemoryLayout<BatchAttnParams>.size, index: 6)
                enc.dispatchThreadgroups(MTLSize(width: cfg.numAttnHeads, height: B, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: cfg.headDim, height: 1, depth: 1))

                encodeQmvBatch(attnOutBuf, L.oW, L.oS, L.oB, xBuf, N: cfg.hiddenSize, K: 4096, addRes: true)
                encodeMlpBatch(L.postNorm, L.gateW, L.gateS, L.gateB, L.upW, L.upS, L.upB, L.downW, L.downS, L.downB)
            }
        }

        if computeLogits {
            encodeRmsBatch(finalNormOff)
            var lmp = BatchQmvParams(B: UInt32(B), N: UInt32(cfg.vocabSize), K: UInt32(cfg.hiddenSize),
                                     packed_k: UInt32(cfg.hiddenSize / 8), num_groups: UInt32(cfg.hiddenSize / 64), add_res: 0)
            enc.setComputePipelineState(pLmHead)
            enc.setBuffer(xNormBuf, offset: 0, index: 0)
            enc.setBuffer(wBuf, offset: embedWOff, index: 1); enc.setBuffer(wBuf, offset: embedSOff, index: 2); enc.setBuffer(wBuf, offset: embedBOff, index: 3)
            enc.setBuffer(logitsBuf, offset: 0, index: 4)
            enc.setBytes(&lmp, length: MemoryLayout<BatchQmvParams>.size, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: (cfg.vocabSize + rowsPerTG - 1) / rowsPerTG, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

            var ap = BatchArgmaxParams(B: UInt32(B), vocab_size: UInt32(cfg.vocabSize), num_blocks: 256)
            enc.setComputePipelineState(bArgmax1)
            enc.setBuffer(logitsBuf, offset: 0, index: 0); enc.setBuffer(argmaxValsBuf, offset: 0, index: 1)
            enc.setBuffer(argmaxIdxsBuf, offset: 0, index: 2); enc.setBytes(&ap, length: MemoryLayout<BatchArgmaxParams>.size, index: 3)
            enc.dispatchThreadgroups(MTLSize(width: 256, height: B, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

            enc.setComputePipelineState(bArgmax2)
            enc.setBuffer(argmaxValsBuf, offset: 0, index: 0); enc.setBuffer(argmaxIdxsBuf, offset: 0, index: 1)
            enc.setBuffer(nextToksBuf, offset: 0, index: 2); enc.setBytes(&ap, length: MemoryLayout<BatchArgmaxParams>.size, index: 3)
            enc.dispatchThreadgroups(MTLSize(width: B, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }

        enc.endEncoding(); cmdBuf.commit(); cmdBuf.waitUntilCompleted()
        if cmdBuf.gpuEndTime > cmdBuf.gpuStartTime { accumGpuSec += (cmdBuf.gpuEndTime - cmdBuf.gpuStartTime) }
        self.lastGpuMs = accumGpuSec * 1000.0

        if !computeLogits { return Array(repeating: 0, count: B) }
        let ptr = nextToksBuf.contents().bindMemory(to: UInt32.self, capacity: B)
        return Array(UnsafeBufferPointer(start: ptr, count: B))
    }

    /// Profile per-component GPU breakdown for `active` sub-agents (1 command buffer per op).
    func profileBatch(active: [(slotId: Int, tokenId: UInt32)]) -> [String: Double] {
        let B = active.count
        let metas = active.map { advanceSlotMeta(slotId: $0.slotId, tokenId: $0.tokenId) }
        let maxActiveSplits = metas.map { Int($0.num_splits) }.max() ?? 1
        let metaBytes = metas.count * MemoryLayout<SubAgentSlotMeta>.stride
        let wBuf = weights.buffer
        var totals: [String: Double] = [:]

        func timed(_ key: String, _ body: (MTLComputeCommandEncoder) -> Void) {
            let cb = queue.makeCommandBuffer()!
            let e = cb.makeComputeCommandEncoder()!
            body(e)
            e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
            if cb.gpuEndTime > cb.gpuStartTime {
                totals[key, default: 0.0] += (cb.gpuEndTime - cb.gpuStartTime) * 1000.0
            }
        }

        let useSmall = (B <= 4)
        let rowsPerTG = useSmall ? 4 : 32
        let pQmv    = useSmall ? bSmallQmv[B]!    : bMmaQmv
        let pQmvF16 = useSmall ? bSmallQmvF16[B]! : bMmaQmvF16
        let pSwiglu = useSmall ? bSmallSwiglu[B]! : bMmaSwiglu
        let pLmHead = useSmall ? bSmallLmHead[B]! : bMmaLmHead

        func rms(_ e: MTLComputeCommandEncoder, _ off: Int) {
            var rp = BatchRmsParams(B: UInt32(B), dim: UInt32(cfg.hiddenSize), eps: cfg.rmsNormEps)
            e.setComputePipelineState(bRms); e.setBuffer(xBuf, offset: 0, index: 0)
            e.setBuffer(wBuf, offset: off, index: 1); e.setBuffer(xNormBuf, offset: 0, index: 2)
            e.setBytes(&rp, length: MemoryLayout<BatchRmsParams>.size, index: 3)
            e.dispatchThreadgroups(MTLSize(width: B, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }
        func qmv(_ e: MTLComputeCommandEncoder, _ inBuf: MTLBuffer, _ wO: Int, _ sO: Int, _ bO: Int, _ outBuf: MTLBuffer, N: Int, K: Int, addRes: Bool, f32: Bool = false) {
            var qp = BatchQmvParams(B: UInt32(B), N: UInt32(N), K: UInt32(K),
                                    packed_k: UInt32(K / 8), num_groups: UInt32(K / 64), add_res: addRes ? 1 : 0)
            e.setComputePipelineState(f32 ? pQmvF16 : pQmv); e.setBuffer(inBuf, offset: 0, index: 0)
            e.setBuffer(wBuf, offset: wO, index: 1); e.setBuffer(wBuf, offset: sO, index: 2); e.setBuffer(wBuf, offset: bO, index: 3)
            e.setBuffer(outBuf, offset: 0, index: 4); e.setBytes(&qp, length: MemoryLayout<BatchQmvParams>.size, index: 5)
            e.dispatchThreadgroups(MTLSize(width: (N + rowsPerTG - 1) / rowsPerTG, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        }

        timed("0_embed") { e in
            var ep = BatchEmbedParams(B: UInt32(B), hidden_size: UInt32(cfg.hiddenSize),
                                      packed_k: UInt32(cfg.hiddenSize / 8), num_groups: UInt32(cfg.hiddenSize / 64))
            e.setComputePipelineState(bEmbed); e.setBuffer(wBuf, offset: embedWOff, index: 0)
            e.setBuffer(wBuf, offset: embedSOff, index: 1); e.setBuffer(wBuf, offset: embedBOff, index: 2)
            e.setBuffer(xBuf, offset: 0, index: 3)
            metas.withUnsafeBytes { e.setBytes($0.baseAddress!, length: metaBytes, index: 4) }
            e.setBytes(&ep, length: MemoryLayout<BatchEmbedParams>.size, index: 5)
            e.dispatchThreads(MTLSize(width: cfg.hiddenSize / 8, height: B, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        }

        for plan in layerPlans {
            switch plan {
            case .gdn(let L):
                timed("1_gdn_in_proj") { e in rms(e, L.inNorm); qmv(e, xNormBuf, L.inAllW, L.inAllS, L.inAllB, gdnProjBuf, N: 12352, K: cfg.hiddenSize, addRes: false, f32: true) }
                timed("2_gdn_core") { e in
                    var gp = BatchGdnParams(B: UInt32(B), num_gdn_layers: UInt32(numGdnLayers), layer_idx: UInt32(L.gdnSlot))
                    e.setComputePipelineState(bGdnPrep); e.setBuffer(gdnProjBuf, offset: 0, index: 0); e.setBuffer(gdnConvPoolBuf, offset: 0, index: 1)
                    e.setBuffer(wBuf, offset: L.convW, index: 2); e.setBuffer(wBuf, offset: L.aLog, index: 3); e.setBuffer(wBuf, offset: L.dtBias, index: 4)
                    e.setBuffer(gdnQBuf, offset: 0, index: 5); e.setBuffer(gdnKBuf, offset: 0, index: 6); e.setBuffer(gdnVBuf, offset: 0, index: 7)
                    e.setBuffer(gdnGBuf, offset: 0, index: 8); e.setBuffer(gdnBetaBuf, offset: 0, index: 9)
                    metas.withUnsafeBytes { e.setBytes($0.baseAddress!, length: metaBytes, index: 10) }
                    e.setBytes(&gp, length: MemoryLayout<BatchGdnParams>.size, index: 11)
                    e.dispatchThreadgroups(MTLSize(width: 64, height: B, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
                    e.setComputePipelineState(bGdnStep); e.setBuffer(gdnQBuf, offset: 0, index: 0); e.setBuffer(gdnKBuf, offset: 0, index: 1)
                    e.setBuffer(gdnVBuf, offset: 0, index: 2); e.setBuffer(gdnGBuf, offset: 0, index: 3); e.setBuffer(gdnBetaBuf, offset: 0, index: 4)
                    e.setBuffer(gdnProjBuf, offset: 0, index: 5); e.setBuffer(wBuf, offset: L.gdnNorm, index: 6)
                    e.setBuffer(gdnSsmPoolBuf, offset: 0, index: 7); e.setBuffer(gdnOutBuf, offset: 0, index: 8)
                    metas.withUnsafeBytes { e.setBytes($0.baseAddress!, length: metaBytes, index: 9) }
                    e.setBytes(&gp, length: MemoryLayout<BatchGdnParams>.size, index: 10)
                    e.dispatchThreadgroups(MTLSize(width: 32, height: B, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                }
                timed("3_gdn_out_proj") { e in qmv(e, gdnOutBuf, L.outW, L.outS, L.outB, xBuf, N: cfg.hiddenSize, K: 4096, addRes: true) }
                timed("6_mlp_gate_up") { e in
                    rms(e, L.postNorm)
                    var gp = BatchQmvParams(B: UInt32(B), N: UInt32(cfg.intermediateSize), K: UInt32(cfg.hiddenSize),
                                            packed_k: UInt32(cfg.hiddenSize / 8), num_groups: UInt32(cfg.hiddenSize / 64), add_res: 0)
                    e.setComputePipelineState(pSwiglu); e.setBuffer(xNormBuf, offset: 0, index: 0)
                    e.setBuffer(wBuf, offset: L.gateW, index: 1); e.setBuffer(wBuf, offset: L.gateS, index: 2); e.setBuffer(wBuf, offset: L.gateB, index: 3)
                    e.setBuffer(wBuf, offset: L.upW, index: 4); e.setBuffer(wBuf, offset: L.upS, index: 5); e.setBuffer(wBuf, offset: L.upB, index: 6)
                    e.setBuffer(mlpMidBuf, offset: 0, index: 7); e.setBytes(&gp, length: MemoryLayout<BatchQmvParams>.size, index: 8)
                    e.dispatchThreadgroups(MTLSize(width: (cfg.intermediateSize + rowsPerTG - 1) / rowsPerTG, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                }
                timed("7_mlp_down") { e in qmv(e, mlpMidBuf, L.downW, L.downS, L.downB, xBuf, N: cfg.hiddenSize, K: cfg.intermediateSize, addRes: true) }

            case .attn(let L):
                let layerKvOff = L.attnSlot * kvLayerBytes
                let layerScaleOff = L.attnSlot * kvScaleLayerBytes
                timed("4_attn_qkv_o") { e in rms(e, L.inNorm); qmv(e, xNormBuf, L.qkvW, L.qkvS, L.qkvB, attnProjBuf, N: 10240, K: cfg.hiddenSize, addRes: false, f32: true) }
                timed("5_attn_sdpa") { e in
                    var ap = BatchAttnParams(B: UInt32(B), eps: cfg.rmsNormEps, scale: 1.0 / sqrt(Float(cfg.headDim)), max_splits: UInt32(maxSplits))
                    e.setComputePipelineState(bAttnPrep); e.setBuffer(attnProjBuf, offset: 0, index: 0); e.setBuffer(wBuf, offset: L.qNorm, index: 1)
                    e.setBuffer(wBuf, offset: L.kNorm, index: 2); e.setBuffer(cosLutBuf, offset: 0, index: 3); e.setBuffer(sinLutBuf, offset: 0, index: 4)
                    e.setBuffer(attnQBuf, offset: 0, index: 5)
                    if poolCfg.kvMode == .q8 {
                        e.setBuffer(kvKPoolBuf, offset: layerKvOff, index: 6); e.setBuffer(kvKScalePoolBuf!, offset: layerScaleOff, index: 7)
                        e.setBuffer(kvVPoolBuf, offset: layerKvOff, index: 8); e.setBuffer(kvVScalePoolBuf!, offset: layerScaleOff, index: 9)
                        metas.withUnsafeBytes { e.setBytes($0.baseAddress!, length: metaBytes, index: 10) }
                        e.setBytes(&ap, length: MemoryLayout<BatchAttnParams>.size, index: 11)
                    } else {
                        e.setBuffer(kvKPoolBuf, offset: layerKvOff, index: 6); e.setBuffer(kvVPoolBuf, offset: layerKvOff, index: 7)
                        metas.withUnsafeBytes { e.setBytes($0.baseAddress!, length: metaBytes, index: 8) }
                        e.setBytes(&ap, length: MemoryLayout<BatchAttnParams>.size, index: 9)
                    }
                    e.dispatchThreadgroups(MTLSize(width: 24, height: B, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
                    e.setComputePipelineState(bSdpaP1); e.setBuffer(attnQBuf, offset: 0, index: 0)
                    if poolCfg.kvMode == .q8 {
                        e.setBuffer(kvKPoolBuf, offset: layerKvOff, index: 1); e.setBuffer(kvKScalePoolBuf!, offset: layerScaleOff, index: 2)
                        e.setBuffer(kvVPoolBuf, offset: layerKvOff, index: 3); e.setBuffer(kvVScalePoolBuf!, offset: layerScaleOff, index: 4)
                        e.setBuffer(cosLutBuf, offset: 0, index: 5); e.setBuffer(sinLutBuf, offset: 0, index: 6)
                        e.setBuffer(sdpaPartOBuf, offset: 0, index: 7); e.setBuffer(sdpaPartMBuf, offset: 0, index: 8); e.setBuffer(sdpaPartLBuf, offset: 0, index: 9)
                        metas.withUnsafeBytes { e.setBytes($0.baseAddress!, length: metaBytes, index: 10) }
                        e.setBytes(&ap, length: MemoryLayout<BatchAttnParams>.size, index: 11)
                    } else {
                        e.setBuffer(kvKPoolBuf, offset: layerKvOff, index: 1); e.setBuffer(kvVPoolBuf, offset: layerKvOff, index: 2)
                        e.setBuffer(cosLutBuf, offset: 0, index: 3); e.setBuffer(sinLutBuf, offset: 0, index: 4)
                        e.setBuffer(sdpaPartOBuf, offset: 0, index: 5); e.setBuffer(sdpaPartMBuf, offset: 0, index: 6); e.setBuffer(sdpaPartLBuf, offset: 0, index: 7)
                        metas.withUnsafeBytes { e.setBytes($0.baseAddress!, length: metaBytes, index: 8) }
                        e.setBytes(&ap, length: MemoryLayout<BatchAttnParams>.size, index: 9)
                    }
                    e.dispatchThreadgroups(MTLSize(width: maxActiveSplits, height: cfg.numKvHeads, depth: B), threadsPerThreadgroup: MTLSize(width: 32, height: 2, depth: 1))
                    e.setComputePipelineState(bSdpaP2); e.setBuffer(sdpaPartOBuf, offset: 0, index: 0); e.setBuffer(sdpaPartMBuf, offset: 0, index: 1)
                    e.setBuffer(sdpaPartLBuf, offset: 0, index: 2); e.setBuffer(attnProjBuf, offset: 0, index: 3); e.setBuffer(attnOutBuf, offset: 0, index: 4)
                    metas.withUnsafeBytes { e.setBytes($0.baseAddress!, length: metaBytes, index: 5) }
                    e.setBytes(&ap, length: MemoryLayout<BatchAttnParams>.size, index: 6)
                    e.dispatchThreadgroups(MTLSize(width: cfg.numAttnHeads, height: B, depth: 1), threadsPerThreadgroup: MTLSize(width: cfg.headDim, height: 1, depth: 1))
                }
                timed("4_attn_qkv_o") { e in qmv(e, attnOutBuf, L.oW, L.oS, L.oB, xBuf, N: cfg.hiddenSize, K: 4096, addRes: true) }
                timed("6_mlp_gate_up") { e in
                    rms(e, L.postNorm)
                    var gp = BatchQmvParams(B: UInt32(B), N: UInt32(cfg.intermediateSize), K: UInt32(cfg.hiddenSize),
                                            packed_k: UInt32(cfg.hiddenSize / 8), num_groups: UInt32(cfg.hiddenSize / 64), add_res: 0)
                    e.setComputePipelineState(pSwiglu); e.setBuffer(xNormBuf, offset: 0, index: 0)
                    e.setBuffer(wBuf, offset: L.gateW, index: 1); e.setBuffer(wBuf, offset: L.gateS, index: 2); e.setBuffer(wBuf, offset: L.gateB, index: 3)
                    e.setBuffer(wBuf, offset: L.upW, index: 4); e.setBuffer(wBuf, offset: L.upS, index: 5); e.setBuffer(wBuf, offset: L.upB, index: 6)
                    e.setBuffer(mlpMidBuf, offset: 0, index: 7); e.setBytes(&gp, length: MemoryLayout<BatchQmvParams>.size, index: 8)
                    e.dispatchThreadgroups(MTLSize(width: (cfg.intermediateSize + rowsPerTG - 1) / rowsPerTG, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                }
                timed("7_mlp_down") { e in qmv(e, mlpMidBuf, L.downW, L.downS, L.downB, xBuf, N: cfg.hiddenSize, K: cfg.intermediateSize, addRes: true) }
            }
        }
        timed("8_lm_head") { e in
            rms(e, finalNormOff)
            var lmp = BatchQmvParams(B: UInt32(B), N: UInt32(cfg.vocabSize), K: UInt32(cfg.hiddenSize),
                                     packed_k: UInt32(cfg.hiddenSize / 8), num_groups: UInt32(cfg.hiddenSize / 64), add_res: 0)
            e.setComputePipelineState(pLmHead); e.setBuffer(xNormBuf, offset: 0, index: 0)
            e.setBuffer(wBuf, offset: embedWOff, index: 1); e.setBuffer(wBuf, offset: embedSOff, index: 2); e.setBuffer(wBuf, offset: embedBOff, index: 3)
            e.setBuffer(logitsBuf, offset: 0, index: 4); e.setBytes(&lmp, length: MemoryLayout<BatchQmvParams>.size, index: 5)
            e.dispatchThreadgroups(MTLSize(width: (cfg.vocabSize + rowsPerTG - 1) / rowsPerTG, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        }
        return totals
    }
}
