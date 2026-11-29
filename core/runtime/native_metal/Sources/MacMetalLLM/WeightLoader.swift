import Foundation
import Metal
import Darwin

/// Model architecture configuration (supports both full Qwen3.5-4B and tiny synthetic parity models).
struct ModelConfig: Codable {
    var numHiddenLayers: Int = 32
    var hiddenSize: Int = 2560
    var intermediateSize: Int = 9216
    var vocabSize: Int = 248320
    var rmsNormEps: Float = 1e-6
    var fullAttnInterval: Int = 4       // layer idx where (idx + 1) % 4 == 0 is full attention
    var numAttnHeads: Int = 16
    var numKvHeads: Int = 4
    var headDim: Int = 256
    var rotaryDim: Int = 64
    var ropeTheta: Double = 10_000_000.0
    var gdnNumKHeads: Int = 16
    var gdnNumVHeads: Int = 32
    var gdnKeyDim: Int = 128
    var gdnValDim: Int = 128
    var gdnConvKernel: Int = 4
    var eosTokenId: Int = 248044

    func isFullAttn(_ layer: Int) -> Bool {
        return (layer + 1) % fullAttnInterval == 0
    }
}

struct TensorSlice: Codable {
    let offset: Int   // byte offset relative to MTLBuffer start (guaranteed 64-byte aligned!)
    let length: Int
    let dtype: String
    let shape: [Int]
}

struct MMetalHeader: Codable {
    let config: ModelConfig
    let tensors: [String: TensorSlice]
}

/// Holds either an `mmap`-backed zero-copy `MTLBuffer` (.mmetal) or an aligned in-memory `MTLBuffer`.
final class WeightStore {
    let config: ModelConfig
    let buffer: MTLBuffer
    let tensors: [String: TensorSlice]
    let totalBytes: Int
    let isMmap: Bool

    private var mmapPtr: UnsafeMutableRawPointer?
    private var mmapLen: Int = 0
    private var fd: Int32 = -1

    init(config: ModelConfig, buffer: MTLBuffer, tensors: [String: TensorSlice], totalBytes: Int,
         isMmap: Bool, mmapPtr: UnsafeMutableRawPointer? = nil, mmapLen: Int = 0, fd: Int32 = -1) {
        self.config = config
        self.buffer = buffer
        self.tensors = tensors
        self.totalBytes = totalBytes
        self.isMmap = isMmap
        self.mmapPtr = mmapPtr
        self.mmapLen = mmapLen
        self.fd = fd
    }

    deinit {
        if let ptr = mmapPtr, mmapLen > 0 {
            munmap(ptr, mmapLen)
        }
        if fd >= 0 {
            close(fd)
        }
    }

    func slice(_ name: String) throws -> TensorSlice {
        guard let s = tensors[name] else {
            throw NSError(domain: "WeightStore", code: 1,
                          userInfo: [NSLocalizedDescriptionKey: "Missing tensor: \(name)"])
        }
        return s
    }

    // =========================================================================
    // Zero-copy mmap loader for 64B-aligned .mmetal weight files (~5 ms load!)
    // =========================================================================
    static func loadMmap(path: String, device: MTLDevice) throws -> WeightStore {
        let fd = open(path, O_RDONLY)
        guard fd >= 0 else {
            throw NSError(domain: "WeightStore", code: 2,
                          userInfo: [NSLocalizedDescriptionKey: "Failed to open \(path): errno=\(errno)"])
        }

        var st = stat()
        guard fstat(fd, &st) == 0 else {
            close(fd)
            throw NSError(domain: "WeightStore", code: 3,
                          userInfo: [NSLocalizedDescriptionKey: "fstat failed for \(path)"])
        }
        let fileSize = Int(st.st_size)
        let pageSize = Int(getpagesize()) // 16,384 on Apple Silicon
        let mapLen = ((fileSize + pageSize - 1) / pageSize) * pageSize

        guard let ptr = mmap(nil, mapLen, PROT_READ, MAP_PRIVATE, fd, 0), ptr != MAP_FAILED else {
            close(fd)
            throw NSError(domain: "WeightStore", code: 4,
                          userInfo: [NSLocalizedDescriptionKey: "mmap failed for \(path): errno=\(errno)"])
        }
        // Hint sequential/random usage; clean pages stay OS-purgeable under memory pressure!
        madvise(ptr, mapLen, MADV_WILLNEED)

        // Parse magic + header length + JSON
        let magic = Data(bytes: ptr, count: 8)
        guard String(data: magic, encoding: .ascii) == "MMETAL01" else {
            munmap(ptr, mapLen); close(fd)
            throw NSError(domain: "WeightStore", code: 5,
                          userInfo: [NSLocalizedDescriptionKey: "Invalid .mmetal magic in \(path)"])
        }
        let hdrLen = ptr.load(fromByteOffset: 8, as: UInt64.self)
        let hdrData = Data(bytes: ptr.advanced(by: 16), count: Int(hdrLen))
        let header = try JSONDecoder().decode(MMetalHeader.self, from: hdrData)

        // Wrap entire page-aligned mmap region in ONE zero-copy Metal buffer!
        guard let mtlBuf = device.makeBuffer(
            bytesNoCopy: ptr,
            length: mapLen,
            options: .storageModeShared,
            deallocator: nil
        ) else {
            munmap(ptr, mapLen); close(fd)
            throw NSError(domain: "WeightStore", code: 6,
                          userInfo: [NSLocalizedDescriptionKey: "MTLDevice.makeBuffer(bytesNoCopy:) failed"])
        }

        return WeightStore(
            config: header.config,
            buffer: mtlBuf,
            tensors: header.tensors,
            totalBytes: fileSize,
            isMmap: true,
            mmapPtr: ptr,
            mmapLen: mapLen,
            fd: fd
        )
    }

    /// Resident anonymous `MTLBuffer` loader (reads `.mmetal` into a GPU-resident shared buffer,
    /// eliminating OS clean-page eviction stalls under memory pressure — apples-to-apples with MLX!).
    static func loadResident(path: String, device: MTLDevice) throws -> WeightStore {
        let fd = open(path, O_RDONLY)
        guard fd >= 0 else {
            throw NSError(domain: "WeightStore", code: 2,
                          userInfo: [NSLocalizedDescriptionKey: "Failed to open \(path): errno=\(errno)"])
        }
        defer { close(fd) }

        var st = stat()
        guard fstat(fd, &st) == 0 else {
            throw NSError(domain: "WeightStore", code: 3, userInfo: [NSLocalizedDescriptionKey: "fstat failed"])
        }
        let fileSize = Int(st.st_size)
        guard let mtlBuf = device.makeBuffer(length: fileSize, options: .storageModeShared) else {
            throw NSError(domain: "WeightStore", code: 7, userInfo: [NSLocalizedDescriptionKey: "Failed allocating \(fileSize) B MTLBuffer"])
        }
        let dst = mtlBuf.contents()
        var totalRead = 0
        while totalRead < fileSize {
            let chunk = min(fileSize - totalRead, 64 * 1024 * 1024)
            let n = read(fd, dst.advanced(by: totalRead), chunk)
            if n <= 0 {
                throw NSError(domain: "WeightStore", code: 8, userInfo: [NSLocalizedDescriptionKey: "Short read on \(path)"])
            }
            totalRead += n
        }

        let magic = Data(bytes: dst, count: 8)
        guard String(data: magic, encoding: .ascii) == "MMETAL01" else {
            throw NSError(domain: "WeightStore", code: 5, userInfo: [NSLocalizedDescriptionKey: "Invalid .mmetal magic"])
        }
        let hdrLen = dst.load(fromByteOffset: 8, as: UInt64.self)
        let hdrData = Data(bytes: dst.advanced(by: 16), count: Int(hdrLen))
        let header = try JSONDecoder().decode(MMetalHeader.self, from: hdrData)

        return WeightStore(
            config: header.config,
            buffer: mtlBuf,
            tensors: header.tensors,
            totalBytes: fileSize,
            isMmap: false
        )
    }

    // =========================================================================
    // Streaming Converter: HuggingFace model.safetensors -> 64B-aligned .mmetal
    // Strips vision tower + MTP, packs GDN in_proj_{qkv,z,b,a} and Attn qkv_proj!
    // Uses < 64 MB peak RAM during conversion!
    // =========================================================================
    static func convertSafetensorsToMMetal(
        safetensorsPath: String,
        outputPath: String,
        config: ModelConfig = ModelConfig()
    ) throws {
        struct STEntry: Decodable {
            let dtype: String
            let shape: [Int]
            let data_offsets: [Int]
        }

        let inURL = URL(fileURLWithPath: safetensorsPath)
        let inFH = try FileHandle(forReadingFrom: inURL)
        defer { try? inFH.close() }

        guard let lenData = try inFH.read(upToCount: 8), lenData.count == 8 else {
            throw NSError(domain: "WeightStore", code: 10, userInfo: [NSLocalizedDescriptionKey: "Truncated safetensors header"])
        }
        let stHdrLen = lenData.withUnsafeBytes { $0.load(as: UInt64.self) }
        guard let stHdrData = try inFH.read(upToCount: Int(stHdrLen)) else {
            throw NSError(domain: "WeightStore", code: 11, userInfo: [NSLocalizedDescriptionKey: "Failed reading safetensors header"])
        }
        let dataBase = 8 + Int(stHdrLen)

        // Parse safetensors header manually (ignoring __metadata__)
        let rawObj = try JSONSerialization.jsonObject(with: stHdrData) as! [String: Any]
        var stEntries: [String: (dtype: String, shape: [Int], start: Int, end: Int)] = [:]
        for (k, v) in rawObj {
            if k == "__metadata__" { continue }
            guard let d = v as? [String: Any],
                  let dtype = d["dtype"] as? String,
                  let shape = d["shape"] as? [Int],
                  let offs = d["data_offsets"] as? [Int], offs.count == 2 else { continue }
            stEntries[k] = (dtype, shape, offs[0], offs[1])
        }

        // Detect prefix ("language_model.model." vs "model.")
        let prefix = stEntries.keys.contains("language_model.model.norm.weight")
            ? "language_model.model."
            : "model."

        // Plan all output tensors (with concatenation for packed projections!)
        struct OutputSpec {
            let name: String
            let sources: [String]  // 1 source = copy, >1 sources = row-wise concat!
            let dtype: String
            let shape: [Int]
            let byteLength: Int
        }

        func requireEntry(_ name: String) throws -> (dtype: String, shape: [Int], start: Int, end: Int) {
            guard let e = stEntries[name] else {
                throw NSError(domain: "WeightStore", code: 12,
                              userInfo: [NSLocalizedDescriptionKey: "Missing safetensors key: \(name)"])
            }
            return e
        }

        var specs: [OutputSpec] = []
        func addSingle(_ outName: String, _ stKey: String) throws {
            let e = try requireEntry(stKey)
            specs.append(OutputSpec(name: outName, sources: [stKey], dtype: e.dtype, shape: e.shape, byteLength: e.end - e.start))
        }
        func addConcat(_ outName: String, _ stKeys: [String]) throws {
            var totalBytes = 0
            var rows = 0
            var cols = 0
            var dtype = ""
            for k in stKeys {
                let e = try requireEntry(k)
                dtype = e.dtype
                totalBytes += (e.end - e.start)
                rows += e.shape[0]
                cols = e.shape[1]
            }
            specs.append(OutputSpec(name: outName, sources: stKeys, dtype: dtype, shape: [rows, cols], byteLength: totalBytes))
        }

        // Global tensors (embed_tokens is tied with lm_head)
        try addSingle("embed.weight", "\(prefix)embed_tokens.weight")
        try addSingle("embed.scales", "\(prefix)embed_tokens.scales")
        try addSingle("embed.biases", "\(prefix)embed_tokens.biases")
        try addSingle("final_norm",   "\(prefix)norm.weight")

        for l in 0..<config.numHiddenLayers {
            let lp = "\(prefix)layers.\(l)."
            try addSingle("L\(l).in_norm",   "\(lp)input_layernorm.weight")
            try addSingle("L\(l).post_norm", "\(lp)post_attention_layernorm.weight")

            if config.isFullAttn(l) {
                let ap = "\(lp)self_attn."
                // Pack q_proj(8192) + k_proj(1024) + v_proj(1024) -> qkv_proj(10240)
                for suf in ["weight", "scales", "biases"] {
                    try addConcat("L\(l).qkv.\(suf)", [
                        "\(ap)q_proj.\(suf)", "\(ap)k_proj.\(suf)", "\(ap)v_proj.\(suf)"
                    ])
                }
                try addSingle("L\(l).q_norm",   "\(ap)q_norm.weight")
                try addSingle("L\(l).k_norm",   "\(ap)k_norm.weight")
                try addSingle("L\(l).o.weight", "\(ap)o_proj.weight")
                try addSingle("L\(l).o.scales", "\(ap)o_proj.scales")
                try addSingle("L\(l).o.biases", "\(ap)o_proj.biases")
            } else {
                let gp = "\(lp)linear_attn."
                // Pack in_proj_qkv(8192) + in_proj_z(4096) + in_proj_b(32) + in_proj_a(32) -> in_all(12352)
                for suf in ["weight", "scales", "biases"] {
                    try addConcat("L\(l).in_all.\(suf)", [
                        "\(gp)in_proj_qkv.\(suf)", "\(gp)in_proj_z.\(suf)",
                        "\(gp)in_proj_b.\(suf)", "\(gp)in_proj_a.\(suf)"
                    ])
                }
                try addSingle("L\(l).conv_w",     "\(gp)conv1d.weight")
                try addSingle("L\(l).A_log",      "\(gp)A_log")
                try addSingle("L\(l).dt_bias",    "\(gp)dt_bias")
                try addSingle("L\(l).gdn_norm",   "\(gp)norm.weight")
                try addSingle("L\(l).out.weight", "\(gp)out_proj.weight")
                try addSingle("L\(l).out.scales", "\(gp)out_proj.scales")
                try addSingle("L\(l).out.biases", "\(gp)out_proj.biases")
            }

            // MLP
            let mp = "\(lp)mlp."
            for p in ["gate_proj", "up_proj", "down_proj"] {
                let short = p.replacingOccurrences(of: "_proj", with: "")
                try addSingle("L\(l).\(short).weight", "\(mp)\(p).weight")
                try addSingle("L\(l).\(short).scales", "\(mp)\(p).scales")
                try addSingle("L\(l).\(short).biases", "\(mp)\(p).biases")
            }
        }

        // First reserve 256 KiB page-aligned header region (16 KiB multiple; plenty for ~50 KB JSON)
        let headerRegionBytes = 256 * 1024
        var curOffset = headerRegionBytes
        var slices: [String: TensorSlice] = [:]
        for spec in specs {
            // 64-byte alignment for every tensor!
            curOffset = (curOffset + 63) & ~63
            slices[spec.name] = TensorSlice(offset: curOffset, length: spec.byteLength, dtype: spec.dtype, shape: spec.shape)
            curOffset += spec.byteLength
        }
        // Pad final file size to 16 KiB page boundary
        let pageSize = Int(getpagesize())
        let finalFileSize = ((curOffset + pageSize - 1) / pageSize) * pageSize

        let header = MMetalHeader(config: config, tensors: slices)
        let hdrJson = try JSONEncoder().encode(header)
        guard 16 + hdrJson.count <= headerRegionBytes else {
            throw NSError(domain: "WeightStore", code: 13, userInfo: [NSLocalizedDescriptionKey: "Header exceeds 256 KiB"])
        }

        // Ensure parent directory exists
        let outURL = URL(fileURLWithPath: outputPath)
        try FileManager.default.createDirectory(at: outURL.deletingLastPathComponent(), withIntermediateDirectories: true)
        FileManager.default.createFile(atPath: outputPath, contents: nil)
        let outFH = try FileHandle(forWritingTo: outURL)
        defer { try? outFH.close() }

        // Write header + pad to headerRegionBytes
        var hdrBlock = Data(count: headerRegionBytes)
        hdrBlock.replaceSubrange(0..<8, with: "MMETAL01".data(using: .ascii)!)
        var hdrLenU64 = UInt64(hdrJson.count)
        withUnsafeBytes(of: &hdrLenU64) { hdrBlock.replaceSubrange(8..<16, with: $0) }
        hdrBlock.replaceSubrange(16..<(16 + hdrJson.count), with: hdrJson)
        try outFH.write(contentsOf: hdrBlock)

        // Stream each tensor directly from safetensors -> output file in <= 16 MB chunks (low RAM!)
        let chunkSize = 16 * 1024 * 1024
        let zeroPad = Data(count: 64)
        var writtenPos = headerRegionBytes

        for spec in specs {
            let targetOff = slices[spec.name]!.offset
            if targetOff > writtenPos {
                try outFH.write(contentsOf: zeroPad.prefix(targetOff - writtenPos))
                writtenPos = targetOff
            }
            for srcKey in spec.sources {
                let e = stEntries[srcKey]!
                let srcStart = UInt64(dataBase + e.start)
                var remaining = e.end - e.start
                try inFH.seek(toOffset: srcStart)
                while remaining > 0 {
                    let n = min(remaining, chunkSize)
                    guard let buf = try inFH.read(upToCount: n), buf.count == n else {
                        throw NSError(domain: "WeightStore", code: 14, userInfo: [NSLocalizedDescriptionKey: "Short read on \(srcKey)"])
                    }
                    try outFH.write(contentsOf: buf)
                    writtenPos += n
                    remaining -= n
                }
            }
        }
        if finalFileSize > writtenPos {
            try outFH.write(contentsOf: Data(count: finalFileSize - writtenPos))
        }
    }
}
