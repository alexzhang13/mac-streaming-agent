import Foundation
import Metal
import QuartzCore

struct GPUProbeReading {
    var schedule: Double
    var execute: Double
    var submitted: Double
    var gpuStart: Double
    var gpuEnd: Double
}

struct BandwidthReading {
    /// Bytes moved per second, counting both the read and the write.
    var bytesPerSecond: Double
    var execute: Double
    var bytesMoved: Double
}

enum GPUFailure: LocalizedError {
    case noDevice
    case notReady
    case noFunction(String)
    case noBuffer
    case encodeFailed
    case commandFailed(String)

    var errorDescription: String? {
        switch self {
        case .noDevice: return "No Metal device."
        case .notReady: return "GPU shaders are still compiling."
        case .noFunction(let name): return "Missing Metal function \(name)."
        case .noBuffer: return "Could not allocate a GPU buffer."
        case .encodeFailed: return "Could not encode the GPU command."
        case .commandFailed(let detail): return detail
        }
    }
}

/// Owns the Metal device, the latency probe, and the dummy GPU tasks.
///
/// There is no public system-wide GPU utilization without root (`powermetrics`)
/// or Instruments. Wait and run times come from a command buffer this process
/// submits. Bandwidth is the achieved rate of a copy this process runs.
final class GPUEngine: @unchecked Sendable {
    static let probeBytes = 1 << 20

    private let lock = NSLock()
    private var device: (any MTLDevice)?
    private var probeQueue: (any MTLCommandQueue)?
    private var loadQueue: (any MTLCommandQueue)?
    private var copyPipeline: (any MTLComputePipelineState)?
    private var burnPipeline: (any MTLComputePipelineState)?
    private var probeIn: (any MTLBuffer)?
    private var probeOut: (any MTLBuffer)?
    private var ready = false

    private var computeGeneration = 0
    private var bandwidthGeneration = 0
    private var computeLoops: UInt32 = 768
    private let computeThreads = 512 * 1024
    private var computeSink: (any MTLBuffer)?
    private let computeSlots = DispatchSemaphore(value: 3)
    private let bandwidthSlots = DispatchSemaphore(value: 2)

    private(set) var deviceName = "No GPU"
    private(set) var counterSummary = "Not checked yet."

    func prepare() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw GPUFailure.noDevice }
        guard let probeQueue = device.makeCommandQueue(),
              let loadQueue = device.makeCommandQueue()
        else { throw GPUFailure.noDevice }
        probeQueue.label = "profiler.probe"
        loadQueue.label = "profiler.load"

        let library = try device.makeLibrary(source: shaderSource, options: nil)
        guard let copyFunction = library.makeFunction(name: "copy_floats") else {
            throw GPUFailure.noFunction("copy_floats")
        }
        guard let burnFunction = library.makeFunction(name: "burn") else {
            throw GPUFailure.noFunction("burn")
        }
        let copyPipeline = try device.makeComputePipelineState(function: copyFunction)
        let burnPipeline = try device.makeComputePipelineState(function: burnFunction)

        guard let probeIn = device.makeBuffer(length: Self.probeBytes, options: .storageModeShared),
              let probeOut = device.makeBuffer(length: Self.probeBytes, options: .storageModeShared)
        else { throw GPUFailure.noBuffer }
        memset(probeIn.contents(), 1, probeIn.length)
        memset(probeOut.contents(), 0, probeOut.length)

        lock.lock()
        self.device = device
        self.probeQueue = probeQueue
        self.loadQueue = loadQueue
        self.copyPipeline = copyPipeline
        self.burnPipeline = burnPipeline
        self.probeIn = probeIn
        self.probeOut = probeOut
        deviceName = device.name
        counterSummary = describeCounters(device)
        ready = true
        lock.unlock()
    }

    func submitProbe(completion: @escaping (GPUProbeReading?) -> Void) {
        lock.lock()
        let ready = self.ready
        let queue = probeQueue
        let pipeline = copyPipeline
        let source = probeIn
        let destination = probeOut
        lock.unlock()
        guard ready, let queue, let pipeline, let source, let destination,
              let commandBuffer = queue.makeCommandBuffer(),
              let encoder = commandBuffer.makeComputeCommandEncoder()
        else {
            completion(nil)
            return
        }

        commandBuffer.label = "profiler.probe"
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(destination, offset: 0, index: 0)
        encoder.setBuffer(source, offset: 0, index: 1)
        let count = Self.probeBytes / MemoryLayout<Float>.size
        dispatch(encoder, pipeline: pipeline, threads: count)
        encoder.endEncoding()

        let submitted = CACurrentMediaTime()
        commandBuffer.addCompletedHandler { buffer in
            let start = buffer.gpuStartTime
            let end = buffer.gpuEndTime
            guard buffer.status == .completed, start > 0, end >= start else {
                completion(nil)
                return
            }
            completion(GPUProbeReading(
                schedule: start - submitted,
                execute: end - start,
                submitted: submitted,
                gpuStart: start,
                gpuEnd: end
            ))
        }
        commandBuffer.commit()
    }

    func setComputeIntensity(_ level: Int) {
        let clamped = min(max(level, 1), 8)
        lock.lock()
        computeLoops = UInt32(clamped * 256)
        lock.unlock()
    }

    func startCompute() {
        let generation = bumpCompute()
        Thread.detachNewThread { [weak self] in
            self?.computeLoop(generation)
        }
    }

    func stopCompute() {
        _ = bumpCompute()
    }

    func startBandwidth(megabytes: Int, onSample: @escaping (BandwidthReading) -> Void) {
        let generation = bumpBandwidth()
        Thread.detachNewThread { [weak self] in
            self?.bandwidthLoop(generation: generation, megabytes: megabytes, onSample: onSample)
        }
    }

    func stopBandwidth() {
        _ = bumpBandwidth()
    }

    func measureBandwidthOnce(megabytes: Int, completion: @escaping (Result<BandwidthReading, Error>) -> Void) {
        Thread.detachNewThread { [weak self] in
            guard let self else { return }
            do {
                let reading = try self.copyOnce(megabytes: megabytes, warmup: true)
                completion(.success(reading))
            } catch {
                completion(.failure(error))
            }
        }
    }

    private func computeLoop(_ generation: Int) {
        guard let sink = ensureComputeSink() else { return }
        while isCompute(generation) {
            if computeSlots.wait(timeout: .now() + .milliseconds(200)) == .timedOut { continue }
            if !isCompute(generation) {
                computeSlots.signal()
                break
            }
            autoreleasepool {
                guard let queue = lockedLoadQueue(),
                      let pipeline = lockedBurnPipeline(),
                      let commandBuffer = queue.makeCommandBuffer(),
                      let encoder = commandBuffer.makeComputeCommandEncoder()
                else {
                    computeSlots.signal()
                    return
                }
                var loops = lockedComputeLoops()
                commandBuffer.label = "profiler.compute"
                encoder.setComputePipelineState(pipeline)
                encoder.setBuffer(sink, offset: 0, index: 0)
                encoder.setBytes(&loops, length: MemoryLayout<UInt32>.size, index: 1)
                dispatch(encoder, pipeline: pipeline, threads: computeThreads)
                encoder.endEncoding()
                commandBuffer.addCompletedHandler { _ in
                    self.computeSlots.signal()
                }
                commandBuffer.commit()
            }
        }
    }

    private func bandwidthLoop(generation: Int, megabytes: Int, onSample: @escaping (BandwidthReading) -> Void) {
        guard let buffers = makeCopyBuffers(megabytes: megabytes) else { return }
        _ = try? copy(buffers: buffers, queue: lockedLoadQueue())
        while isBandwidth(generation) {
            if bandwidthSlots.wait(timeout: .now() + .milliseconds(200)) == .timedOut { continue }
            if !isBandwidth(generation) {
                bandwidthSlots.signal()
                break
            }
            autoreleasepool {
                guard let queue = lockedLoadQueue(),
                      let pipeline = lockedCopyPipeline(),
                      let commandBuffer = queue.makeCommandBuffer(),
                      let encoder = commandBuffer.makeComputeCommandEncoder()
                else {
                    bandwidthSlots.signal()
                    return
                }
                commandBuffer.label = "profiler.bandwidth"
                encoder.setComputePipelineState(pipeline)
                encoder.setBuffer(buffers.destination, offset: 0, index: 0)
                encoder.setBuffer(buffers.source, offset: 0, index: 1)
                dispatch(encoder, pipeline: pipeline, threads: buffers.floats)
                encoder.endEncoding()
                let moved = buffers.bytesMoved
                commandBuffer.addCompletedHandler { buffer in
                    self.bandwidthSlots.signal()
                    let start = buffer.gpuStartTime
                    let end = buffer.gpuEndTime
                    guard buffer.status == .completed, end > start else { return }
                    let execute = end - start
                    onSample(BandwidthReading(
                        bytesPerSecond: moved / execute,
                        execute: execute,
                        bytesMoved: moved
                    ))
                }
                commandBuffer.commit()
            }
        }
    }

    private func copyOnce(megabytes: Int, warmup: Bool) throws -> BandwidthReading {
        guard ready else { throw GPUFailure.notReady }
        guard let buffers = makeCopyBuffers(megabytes: megabytes) else { throw GPUFailure.noBuffer }
        if warmup {
            _ = try copy(buffers: buffers, queue: lockedLoadQueue())
        }
        guard let reading = try copy(buffers: buffers, queue: lockedLoadQueue()) else {
            throw GPUFailure.commandFailed("GPU copy did not report timestamps.")
        }
        return reading
    }

    private func copy(buffers: CopyBuffers, queue: (any MTLCommandQueue)?) throws -> BandwidthReading? {
        guard let queue, let pipeline = lockedCopyPipeline(),
              let commandBuffer = queue.makeCommandBuffer(),
              let encoder = commandBuffer.makeComputeCommandEncoder()
        else { throw GPUFailure.encodeFailed }
        commandBuffer.label = "profiler.copy"
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(buffers.destination, offset: 0, index: 0)
        encoder.setBuffer(buffers.source, offset: 0, index: 1)
        dispatch(encoder, pipeline: pipeline, threads: buffers.floats)
        encoder.endEncoding()
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        guard commandBuffer.status == .completed else {
            throw GPUFailure.commandFailed(commandBuffer.error?.localizedDescription ?? "GPU command failed.")
        }
        let start = commandBuffer.gpuStartTime
        let end = commandBuffer.gpuEndTime
        guard end > start else { return nil }
        let execute = end - start
        return BandwidthReading(
            bytesPerSecond: buffers.bytesMoved / execute,
            execute: execute,
            bytesMoved: buffers.bytesMoved
        )
    }

    private struct CopyBuffers {
        var source: any MTLBuffer
        var destination: any MTLBuffer
        var floats: Int
        var bytesMoved: Double
    }

    private func makeCopyBuffers(megabytes: Int) -> CopyBuffers? {
        lock.lock()
        let device = self.device
        lock.unlock()
        guard let device else { return nil }
        let requested = max(megabytes, 1) * 1024 * 1024
        let length = min(requested, device.maxBufferLength)
        guard let source = device.makeBuffer(length: length, options: .storageModePrivate),
              let destination = device.makeBuffer(length: length, options: .storageModePrivate)
        else { return nil }
        return CopyBuffers(
            source: source,
            destination: destination,
            floats: length / MemoryLayout<Float>.size,
            bytesMoved: Double(length) * 2
        )
    }

    private func ensureComputeSink() -> (any MTLBuffer)? {
        lock.lock()
        if let computeSink {
            lock.unlock()
            return computeSink
        }
        let device = self.device
        lock.unlock()
        guard let device,
              let sink = device.makeBuffer(length: computeThreads * MemoryLayout<UInt32>.size, options: .storageModePrivate)
        else { return nil }
        lock.lock()
        computeSink = sink
        lock.unlock()
        return sink
    }

    private func dispatch(_ encoder: any MTLComputeCommandEncoder, pipeline: any MTLComputePipelineState, threads: Int) {
        let width = max(pipeline.threadExecutionWidth, 1)
        encoder.dispatchThreads(
            MTLSize(width: threads, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: width, height: 1, depth: 1)
        )
    }

    private func bumpCompute() -> Int {
        lock.lock()
        computeGeneration += 1
        let generation = computeGeneration
        lock.unlock()
        return generation
    }

    private func bumpBandwidth() -> Int {
        lock.lock()
        bandwidthGeneration += 1
        let generation = bandwidthGeneration
        lock.unlock()
        return generation
    }

    private func isCompute(_ generation: Int) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        return ready && computeGeneration == generation
    }

    private func isBandwidth(_ generation: Int) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        return ready && bandwidthGeneration == generation
    }

    private func lockedLoadQueue() -> (any MTLCommandQueue)? {
        lock.lock()
        defer { lock.unlock() }
        return loadQueue
    }

    private func lockedCopyPipeline() -> (any MTLComputePipelineState)? {
        lock.lock()
        defer { lock.unlock() }
        return copyPipeline
    }

    private func lockedBurnPipeline() -> (any MTLComputePipelineState)? {
        lock.lock()
        defer { lock.unlock() }
        return burnPipeline
    }

    private func lockedComputeLoops() -> UInt32 {
        lock.lock()
        defer { lock.unlock() }
        return computeLoops
    }
}

private func describeCounters(_ device: any MTLDevice) -> String {
    var lines: [String] = []
    lines.append(device.name)
    let points: [(String, MTLCounterSamplingPoint)] = [
        ("stage boundary", .atStageBoundary),
        ("draw boundary", .atDrawBoundary),
        ("dispatch boundary", .atDispatchBoundary),
        ("tile dispatch", .atTileDispatchBoundary),
        ("blit boundary", .atBlitBoundary),
    ]
    let supported = points
        .filter { device.supportsCounterSampling($0.1) }
        .map(\.0)
    lines.append("Sampling points: \(supported.isEmpty ? "none" : supported.joined(separator: ", "))")

    guard let sets = device.counterSets, !sets.isEmpty else {
        lines.append("device.counterSets is empty.")
        lines.append("Public Metal is not exposing counters to this process. DRAM bandwidth counters show up in Instruments, and that path is not available here.")
        return lines.joined(separator: "\n")
    }

    for set in sets {
        let names = set.counters.map(\.name).joined(separator: ", ")
        var line = "\(set.name): \(names.isEmpty ? "(no counters)" : names)"
        let descriptor = MTLCounterSampleBufferDescriptor()
        descriptor.counterSet = set
        descriptor.storageMode = .shared
        descriptor.sampleCount = 2
        descriptor.label = "profiler"
        do {
            _ = try device.makeCounterSampleBuffer(descriptor: descriptor)
            line += "\n  sample buffer: allocated"
        } catch {
            line += "\n  sample buffer: \(error.localizedDescription)"
        }
        lines.append(line)
    }
    let joined = sets.flatMap { $0.counters.map(\.name) }.joined(separator: " ").lowercased()
    if !joined.contains("band") && !joined.contains("dram") && !joined.contains("byte") {
        lines.append("None of these counter names are a memory-bandwidth counter. The copy task below is the bandwidth measurement this process can actually take.")
    }
    return lines.joined(separator: "\n")
}

private let shaderSource = """
#include <metal_stdlib>
using namespace metal;

kernel void copy_floats(
    device float* out [[buffer(0)]],
    device const float* in [[buffer(1)]],
    uint id [[thread_position_in_grid]])
{
    out[id] = in[id];
}

kernel void burn(
    device uint* sink [[buffer(0)]],
    constant uint& loops [[buffer(1)]],
    uint id [[thread_position_in_grid]])
{
    uint x = id * 1664525u + 1013904223u;
    for (uint i = 0; i < loops; i++) {
        x = x * 1664525u + 1013904223u;
        x ^= x >> 16;
    }
    sink[id] = x;
}
"""
