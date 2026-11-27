import Darwin
import Foundation

enum CPUQoS: String, CaseIterable, Identifiable {
    case background = "Background"
    case utility = "Utility"
    case userInitiated = "User initiated"
    case userInteractive = "User interactive"

    var id: String { rawValue }

    var klass: qos_class_t {
        switch self {
        case .background: return QOS_CLASS_BACKGROUND
        case .utility: return QOS_CLASS_UTILITY
        case .userInitiated: return QOS_CLASS_USER_INITIATED
        case .userInteractive: return QOS_CLASS_USER_INTERACTIVE
        }
    }

    var expectsEfficiencyCores: Bool {
        self == .background || self == .utility
    }
}

/// A fixed number of threads that burn CPU for part of every 20 ms slice.
/// Duty cycle can change while it runs. Thread count and QoS cannot.
final class CPUBurn: @unchecked Sendable {
    private let lock = NSLock()
    private var stopped = false
    private var duty: Double
    private let threads: Int
    private let qos: qos_class_t

    init(threads: Int, duty: Double, qos: qos_class_t) {
        self.threads = max(1, threads)
        self.duty = min(max(duty, 0.05), 1)
        self.qos = qos
    }

    func setDuty(_ value: Double) {
        lock.lock()
        duty = min(max(value, 0.05), 1)
        lock.unlock()
    }

    func stop() {
        lock.lock()
        stopped = true
        lock.unlock()
    }

    func start() {
        for _ in 0..<threads {
            Thread.detachNewThread { [self] in
                pthread_set_qos_class_self_np(qos, 0)
                var sink = UInt64(pthread_mach_thread_np(pthread_self()))
                while !shouldStop() {
                    let slice = 0.02
                    let busy = slice * currentDuty()
                    let deadline = ProcessInfo.processInfo.systemUptime + busy
                    sink = spin(until: deadline, sink: sink)
                    let rest = slice - busy
                    if rest > 0.001, !shouldStop() {
                        Thread.sleep(forTimeInterval: rest)
                    }
                }
                _ = sink
            }
        }
    }

    private func shouldStop() -> Bool {
        lock.lock()
        defer { lock.unlock() }
        return stopped
    }

    private func currentDuty() -> Double {
        lock.lock()
        defer { lock.unlock() }
        return duty
    }
}

@inline(never)
private func spin(until deadline: TimeInterval, sink: UInt64) -> UInt64 {
    var x = sink == 0 ? 0x123456789abcdef : sink
    while ProcessInfo.processInfo.systemUptime < deadline {
        x = x &* 1664525 &+ 1013904223
        x ^= x >> 17
    }
    return x
}

enum MemoryResult {
    case holding
    case cancelled
    case failed
}

/// Dirty anonymous pages kept resident with `vm_allocate`. Releasing returns them.
final class MemoryHold: @unchecked Sendable {
    private let lock = NSLock()
    private var stopped = false
    private var regions: [(vm_address_t, vm_size_t)] = []

    func stop() {
        lock.lock()
        stopped = true
        let held = regions
        regions.removeAll()
        lock.unlock()
        for region in held {
            vm_deallocate(mach_task_self_, region.0, region.1)
        }
    }

    func hold(bytes: Int) -> MemoryResult {
        let page = max(Int(vm_kernel_page_size), 4096)
        let size = vm_size_t(((max(bytes, page) + page - 1) / page) * page)
        var address: vm_address_t = 0
        let result = vm_allocate(mach_task_self_, &address, size, VM_FLAGS_ANYWHERE)
        guard result == KERN_SUCCESS else { return .failed }
        guard let pointer = UnsafeMutableRawPointer(bitPattern: UInt(address)) else {
            vm_deallocate(mach_task_self_, address, size)
            return .failed
        }

        var offset = 0
        let limit = Int(size)
        while offset < limit {
            if shouldStop() {
                vm_deallocate(mach_task_self_, address, size)
                return .cancelled
            }
            pointer.storeBytes(of: UInt8(1), toByteOffset: offset, as: UInt8.self)
            offset += page
        }

        lock.lock()
        if stopped {
            lock.unlock()
            vm_deallocate(mach_task_self_, address, size)
            return .cancelled
        }
        regions.append((address, size))
        lock.unlock()
        return .holding
    }

    private func shouldStop() -> Bool {
        lock.lock()
        defer { lock.unlock() }
        return stopped
    }
}

/// Allocate, touch, and free the same amount of memory in a loop.
final class MemoryChurn: @unchecked Sendable {
    private let lock = NSLock()
    private var stopped = false

    func stop() {
        lock.lock()
        stopped = true
        lock.unlock()
    }

    func run(bytes: Int) {
        let page = max(Int(vm_kernel_page_size), 4096)
        let size = vm_size_t(((max(bytes, page) + page - 1) / page) * page)
        while !shouldStop() {
            var address: vm_address_t = 0
            let result = vm_allocate(mach_task_self_, &address, size, VM_FLAGS_ANYWHERE)
            if result != KERN_SUCCESS {
                Thread.sleep(forTimeInterval: 0.05)
                continue
            }
            if let pointer = UnsafeMutableRawPointer(bitPattern: UInt(address)) {
                var offset = 0
                let limit = Int(size)
                while offset < limit && !shouldStop() {
                    pointer.storeBytes(of: UInt8(1), toByteOffset: offset, as: UInt8.self)
                    offset += page
                }
            }
            vm_deallocate(mach_task_self_, address, size)
        }
    }

    private func shouldStop() -> Bool {
        lock.lock()
        defer { lock.unlock() }
        return stopped
    }
}
