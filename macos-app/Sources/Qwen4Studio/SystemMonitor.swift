import Foundation
import Darwin
import IOKit.ps

enum ThermalLevel: String, Sendable {
    case nominal
    case fair
    case serious
    case critical

    func label(lang: AppLanguage) -> String {
        switch self {
        case .nominal: return lang.t("Mát (Bình thường)", "Nominal (Cool)")
        case .fair: return lang.t("Ấm (Fair)", "Fair (Warm)")
        case .serious: return lang.t("Nóng (Giảm xung)", "Serious (Throttling)")
        case .critical: return lang.t("Quá nhiệt (Critical)", "Critical (Thermal Limit)")
        }
    }
}

enum MemoryPressureLevel: Sendable {
    case normal
    case elevated
    case high

    func label(lang: AppLanguage) -> String {
        switch self {
        case .normal: return lang.t("Ổn định", "Normal")
        case .elevated: return lang.t("Cao", "Elevated")
        case .high: return lang.t("Căng (Swap)", "High (Swap)")
        }
    }
}

struct SystemHardwareSnapshot: Sendable {
    var cpuUserPct: Double = 0
    var cpuSystemPct: Double = 0
    var cpuIdlePct: Double = 100
    var cpuTotalPct: Double { min(100, max(0, cpuUserPct + cpuSystemPct)) }

    var perfCores: Int = 0
    var effCores: Int = 0
    var logicalCores: Int = ProcessInfo.processInfo.processorCount

    var loadAvg1m: Double = 0
    var loadAvg5m: Double = 0
    var loadAvg15m: Double = 0

    var thermal: ThermalLevel = .nominal
    var lowPowerMode: Bool = false

    var hasBattery: Bool = false
    var batteryPct: Int = 100
    var isCharging: Bool = false
    var isPluggedIn: Bool = true

    var hostTotalRamGib: Double = Double(ProcessInfo.processInfo.physicalMemory) / (1024.0 * 1024.0 * 1024.0)
    var diskFreeGib: Double = 0
    var diskTotalGib: Double = 0
    var uptimeSeconds: TimeInterval = 0
    var osVersionString: String = ProcessInfo.processInfo.operatingSystemVersionString
}

/// Zero-overhead native macOS hardware telemetry sampler using Mach `host_statistics`, `sysctl`, `ProcessInfo`, and `IOKit.ps`.
final class SystemHardwareSampler: @unchecked Sendable {
    private var prevUser: UInt32 = 0
    private var prevSystem: UInt32 = 0
    private var prevIdle: UInt32 = 0
    private var prevNice: UInt32 = 0
    private var hasPrevCPU = false

    private let perfCores: Int
    private let effCores: Int
    private let logicalCores: Int
    private let hostTotalRamGib: Double

    init() {
        self.perfCores = Self.sysctlInt("hw.perflevel0.physicalcpu")
        self.effCores = Self.sysctlInt("hw.perflevel1.physicalcpu")
        self.logicalCores = ProcessInfo.processInfo.processorCount
        self.hostTotalRamGib = Double(ProcessInfo.processInfo.physicalMemory) / (1024.0 * 1024.0 * 1024.0)
    }

    func sample() -> SystemHardwareSnapshot {
        var snap = SystemHardwareSnapshot()
        snap.perfCores = perfCores
        snap.effCores = effCores
        snap.logicalCores = logicalCores
        snap.hostTotalRamGib = hostTotalRamGib
        snap.uptimeSeconds = ProcessInfo.processInfo.systemUptime
        snap.lowPowerMode = ProcessInfo.processInfo.isLowPowerModeEnabled

        switch ProcessInfo.processInfo.thermalState {
        case .nominal: snap.thermal = .nominal
        case .fair: snap.thermal = .fair
        case .serious: snap.thermal = .serious
        case .critical: snap.thermal = .critical
        @unknown default: snap.thermal = .nominal
        }

        // 1) Host CPU load delta via Mach `host_statistics(HOST_CPU_LOAD_INFO)`
        var cpuInfo = host_cpu_load_info()
        var count = mach_msg_type_number_t(MemoryLayout<host_cpu_load_info>.stride / MemoryLayout<integer_t>.stride)
        let kr = withUnsafeMutablePointer(to: &cpuInfo) { ptr in
            ptr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { intPtr in
                host_statistics(mach_host_self(), HOST_CPU_LOAD_INFO, intPtr, &count)
            }
        }
        if kr == KERN_SUCCESS {
            let u = cpuInfo.cpu_ticks.0
            let s = cpuInfo.cpu_ticks.1
            let i = cpuInfo.cpu_ticks.2
            let n = cpuInfo.cpu_ticks.3
            if hasPrevCPU {
                let du = Double(u &- prevUser) + Double(n &- prevNice)
                let ds = Double(s &- prevSystem)
                let di = Double(i &- prevIdle)
                let total = du + ds + di
                if total > 0 {
                    snap.cpuUserPct = (du / total) * 100.0
                    snap.cpuSystemPct = (ds / total) * 100.0
                    snap.cpuIdlePct = (di / total) * 100.0
                }
            }
            prevUser = u
            prevSystem = s
            prevIdle = i
            prevNice = n
            hasPrevCPU = true
        }

        // 2) System Load Averages (1m / 5m / 15m)
        var loads = [Double](repeating: 0, count: 3)
        if getloadavg(&loads, 3) == 3 {
            snap.loadAvg1m = loads[0]
            snap.loadAvg5m = loads[1]
            snap.loadAvg15m = loads[2]
        }

        // 3) Battery & AC Power via IOKit Power Sources
        if let psInfo = IOPSCopyPowerSourcesInfo()?.takeRetainedValue(),
           let list = IOPSCopyPowerSourcesList(psInfo)?.takeRetainedValue() as? [CFTypeRef] {
            for ps in list {
                if let desc = IOPSGetPowerSourceDescription(psInfo, ps)?.takeUnretainedValue() as? [String: Any] {
                    if let cur = desc[kIOPSCurrentCapacityKey as String] as? Int,
                       let maxCap = desc[kIOPSMaxCapacityKey as String] as? Int, maxCap > 0 {
                        snap.hasBattery = true
                        snap.batteryPct = min(100, max(0, (cur * 100) / maxCap))
                    }
                    if let charging = desc[kIOPSIsChargingKey as String] as? Bool {
                        snap.isCharging = charging
                    }
                    if let state = desc[kIOPSPowerSourceStateKey as String] as? String {
                        snap.isPluggedIn = (state == (kIOPSACPowerValue as String))
                    }
                }
            }
        }

        // 4) Root APFS Volume Free / Total space
        if let attrs = try? FileManager.default.attributesOfFileSystem(forPath: "/") {
            if let free = attrs[.systemFreeSize] as? NSNumber {
                snap.diskFreeGib = free.doubleValue / (1024.0 * 1024.0 * 1024.0)
            }
            if let total = attrs[.systemSize] as? NSNumber {
                snap.diskTotalGib = total.doubleValue / (1024.0 * 1024.0 * 1024.0)
            }
        }

        return snap
    }

    private static func sysctlInt(_ name: String) -> Int {
        var val: Int32 = 0
        var size = MemoryLayout<Int32>.size
        if sysctlbyname(name, &val, &size, nil, 0) == 0 {
            return Int(val)
        }
        return 0
    }
}
