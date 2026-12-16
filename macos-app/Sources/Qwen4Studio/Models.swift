import Foundation

enum ReasoningEffort: String, CaseIterable, Identifiable, Codable, Sendable {
    case low
    case high
    case off

    var id: String { rawValue }

    var label: String {
        switch self {
        case .low: return "Low"
        case .high: return "High"
        case .off: return "Off"
        }
    }

    func description(lang: AppLanguage) -> String {
        switch self {
        case .low: return lang.t("Suy luận nhanh (<think>)", "Fast reasoning (<think>)")
        case .high: return lang.t("Suy luận sâu (Toán/Code)", "Deep reasoning (Math/Code)")
        case .off: return lang.t("Trả lời thẳng (không <think>)", "Direct answer (no <think>)")
        }
    }
}

enum PrefillModeOption: String, CaseIterable, Identifiable, Codable, Sendable {
    case normal
    case turbo
    case ultra

    var id: String { rawValue }

    var label: String {
        switch self {
        case .normal: return "Normal"
        case .turbo: return "Turbo"
        case .ultra: return "Ultra"
        }
    }
}

enum NiahLengthOption: Int, CaseIterable, Identifiable, Sendable {
    case k4 = 4096
    case k8 = 8192
    case k16 = 16384
    case k32 = 32768
    case k64 = 65536
    case k128 = 130048

    var id: Int { rawValue }

    var label: String {
        switch self {
        case .k4: return "4K (4,096)"
        case .k8: return "8K (8,192)"
        case .k16: return "16K (16,384)"
        case .k32: return "32K (32,768)"
        case .k64: return "64K (65,536)"
        case .k128: return "128K (130,048)"
        }
    }

    var shortLabel: String {
        switch self {
        case .k4: return "4K"
        case .k8: return "8K"
        case .k16: return "16K"
        case .k32: return "32K"
        case .k64: return "64K"
        case .k128: return "128K"
        }
    }
}

struct ServerStatus: Codable, Sendable {
    let ok: Bool
    let tsMs: Int64?
    let device: String
    let physGib: Double
    let rssGib: Double
    let metalGib: Double
    let sysAvailGib: Double
    let sysTotalGib: Double
    let wiredGib: Double?
    let compressorGib: Double?
    let swapGib: Double?
    let budgetGib: Double?
    let pinnedLayers: Int?
    let allResident: Bool?
    let banks: Int?
    let arenasGib: Double
    let coreGib: Double
    let expGib: Double
    let ctxGib: Double
    let pleMib: Double?
    let pleRows: Int?
    let gdsfPop: Int
    let gdsfCap: Int
    let transientCap: Int?
    let ctxTokens: Int
    let maxSeq: Int
    let kvHotCap: Int?
    let kvBackend: String?
    let kvZeroWrite: Bool?
    let kvColdRamMib: Double?
    let kvGateEps: Double?
    let kvEvicted: Int?
    let kvSwappedIn: Int?
    let kvLseSkips: Int?
    let kvLseTriggers: Int?
    let kvSsdWriteMib: Double?
    let kvSsdReadMib: Double?
    let totalHits: Int64?
    let totalMisses: Int64?
    let totalBypasses: Int64?
    let totalMarkov: Int64?
    let nvmeTotalMib: Double?
    let drafter: String?

    enum CodingKeys: String, CodingKey {
        case ok
        case tsMs = "ts_ms"
        case device
        case physGib = "phys_gib"
        case rssGib = "rss_gib"
        case metalGib = "metal_gib"
        case sysAvailGib = "sys_avail_gib"
        case sysTotalGib = "sys_total_gib"
        case wiredGib = "wired_gib"
        case compressorGib = "compressor_gib"
        case swapGib = "swap_gib"
        case budgetGib = "budget_gib"
        case pinnedLayers = "pinned_layers"
        case allResident = "all_resident"
        case banks
        case arenasGib = "arenas_gib"
        case coreGib = "core_gib"
        case expGib = "exp_gib"
        case ctxGib = "ctx_gib"
        case pleMib = "ple_mib"
        case pleRows = "ple_rows"
        case gdsfPop = "gdsf_pop"
        case gdsfCap = "gdsf_cap"
        case transientCap = "transient_cap"
        case ctxTokens = "ctx_tokens"
        case maxSeq = "max_seq"
        case kvHotCap = "kv_hot_cap"
        case kvBackend = "kv_backend"
        case kvZeroWrite = "kv_zero_write"
        case kvColdRamMib = "kv_cold_ram_mib"
        case kvGateEps = "kv_gate_eps"
        case kvEvicted = "kv_evicted"
        case kvSwappedIn = "kv_swapped_in"
        case kvLseSkips = "kv_lse_skips"
        case kvLseTriggers = "kv_lse_triggers"
        case kvSsdWriteMib = "kv_ssd_write_mib"
        case kvSsdReadMib = "kv_ssd_read_mib"
        case totalHits = "total_hits"
        case totalMisses = "total_misses"
        case totalBypasses = "total_bypasses"
        case totalMarkov = "total_markov"
        case nvmeTotalMib = "nvme_total_mib"
        case drafter
    }
}

struct QueryStartPayload: Codable, Sendable {
    let promptTokens: Int
    let ctxBefore: Int
    let kvHotCap: Int?
    let maxSeq: Int?
    let askPhysGib: Double
    let askRssGib: Double
    let askMetalGib: Double
    let askSysAvailGib: Double
    let sysTotalGib: Double
    let coreGib: Double
    let expGib: Double
    let ctxGib: Double
    let speculative: Bool
    let topK: Int
    let reasoningEffort: String?
    let prefillMode: String?
    let niahTokens: Int?
    let niahDepthPct: Int?
    let niahNeedlePos: Int?
    let niahKey: String?

    enum CodingKeys: String, CodingKey {
        case promptTokens = "prompt_tokens"
        case ctxBefore = "ctx_before"
        case kvHotCap = "kv_hot_cap"
        case maxSeq = "max_seq"
        case askPhysGib = "ask_phys_gib"
        case askRssGib = "ask_rss_gib"
        case askMetalGib = "ask_metal_gib"
        case askSysAvailGib = "ask_sys_avail_gib"
        case sysTotalGib = "sys_total_gib"
        case coreGib = "core_gib"
        case expGib = "exp_gib"
        case ctxGib = "ctx_gib"
        case speculative
        case topK = "top_k"
        case reasoningEffort = "reasoning_effort"
        case prefillMode = "prefill_mode"
        case niahTokens = "niah_tokens"
        case niahDepthPct = "niah_depth_pct"
        case niahNeedlePos = "niah_needle_pos"
        case niahKey = "niah_key"
    }
}

struct PrefillProgressPayload: Codable, Sendable {
    let doneTokens: Int
    let totalTokens: Int
    let keptTokens: Int?
    let filterMs: Double?
    let prefillMode: String?
    let pct: Double
    let prefillTps: Double
    let elapsedS: Double
    let etaS: Double
    let kvHotCap: Int
    let kvZeroWrite: Bool?
    let kvColdRamMib: Double?
    let kvGateEps: Double?
    let kvEvicted: Int
    let kvSwappedIn: Int
    let kvLseSkips: Int
    let kvLseTriggers: Int
    let kvSsdWriteMib: Double
    let kvSsdReadMib: Double
    let physGib: Double
    let rssGib: Double
    let metalGib: Double
    let sysAvailGib: Double
    let swapGib: Double?

    enum CodingKeys: String, CodingKey {
        case doneTokens = "done_tokens"
        case totalTokens = "total_tokens"
        case keptTokens = "kept_tokens"
        case filterMs = "filter_ms"
        case prefillMode = "prefill_mode"
        case pct
        case prefillTps = "prefill_tps"
        case elapsedS = "elapsed_s"
        case etaS = "eta_s"
        case kvHotCap = "kv_hot_cap"
        case kvZeroWrite = "kv_zero_write"
        case kvColdRamMib = "kv_cold_ram_mib"
        case kvGateEps = "kv_gate_eps"
        case kvEvicted = "kv_evicted"
        case kvSwappedIn = "kv_swapped_in"
        case kvLseSkips = "kv_lse_skips"
        case kvLseTriggers = "kv_lse_triggers"
        case kvSsdWriteMib = "kv_ssd_write_mib"
        case kvSsdReadMib = "kv_ssd_read_mib"
        case physGib = "phys_gib"
        case rssGib = "rss_gib"
        case metalGib = "metal_gib"
        case sysAvailGib = "sys_avail_gib"
        case swapGib = "swap_gib"
    }
}

struct PrefillDonePayload: Codable, Sendable {
    let ttftMs: Double
    let prefillTps: Double
    let prefillPhysGib: Double
    let prefillRssGib: Double
    let gdsfPop: Int
    let gdsfCap: Int
    let firstDelta: String

    enum CodingKeys: String, CodingKey {
        case ttftMs = "ttft_ms"
        case prefillTps = "prefill_tps"
        case prefillPhysGib = "prefill_phys_gib"
        case prefillRssGib = "prefill_rss_gib"
        case gdsfPop = "gdsf_pop"
        case gdsfCap = "gdsf_cap"
        case firstDelta = "first_delta"
    }
}

struct StepPayload: Codable, Sendable {
    let delta: String
    let tokens: Int
    let ttftMs: Double
    let genMs: Double
    let totalMs: Double
    let overallTps: Double
    let warmTps: Double
    let instantTps: Double
    let peakTps: Double
    let tpotMs: Double
    let askPhysGib: Double
    let physGib: Double
    let rssGib: Double
    let metalGib: Double
    let sysAvailGib: Double
    let peakPhysGib: Double
    let deltaRamMib: Double
    let pleMib: Double
    let ctxTokens: Int
    let verifyPasses: Int
    let fusedPasses: Int
    let replays: Int
    let fast49k: Int
    let accPct: Double
    let avgTokPass: Double
    let treeB: Int
    let hitRate: Double
    let syncMisses: Int
    let asyncPreloads: Int
    let gdsfPop: Int
    let gdsfCap: Int
    let bypasses: Int
    let markov: Int
    let nvmeMib: Double
    let nvmePerTok: Double
    let xTrunk: Double
    let xLm: Double
    let xNvme: Double
    let xPle: Double
    let xMtp: Double
    let xCommit: Double

    enum CodingKeys: String, CodingKey {
        case delta, tokens
        case ttftMs = "ttft_ms"
        case genMs = "gen_ms"
        case totalMs = "total_ms"
        case overallTps = "overall_tps"
        case warmTps = "warm_tps"
        case instantTps = "instant_tps"
        case peakTps = "peak_tps"
        case tpotMs = "tpot_ms"
        case askPhysGib = "ask_phys_gib"
        case physGib = "phys_gib"
        case rssGib = "rss_gib"
        case metalGib = "metal_gib"
        case sysAvailGib = "sys_avail_gib"
        case peakPhysGib = "peak_phys_gib"
        case deltaRamMib = "delta_ram_mib"
        case pleMib = "ple_mib"
        case ctxTokens = "ctx_tokens"
        case verifyPasses = "verify_passes"
        case fusedPasses = "fused_passes"
        case replays
        case fast49k = "fast_49k"
        case accPct = "acc_pct"
        case avgTokPass = "avg_tok_pass"
        case treeB = "tree_b"
        case hitRate = "hit_rate"
        case syncMisses = "sync_misses"
        case asyncPreloads = "async_preloads"
        case gdsfPop = "gdsf_pop"
        case gdsfCap = "gdsf_cap"
        case bypasses, markov
        case nvmeMib = "nvme_mib"
        case nvmePerTok = "nvme_per_tok"
        case xTrunk = "x_trunk"
        case xLm = "x_lm"
        case xNvme = "x_nvme"
        case xPle = "x_ple"
        case xMtp = "x_mtp"
        case xCommit = "x_commit"
    }
}

struct DonePayload: Codable, Sendable {
    let tokens: Int
    let promptTokens: Int
    let ttftMs: Double
    let prefillTps: Double?
    let genMs: Double
    let totalMs: Double
    let overallTps: Double
    let warmTps: Double
    let peakTps: Double
    let tpotMs: Double
    let askPhysGib: Double
    let endPhysGib: Double
    let peakPhysGib: Double
    let endRssGib: Double
    let metalGib: Double
    let sysAvailGib: Double
    let deltaRamMib: Double
    let hitRate: Double
    let nvmeMib: Double
    let nvmePerTok: Double
    let accPct: Double
    let avgTokPass: Double
    let treeB: Int
    let bypasses: Int
    let markov: Int
    let ctxTokens: Int
    let reasoningEffort: String?

    enum CodingKeys: String, CodingKey {
        case tokens
        case promptTokens = "prompt_tokens"
        case ttftMs = "ttft_ms"
        case prefillTps = "prefill_tps"
        case genMs = "gen_ms"
        case totalMs = "total_ms"
        case overallTps = "overall_tps"
        case warmTps = "warm_tps"
        case peakTps = "peak_tps"
        case tpotMs = "tpot_ms"
        case askPhysGib = "ask_phys_gib"
        case endPhysGib = "end_phys_gib"
        case peakPhysGib = "peak_phys_gib"
        case endRssGib = "end_rss_gib"
        case metalGib = "metal_gib"
        case sysAvailGib = "sys_avail_gib"
        case deltaRamMib = "delta_ram_mib"
        case hitRate = "hit_rate"
        case nvmeMib = "nvme_mib"
        case nvmePerTok = "nvme_per_tok"
        case accPct = "acc_pct"
        case avgTokPass = "avg_tok_pass"
        case treeB = "tree_b"
        case bypasses, markov
        case ctxTokens = "ctx_tokens"
        case reasoningEffort = "reasoning_effort"
    }
}

struct StreamQueryParams: Sendable {
    let reasoningEffort: ReasoningEffort
    let prefillMode: PrefillModeOption
    let niahTokens: Int
    let niahDepthPct: Int
    let niahKey: String
    let maxTokens: Int
    let speculative: Bool
    let topK: Int
    let keepContext: Bool
    let repPenalty: Double
    let temperature: Double
    let prompt: String

    /// Encodes JSON with all control keys BEFORE `prompt` so the Rust backend parser never collides with prompt text.
    func encodeOrderedJSON() -> Data {
        func esc(_ s: String) -> String {
            var out = ""
            out.reserveCapacity(s.count + 16)
            for scalar in s.unicodeScalars {
                switch scalar {
                case "\"": out += "\\\""
                case "\\": out += "\\\\"
                case "\n": out += "\\n"
                case "\r": out += "\\r"
                case "\t": out += "\\t"
                default:
                    if scalar.value < 0x20 {
                        out += String(format: "\\u%04x", scalar.value)
                    } else {
                        out.unicodeScalars.append(scalar)
                    }
                }
            }
            return out
        }

        let json = """
        {"reasoning_effort":"\(reasoningEffort.rawValue)","prefill_mode":"\(prefillMode.rawValue)","niah_tokens":\(niahTokens),"niah_depth_pct":\(niahDepthPct),"niah_key":"\(esc(niahKey))","max_tokens":\(maxTokens),"speculative":\(speculative ? "true" : "false"),"top_k":\(topK),"keep_context":\(keepContext ? "true" : "false"),"rep_penalty":\(String(format: "%.2f", repPenalty)),"temperature":\(String(format: "%.2f", temperature)),"prompt":"\(esc(prompt))"}
        """
        return Data(json.utf8)
    }
}

enum SSEStreamEvent: Sendable {
    case queryStart(QueryStartPayload)
    case prefillProgress(PrefillProgressPayload)
    case prefillDone(PrefillDonePayload)
    case step(StepPayload)
    case done(DonePayload)
}

struct NiahVerdict: Sendable {
    let expectedKey: String
    let needlePos: Int
    let totalPromptTokens: Int
    let isHit: Bool
}

struct MessageMetrics: Sendable {
    var promptTokens: Int = 0
    var generatedTokens: Int = 0
    var ttftMs: Double = 0
    var prefillTps: Double = 0
    var overallTps: Double = 0
    var warmTps: Double = 0
    var peakTps: Double = 0
    var genMs: Double = 0
    var hitRate: Double = 0
    var askPhysGib: Double = 0
    var peakPhysGib: Double = 0
    var deltaRamMib: Double = 0
    var nvmePerTok: Double = 0
    var avgTokPass: Double = 0
    var accPct: Double = 0
}

struct ChatMessage: Identifiable, Sendable {
    enum Role: Sendable {
        case user
        case assistant
        case systemNotice
    }

    let id: UUID
    let role: Role
    let timestamp: Date
    let reasoningEffort: ReasoningEffort
    var rawText: String
    var thinkingText: String
    var answerText: String
    var hasThinking: Bool
    var isThinkingActive: Bool
    var thinkDurationSec: Double?
    var isStreaming: Bool
    var metrics: MessageMetrics?
    var niahVerdict: NiahVerdict?
    var attachmentLabel: String?

    init(
        id: UUID = UUID(),
        role: Role,
        timestamp: Date = Date(),
        reasoningEffort: ReasoningEffort = .off,
        rawText: String = "",
        thinkingText: String = "",
        answerText: String = "",
        hasThinking: Bool = false,
        isThinkingActive: Bool = false,
        thinkDurationSec: Double? = nil,
        isStreaming: Bool = false,
        metrics: MessageMetrics? = nil,
        niahVerdict: NiahVerdict? = nil,
        attachmentLabel: String? = nil
    ) {
        self.id = id
        self.role = role
        self.timestamp = timestamp
        self.reasoningEffort = reasoningEffort
        self.rawText = rawText
        self.thinkingText = thinkingText
        self.answerText = answerText
        self.hasThinking = hasThinking
        self.isThinkingActive = isThinkingActive
        self.thinkDurationSec = thinkDurationSec
        self.isStreaming = isStreaming
        self.metrics = metrics
        self.niahVerdict = niahVerdict
        self.attachmentLabel = attachmentLabel
    }
}

struct TelemetrySample: Identifiable, Sendable {
    let id: Int
    let value1: Double
    let value2: Double
}

struct XRayBreakdown: Sendable {
    var trunkMs: Double = 0
    var mtpMs: Double = 0
    var nvmeMs: Double = 0
    var pleMs: Double = 0
    var lmMs: Double = 0
    var commitMs: Double = 0

    var totalMs: Double {
        max(0.01, trunkMs + mtpMs + nvmeMs + pleMs + lmMs + commitMs)
    }
}

struct RunHistoryItem: Identifiable, Sendable {
    let id = UUID()
    let index: Int
    let time: Date
    let title: String
    let reasoning: ReasoningEffort
    let promptTokens: Int
    let generatedTokens: Int
    let ttftMs: Double
    let prefillTps: Double
    let overallTps: Double
    let warmTps: Double
    let peakTps: Double
    let askPhysGib: Double
    let peakPhysGib: Double
    let deltaRamMib: Double
    let hitRate: Double
    let nvmePerTok: Double
    let niahHit: Bool?
}

struct PromptPreset: Identifiable, Sendable {
    let id: Int
    let title: String
    let icon: String
    let prompt: String
    let suggestedReasoning: ReasoningEffort

    static func presets(for lang: AppLanguage) -> [PromptPreset] {
        if lang == .en {
            return [
                PromptPreset(
                    id: 0,
                    title: "Logic Puzzle (Thinking)",
                    icon: "brain.head.profile",
                    prompt: #"There are 3 boxes: Box A is labeled "Apples", Box B is labeled "Oranges", Box C is labeled "Apples & Oranges". All 3 labels are WRONG. You may pick only 1 fruit from 1 box without looking inside. How do you identify all 3 boxes accurately? Explain concisely."#,
                    suggestedReasoning: .low
                ),
                PromptPreset(
                    id: 1,
                    title: "Rust binary_search",
                    icon: "chevron.left.forwardslash.chevron.right",
                    prompt: "Write a generic Rust binary_search function for sorted slices with 2 unit tests and a concise time/space complexity explanation.",
                    suggestedReasoning: .low
                ),
                PromptPreset(
                    id: 2,
                    title: "Combinatorics (High)",
                    icon: "function",
                    prompt: "How many 4-digit positive integers with all distinct digits can be formed from {0, 1, 2, 3, 4, 5} that are divisible by 5? Show clear step-by-step reasoning.",
                    suggestedReasoning: .high
                ),
                PromptPreset(
                    id: 3,
                    title: "Unified Memory",
                    icon: "cpu",
                    prompt: "Briefly explain how Apple Silicon Unified Memory combined with Metal 3.1, 2-Class Slab GDSF, and NVMe F_NOCACHE runs a 35B MoE model fast under flexible RAM budgets.",
                    suggestedReasoning: .off
                ),
            ]
        }
        return [
            PromptPreset(
                id: 0,
                title: "Đố Logic (Thinking)",
                icon: "brain.head.profile",
                prompt: #"Một người có 3 chiếc hộp: Hộp A dán nhãn "Táo", Hộp B dán nhãn "Cam", Hộp C dán nhãn "Táo & Cam". Cả 3 nhãn đều dán SAI. Bạn chỉ được lấy đúng 1 quả từ 1 hộp duy nhất mà không nhìn vào bên trong. Hãy chỉ ra cách xác định chính xác từng hộp và giải thích ngắn gọn bằng tiếng Việt."#,
                suggestedReasoning: .low
            ),
            PromptPreset(
                id: 1,
                title: "Rust binary_search",
                icon: "chevron.left.forwardslash.chevron.right",
                prompt: "Viết hàm binary_search tổng quát bằng Rust cho slice đã sắp xếp kèm 2 unit test và giải thích ngắn gọn độ phức tạp bằng tiếng Việt.",
                suggestedReasoning: .low
            ),
            PromptPreset(
                id: 2,
                title: "Toán tổ hợp (High)",
                icon: "function",
                prompt: "Có bao nhiêu số nguyên dương có 4 chữ số đôi một khác nhau được lập từ các chữ số {0, 1, 2, 3, 4, 5} và chia hết cho 5? Trình bày từng bước rõ ràng bằng tiếng Việt.",
                suggestedReasoning: .high
            ),
            PromptPreset(
                id: 3,
                title: "Unified Memory",
                icon: "cpu",
                prompt: "Giải thích ngắn gọn bằng tiếng Việt vì sao kiến trúc Unified Memory của Apple Silicon kết hợp Metal 3.1, 2-Class Slab GDSF và NVMe F_NOCACHE giúp chạy Qwen4-35B-A3B nhanh với RAM linh hoạt.",
                suggestedReasoning: .off
            ),
        ]
    }
}

/// Parses live `<think>...</think>` streams cleanly, including partial closing tags across chunks.
enum ThinkStreamParser {
    struct Result: Sendable {
        let hasThink: Bool
        let inThink: Bool
        let thinking: String
        let answer: String
    }

    static func parse(raw: String, reasoningEffort: ReasoningEffort) -> Result {
        if reasoningEffort != .off {
            let clean = raw.hasPrefix("<think>") ? String(raw.dropFirst(7)) : raw
            if let range = clean.range(of: "</think>") {
                let thinkPart = String(clean[..<range.lowerBound]).trimmingCharacters(in: .whitespacesAndNewlines)
                let ansPart = String(clean[range.upperBound...]).trimmingLeadingWhitespace()
                return Result(hasThink: true, inThink: false, thinking: thinkPart, answer: ansPart)
            } else {
                return Result(hasThink: true, inThink: true, thinking: stripPartialCloseTag(clean), answer: "")
            }
        }

        let trimmedStart = raw.trimmingLeadingWhitespace()
        if trimmedStart.hasPrefix("<think>") {
            let body = String(trimmedStart.dropFirst(7))
            if let range = body.range(of: "</think>") {
                let thinkPart = String(body[..<range.lowerBound]).trimmingCharacters(in: .whitespacesAndNewlines)
                let ansPart = String(body[range.upperBound...]).trimmingLeadingWhitespace()
                return Result(hasThink: true, inThink: false, thinking: thinkPart, answer: ansPart)
            } else {
                return Result(hasThink: true, inThink: true, thinking: stripPartialCloseTag(body), answer: "")
            }
        }

        return Result(hasThink: false, inThink: false, thinking: "", answer: raw)
    }

    private static func stripPartialCloseTag(_ text: String) -> String {
        let tag = "</think>"
        for len in stride(from: tag.count - 1, through: 1, by: -1) {
            let prefix = String(tag.prefix(len))
            if text.hasSuffix(prefix) {
                return String(text.dropLast(len))
            }
        }
        return text
    }
}

extension String {
    func trimmingLeadingWhitespace() -> String {
        guard let idx = firstIndex(where: { !$0.isWhitespace && !$0.isNewline }) else {
            return ""
        }
        return String(self[idx...])
    }
}
