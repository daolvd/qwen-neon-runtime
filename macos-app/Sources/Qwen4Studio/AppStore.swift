import Foundation
import Observation
import AppKit

enum ConnectionHealth: Sendable {
    case connecting
    case connected
    case busyExternal
    case offline(String)

    func label(lang: AppLanguage) -> String {
        switch self {
        case .connecting: return lang.t("Đang kết nối...", "Connecting...")
        case .connected: return lang.t("Trực tuyến", "Online")
        case .busyExternal: return lang.t("Đang bận (Web/Client)", "Busy (Web/Client)")
        case .offline: return lang.t("Mất kết nối", "Offline")
        }
    }
}

struct LivePrefillState: Sendable {
    var isVisible: Bool = false
    var isCompleted: Bool = false
    var serverAccepted: Bool = false
    var doneTokens: Int = 0
    var totalTokens: Int = 0
    var keptTokens: Int?
    var filterMs: Double?
    var prefillMode: String = "normal"
    var pct: Double = 0
    var prefillTps: Double = 0
    var elapsedS: Double = 0
    var etaS: Double = 0
    var kvHotCap: Int = 8192
    var kvZeroWrite: Bool = true
    var kvColdRamMib: Double = 0
    var kvGateEps: Double = 0
    var kvEvicted: Int = 0
    var kvSwappedIn: Int = 0
    var kvLseSkips: Int = 0
    var kvLseTriggers: Int = 0
    var kvSsdWriteMib: Double = 0
    var kvSsdReadMib: Double = 0
}

@MainActor
@Observable
final class AppStore {
    // Language & UI Preferences
    var language: AppLanguage {
        didSet {
            UserDefaults.standard.set(language.rawValue, forKey: "qwen4.studio.language")
        }
    }
    var showLiveHudStrip: Bool = true

    // Connection & Server
    var serverURL: String = "http://127.0.0.1:7860"
    var connectionHealth: ConnectionHealth = .connecting
    var status: ServerStatus?
    var systemMetrics = SystemHardwareSnapshot()

    // Composer & Inference Settings
    var promptText: String = ""
    var attachedFileName: String?
    var attachedFileContent: String?
    var attachedFileBytes: Int = 0

    var reasoningEffort: ReasoningEffort = .low
    var prefillMode: PrefillModeOption = .normal
    var fullEOS: Bool = true
    var maxTokens: Int = 1024
    var topK: Int = 6
    var speculative: Bool = true
    var keepContext: Bool = true
    var repPenalty: Double = 1.08
    var temperature: Double = 0.0

    // 128K NIAH Stress Test Controls
    var niahLength: NiahLengthOption = .k128
    var niahDepthPct: Int = 50
    var niahKey: String = "QWEN4-128K-M3PRO-9942"

    // Chat & Execution State
    var messages: [ChatMessage] = []
    var history: [RunHistoryItem] = []
    var isGenerating: Bool = false
    var phaseBadge: String = "SẴN SÀNG"
    var showRawMessages: Bool = false
    var showInspector: Bool = true

    // Live Telemetry State
    var prefillState = LivePrefillState()
    var liveMetrics = MessageMetrics()
    var liveVerifyPasses: Int = 0
    var liveFast49k: Int = 0
    var liveTreeB: Int = 0
    var liveBypasses: Int = 0
    var liveMarkov: Int = 0
    var livePhysGib: Double = 0
    var liveRssGib: Double = 0
    var liveMetalGib: Double = 0
    var liveSysAvailGib: Double = 0
    var liveSwapGib: Double = 0
    var liveCtxTokens: Int = 0
    var liveGdsfPop: Int = 0
    var liveGdsfCap: Int = 0
    var askRamBaseline: Double = 0

    var xray = XRayBreakdown()
    var tpsSeries: [TelemetrySample] = []
    var ramSeries: [TelemetrySample] = []
    var cpuSeries: [TelemetrySample] = []
    var liveTpotMs: Double = 0

    var memoryPressure: MemoryPressureLevel {
        if liveSwapGib > 6.0 || (liveSysAvailGib > 0 && liveSysAvailGib < 1.5) {
            return .high
        }
        if liveSwapGib > 2.0 || (liveSysAvailGib > 0 && liveSysAvailGib < 3.0) {
            return .elevated
        }
        return .normal
    }

    private let client = Qwen4Client()
    private let hwSampler = SystemHardwareSampler()
    private var pollTask: Task<Void, Never>?
    private var activeStreamHandle: SSEStreamHandle?
    private var prefillTickerTask: Task<Void, Never>?
    private var prefillStartTime: Date?
    private var sampleCounter: Int = 0
    private var cpuSampleCounter: Int = 0
    private var activeThinkStart: Date?
    private var activeNiahKey: String = ""
    private var activeNiahNeedlePos: Int = 0
    private var activeRunTitle: String = ""

    init() {
        if let saved = UserDefaults.standard.string(forKey: "qwen4.studio.language"),
           let lang = AppLanguage(rawValue: saved) {
            self.language = lang
        } else {
            self.language = .vi
        }
        self.systemMetrics = hwSampler.sample()
        startStatusPolling()
    }

    func startStatusPolling() {
        pollTask?.cancel()
        pollTask = Task { [weak self] in
            guard let self else { return }
            while !Task.isCancelled {
                // Local Mach/IOKit hardware health updates continuously even while LLM is streaming
                let hw = self.hwSampler.sample()
                self.systemMetrics = hw
                self.cpuSampleCounter += 1
                if self.cpuSeries.count >= 120 { self.cpuSeries.removeFirst() }
                self.cpuSeries.append(TelemetrySample(id: self.cpuSampleCounter, value1: hw.cpuTotalPct, value2: hw.cpuSystemPct))

                if !self.isGenerating {
                    await self.refreshStatusOnce()
                }
                try? await Task.sleep(for: .seconds(2))
            }
        }
    }

    func refreshStatusOnce() async {
        do {
            let st = try await client.fetchStatus(baseURL: serverURL)
            self.status = st
            self.connectionHealth = .connected
            self.livePhysGib = st.physGib
            self.liveRssGib = st.rssGib
            self.liveMetalGib = st.metalGib
            self.liveSysAvailGib = st.sysAvailGib
            self.liveSwapGib = st.swapGib ?? 0
            self.liveCtxTokens = st.ctxTokens
            self.liveGdsfPop = st.gdsfPop
            self.liveGdsfCap = st.gdsfCap
            if self.askRamBaseline == 0 {
                self.askRamBaseline = st.physGib
            }
        } catch let urlErr as URLError where urlErr.code == .timedOut {
            // Single-threaded backend is actively streaming another client (e.g. Web UI tab)
            if status != nil {
                self.connectionHealth = .busyExternal
            } else {
                self.connectionHealth = .offline("Hết thời gian kết nối")
            }
        } catch {
            self.connectionHealth = .offline(error.localizedDescription)
        }
    }

    func openWebUIInBrowser() {
        if let url = URL(string: serverURL) {
            NSWorkspace.shared.open(url)
        }
    }

    func applyPreset(_ preset: PromptPreset) {
        self.promptText = preset.prompt
        self.reasoningEffort = preset.suggestedReasoning
    }

    func attachFile(from url: URL) {
        let accessed = url.startAccessingSecurityScopedResource()
        defer {
            if accessed { url.stopAccessingSecurityScopedResource() }
        }
        do {
            let attrs = try FileManager.default.attributesOfItem(atPath: url.path)
            let size = (attrs[.size] as? NSNumber)?.intValue ?? 0
            if size > 7 * 1024 * 1024 {
                messages.append(
                    ChatMessage(
                        role: .systemNotice,
                        answerText: "File \"\(url.lastPathComponent)\" vượt quá 7 MiB (tối đa ~128K token ≈ 500–800 KB văn bản)."
                    )
                )
                return
            }
            let content = try String(contentsOf: url, encoding: .utf8)
            self.attachedFileName = url.lastPathComponent
            self.attachedFileContent = content
            self.attachedFileBytes = size
            if self.promptText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                self.promptText = "Hãy tóm tắt ngắn gọn nội dung chính và các chi tiết quan trọng nhất của tài liệu này bằng tiếng Việt."
            }
        } catch {
            messages.append(
                ChatMessage(
                    role: .systemNotice,
                    answerText: "Không đọc được file UTF-8 \"\(url.lastPathComponent)\": \(error.localizedDescription)"
                )
            )
        }
    }

    func clearAttachment() {
        attachedFileName = nil
        attachedFileContent = nil
        attachedFileBytes = 0
    }

    func resetContext() {
        guard !isGenerating else { return }
        Task {
            do {
                let st = try await client.resetContext(baseURL: serverURL)
                self.status = st
                self.liveCtxTokens = st.ctxTokens
                self.prefillState.isVisible = false
                self.messages.append(
                    ChatMessage(
                        role: .systemNotice,
                        answerText: "Đã xoá KV/GDN Context về 0 token (\(st.allResident == true ? "toàn bộ 40 layer" : "\(st.gdsfCap) khe GDSF Expert") vẫn được giữ nóng trong RAM)."
                    )
                )
            } catch {
                self.messages.append(
                    ChatMessage(
                        role: .systemNotice,
                        answerText: "Lỗi khi xoá Context: \(error.localizedDescription)"
                    )
                )
            }
        }
    }

    func clearChatMessages() {
        guard !isGenerating else { return }
        messages.removeAll()
        prefillState.isVisible = false
    }

    func stopGeneration() {
        activeStreamHandle?.cancel()
        activeStreamHandle = nil
        prefillTickerTask?.cancel()
        prefillTickerTask = nil
        if isGenerating {
            isGenerating = false
            phaseBadge = language.t("ĐÃ DỪNG", "STOPPED")
            if let lastIdx = messages.indices.last, messages[lastIdx].role == .assistant {
                messages[lastIdx].isStreaming = false
                messages[lastIdx].isThinkingActive = false
            }
        }
    }

    func sendPrompt() {
        guard !isGenerating else { return }
        let userInput = promptText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !userInput.isEmpty || attachedFileContent != nil else { return }

        let finalPrompt: String
        var attachBadge: String? = nil
        if let fileName = attachedFileName, let fileContent = attachedFileContent {
            let kb = Double(attachedFileBytes) / 1024.0
            let estTok = max(1, fileContent.count / 4)
            attachBadge = "\(fileName) (\(String(format: "%.1f", kb)) KB ≈ \(estTok.formatted()) tok)"
            finalPrompt = """
            Dưới đây là nội dung file "\(fileName)" (\(String(format: "%.1f", kb)) KB):

            \(fileContent)

            Yêu cầu: \(userInput)
            """
        } else {
            finalPrompt = userInput
        }

        let displayPrompt = userInput.isEmpty ? "Phân tích file đính kèm" : userInput
        promptText = ""
        clearAttachment()

        // First turn of a fresh chat ALWAYS resets stale backend context (e.g. leftover 37K/128K NIAH from Web UI).
        let hasPriorChatTurn = messages.contains { $0.role == .user || $0.role == .assistant }
        let effectiveKeepContext = keepContext && hasPriorChatTurn

        let params = StreamQueryParams(
            reasoningEffort: reasoningEffort,
            prefillMode: prefillMode,
            niahTokens: 0,
            niahDepthPct: 50,
            niahKey: "",
            maxTokens: fullEOS ? 0 : maxTokens,
            speculative: speculative,
            topK: topK,
            keepContext: effectiveKeepContext,
            repPenalty: repPenalty,
            temperature: temperature,
            prompt: finalPrompt
        )

        startStreamingRun(
            userDisplayPrompt: displayPrompt,
            attachmentLabel: attachBadge,
            params: params
        )
    }

    func runNiahTest() {
        guard !isGenerating else { return }
        let cleanKey = niahKey.trimmingCharacters(in: .whitespacesAndNewlines)
        let effectiveKey = cleanKey.isEmpty ? "QWEN4-128K-M3PRO-9942" : cleanKey
        let maxNiahGen = reasoningEffort == .off ? 64 : 256

        let params = StreamQueryParams(
            reasoningEffort: reasoningEffort,
            prefillMode: prefillMode,
            niahTokens: niahLength.rawValue,
            niahDepthPct: niahDepthPct,
            niahKey: effectiveKey,
            maxTokens: maxNiahGen,
            speculative: speculative,
            topK: topK,
            keepContext: false,
            repPenalty: repPenalty,
            temperature: temperature,
            prompt: ""
        )

        let label = "🧪 NIAH \(niahLength.shortLabel) (\(niahLength.rawValue.formatted()) tok) • Depth \(niahDepthPct)% • Key: \(effectiveKey)"
        startStreamingRun(
            userDisplayPrompt: label,
            attachmentLabel: "Server-Generated 128K KV Test (\(prefillMode.label))",
            params: params
        )
    }

    private func startStreamingRun(
        userDisplayPrompt: String,
        attachmentLabel: String?,
        params: StreamQueryParams
    ) {
        isGenerating = true
        phaseBadge = params.niahTokens > 0 ? "PREFILL \(niahLength.shortLabel)..." : "ĐANG PREFILL..."
        activeRunTitle = userDisplayPrompt
        activeNiahKey = params.niahTokens > 0 ? params.niahKey : ""
        activeNiahNeedlePos = 0
        activeThinkStart = nil

        tpsSeries.removeAll(keepingCapacity: true)
        ramSeries.removeAll(keepingCapacity: true)
        sampleCounter = 0
        liveMetrics = MessageMetrics()
        xray = XRayBreakdown()
        liveVerifyPasses = 0
        liveFast49k = 0
        liveTreeB = 0
        liveBypasses = 0
        liveMarkov = 0

        prefillStartTime = Date()
        prefillState = LivePrefillState(
            isVisible: true,
            isCompleted: false,
            serverAccepted: false,
            doneTokens: 0,
            totalTokens: params.niahTokens,
            prefillMode: params.prefillMode.rawValue,
            pct: 0,
            kvHotCap: status?.kvHotCap ?? 8192
        )

        prefillTickerTask?.cancel()
        prefillTickerTask = Task { [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(for: .milliseconds(250))
                guard let self, self.isGenerating, !self.prefillState.isCompleted else { break }
                if let t0 = self.prefillStartTime {
                    let el = Date().timeIntervalSince(t0)
                    self.prefillState.elapsedS = el
                    if !self.prefillState.serverAccepted && el > 2.0 {
                        self.phaseBadge = self.language.t(
                            "CHỜ HÀNG ĐỢI (\(String(format: "%.0fs", el)))...",
                            "QUEUED (\(String(format: "%.0fs", el)))..."
                        )
                    } else if self.prefillState.pct <= 0.1 {
                        self.phaseBadge = self.language.t(
                            "PREFILL (\(String(format: "%.1fs", el)))...",
                            "PREFILLING (\(String(format: "%.1fs", el)))..."
                        )
                    }
                }
            }
        }

        messages.append(
            ChatMessage(
                role: .user,
                reasoningEffort: params.reasoningEffort,
                rawText: userDisplayPrompt,
                answerText: userDisplayPrompt,
                attachmentLabel: attachmentLabel
            )
        )

        let assistantId = UUID()
        messages.append(
            ChatMessage(
                role: .assistant,
                reasoningEffort: params.reasoningEffort,
                hasThinking: params.reasoningEffort != .off,
                isThinkingActive: params.reasoningEffort != .off,
                isStreaming: true
            )
        )

        activeStreamHandle?.cancel()
        activeStreamHandle = nil
        do {
            activeStreamHandle = try client.startStream(
                baseURL: serverURL,
                params: params,
                onHeaders: { [weak self] in
                    MainActor.assumeIsolated {
                        guard let self, self.isGenerating else { return }
                        self.prefillState.serverAccepted = true
                        self.prefillStartTime = Date()
                    }
                },
                onEvent: { [weak self] event in
                    MainActor.assumeIsolated {
                        guard let self, self.isGenerating else { return }
                        self.handleSSEEvent(event, assistantId: assistantId, params: params)
                    }
                },
                onComplete: { [weak self] error in
                    MainActor.assumeIsolated {
                        guard let self else { return }
                        self.activeStreamHandle = nil
                        self.prefillTickerTask?.cancel()
                        self.prefillTickerTask = nil
                        if let error {
                            if let idx = self.messages.firstIndex(where: { $0.id == assistantId }) {
                                self.messages[idx].isStreaming = false
                                self.messages[idx].isThinkingActive = false
                                if self.messages[idx].rawText.isEmpty {
                                    self.messages[idx].answerText = "⚠️ \(error.localizedDescription)"
                                } else {
                                    self.messages[idx].answerText += "\n\n⚠️ [\(error.localizedDescription)]"
                                }
                            }
                            self.phaseBadge = self.language.t("LỖI", "ERROR")
                        }
                        if let idx = self.messages.firstIndex(where: { $0.id == assistantId }) {
                            self.messages[idx].isStreaming = false
                            if self.messages[idx].isThinkingActive {
                                self.messages[idx].isThinkingActive = false
                                if let t0 = self.activeThinkStart {
                                    self.messages[idx].thinkDurationSec = Date().timeIntervalSince(t0)
                                }
                            }
                        }
                        self.isGenerating = false
                        Task { await self.refreshStatusOnce() }
                    }
                }
            )
        } catch {
            if let idx = messages.firstIndex(where: { $0.id == assistantId }) {
                messages[idx].isStreaming = false
                messages[idx].isThinkingActive = false
                messages[idx].answerText = "⚠️ \(error.localizedDescription)"
            }
            prefillTickerTask?.cancel()
            prefillTickerTask = nil
            isGenerating = false
            phaseBadge = language.t("LỖI", "ERROR")
        }
    }

    private func handleSSEEvent(
        _ event: SSEStreamEvent,
        assistantId: UUID,
        params: StreamQueryParams
    ) {
        guard let msgIdx = messages.firstIndex(where: { $0.id == assistantId }) else { return }

        switch event {
        case .queryStart(let d):
            connectionHealth = .connected
            askRamBaseline = d.askPhysGib
            livePhysGib = d.askPhysGib
            liveRssGib = d.askRssGib
            liveMetalGib = d.askMetalGib
            liveSysAvailGib = d.askSysAvailGib
            liveMetrics.promptTokens = d.promptTokens
            liveMetrics.askPhysGib = d.askPhysGib
            liveMetrics.peakPhysGib = d.askPhysGib
            if let pos = d.niahNeedlePos { activeNiahNeedlePos = pos }

            prefillState.isVisible = true
            prefillState.isCompleted = false
            prefillState.serverAccepted = true
            prefillState.doneTokens = 0
            prefillState.totalTokens = d.promptTokens
            prefillState.kvHotCap = d.kvHotCap ?? 8192
            prefillState.pct = 0
            pushRamSample(phys: d.askPhysGib, rss: d.askRssGib)

        case .prefillProgress(let d):
            prefillState.isVisible = true
            prefillState.doneTokens = d.doneTokens
            prefillState.totalTokens = d.totalTokens
            prefillState.keptTokens = d.keptTokens
            prefillState.filterMs = d.filterMs
            prefillState.prefillMode = d.prefillMode ?? params.prefillMode.rawValue
            prefillState.pct = d.pct
            prefillState.prefillTps = d.prefillTps
            prefillState.elapsedS = d.elapsedS
            prefillState.etaS = d.etaS
            prefillState.kvHotCap = d.kvHotCap
            prefillState.kvZeroWrite = d.kvZeroWrite ?? true
            prefillState.kvColdRamMib = d.kvColdRamMib ?? 0
            prefillState.kvGateEps = d.kvGateEps ?? 0
            prefillState.kvEvicted = d.kvEvicted
            prefillState.kvSwappedIn = d.kvSwappedIn
            prefillState.kvLseSkips = d.kvLseSkips
            prefillState.kvLseTriggers = d.kvLseTriggers
            prefillState.kvSsdWriteMib = d.kvSsdWriteMib
            prefillState.kvSsdReadMib = d.kvSsdReadMib

            phaseBadge = "PREFILL \(Int(d.pct))% (\(Int(d.prefillTps)) tok/s)"
            liveMetrics.prefillTps = d.prefillTps
            livePhysGib = d.physGib
            liveRssGib = d.rssGib
            liveMetalGib = d.metalGib
            liveSysAvailGib = d.sysAvailGib
            if let sw = d.swapGib { liveSwapGib = sw }
            liveCtxTokens = d.doneTokens
            liveMetrics.peakPhysGib = max(liveMetrics.peakPhysGib, d.physGib)
            pushRamSample(phys: d.physGib, rss: d.rssGib)

        case .prefillDone(let d):
            prefillTickerTask?.cancel()
            prefillTickerTask = nil
            activeThinkStart = Date()
            liveMetrics.ttftMs = d.ttftMs
            liveMetrics.prefillTps = d.prefillTps
            liveGdsfPop = d.gdsfPop
            liveGdsfCap = d.gdsfCap
            livePhysGib = d.prefillPhysGib
            liveRssGib = d.prefillRssGib
            prefillState.isCompleted = true
            prefillState.pct = 100.0
            prefillState.elapsedS = d.ttftMs / 1000.0
            prefillState.etaS = 0
            prefillState.doneTokens = prefillState.totalTokens
            prefillState.prefillTps = d.prefillTps

            phaseBadge = params.reasoningEffort != .off
                ? language.t("ĐANG SUY LUẬN...", "THINKING...")
                : language.t("ĐANG SINH TOKEN...", "DECODING...")
            if !d.firstDelta.isEmpty {
                appendDelta(d.firstDelta, at: msgIdx, reasoning: params.reasoningEffort)
            }
            pushRamSample(phys: d.prefillPhysGib, rss: d.prefillRssGib)

        case .step(let d):
            if !d.delta.isEmpty {
                appendDelta(d.delta, at: msgIdx, reasoning: params.reasoningEffort)
            }
            if !messages[msgIdx].isThinkingActive {
                phaseBadge = "DECODE \(String(format: "%.1f", d.overallTps)) tok/s"
            }

            liveMetrics.generatedTokens = d.tokens
            liveMetrics.ttftMs = d.ttftMs
            liveMetrics.overallTps = d.overallTps
            liveMetrics.warmTps = d.warmTps
            liveMetrics.peakTps = d.peakTps
            liveMetrics.genMs = d.genMs
            liveTpotMs = d.tpotMs
            liveMetrics.hitRate = d.hitRate
            liveMetrics.askPhysGib = d.askPhysGib
            liveMetrics.peakPhysGib = d.peakPhysGib
            liveMetrics.deltaRamMib = d.deltaRamMib
            liveMetrics.nvmePerTok = d.nvmePerTok
            liveMetrics.avgTokPass = d.avgTokPass
            liveMetrics.accPct = d.accPct

            livePhysGib = d.physGib
            liveRssGib = d.rssGib
            liveMetalGib = d.metalGib
            liveSysAvailGib = d.sysAvailGib
            liveCtxTokens = d.ctxTokens
            liveVerifyPasses = d.verifyPasses
            liveFast49k = d.fast49k
            liveTreeB = d.treeB
            liveGdsfPop = d.gdsfPop
            liveGdsfCap = d.gdsfCap
            liveBypasses = d.bypasses
            liveMarkov = d.markov

            xray = XRayBreakdown(
                trunkMs: d.xTrunk,
                mtpMs: d.xMtp,
                nvmeMs: d.xNvme,
                pleMs: d.xPle,
                lmMs: d.xLm,
                commitMs: d.xCommit
            )

            sampleCounter += 1
            if tpsSeries.count >= 240 { tpsSeries.removeFirst() }
            tpsSeries.append(TelemetrySample(id: sampleCounter, value1: d.instantTps, value2: d.overallTps))
            pushRamSample(phys: d.physGib, rss: d.rssGib)

            messages[msgIdx].metrics = liveMetrics

        case .done(let d):
            messages[msgIdx].isStreaming = false
            if messages[msgIdx].isThinkingActive {
                messages[msgIdx].isThinkingActive = false
                if let t0 = activeThinkStart {
                    messages[msgIdx].thinkDurationSec = Date().timeIntervalSince(t0)
                }
            }
            let pfTps = d.prefillTps ?? (d.ttftMs > 0 ? Double(d.promptTokens) / (d.ttftMs / 1000.0) : 0)
            let finalMetrics = MessageMetrics(
                promptTokens: d.promptTokens,
                generatedTokens: d.tokens,
                ttftMs: d.ttftMs,
                prefillTps: pfTps,
                overallTps: d.overallTps,
                warmTps: d.warmTps,
                peakTps: d.peakTps,
                genMs: d.genMs,
                hitRate: d.hitRate,
                askPhysGib: d.askPhysGib,
                peakPhysGib: d.peakPhysGib,
                deltaRamMib: d.deltaRamMib,
                nvmePerTok: d.nvmePerTok,
                avgTokPass: d.avgTokPass,
                accPct: d.accPct
            )
            liveMetrics = finalMetrics
            liveTpotMs = d.tpotMs
            messages[msgIdx].metrics = finalMetrics

            var hitResult: Bool? = nil
            if !activeNiahKey.isEmpty {
                let hit = messages[msgIdx].rawText.contains(activeNiahKey)
                hitResult = hit
                messages[msgIdx].niahVerdict = NiahVerdict(
                    expectedKey: activeNiahKey,
                    needlePos: activeNiahNeedlePos,
                    totalPromptTokens: d.promptTokens,
                    isHit: hit
                )
            }

            let eff = ReasoningEffort(rawValue: d.reasoningEffort ?? params.reasoningEffort.rawValue) ?? params.reasoningEffort
            history.insert(
                RunHistoryItem(
                    index: history.count + 1,
                    time: Date(),
                    title: activeRunTitle,
                    reasoning: eff,
                    promptTokens: d.promptTokens,
                    generatedTokens: d.tokens,
                    ttftMs: d.ttftMs,
                    prefillTps: pfTps,
                    overallTps: d.overallTps,
                    warmTps: d.warmTps,
                    peakTps: d.peakTps,
                    askPhysGib: d.askPhysGib,
                    peakPhysGib: d.peakPhysGib,
                    deltaRamMib: d.deltaRamMib,
                    hitRate: d.hitRate,
                    nvmePerTok: d.nvmePerTok,
                    niahHit: hitResult
                ),
                at: 0
            )
            phaseBadge = "HOÀN TẤT"
        }
    }

    private func appendDelta(_ delta: String, at index: Int, reasoning: ReasoningEffort) {
        messages[index].rawText += delta
        let parsed = ThinkStreamParser.parse(raw: messages[index].rawText, reasoningEffort: reasoning)
        let wasThinking = messages[index].isThinkingActive
        messages[index].hasThinking = parsed.hasThink
        messages[index].isThinkingActive = parsed.inThink
        messages[index].thinkingText = parsed.thinking
        messages[index].answerText = parsed.answer

        if wasThinking && !parsed.inThink {
            if let t0 = activeThinkStart {
                messages[index].thinkDurationSec = Date().timeIntervalSince(t0)
            }
        }
    }

    private func pushRamSample(phys: Double, rss: Double) {
        sampleCounter += 1
        if ramSeries.count >= 240 { ramSeries.removeFirst() }
        ramSeries.append(TelemetrySample(id: sampleCounter, value1: phys, value2: rss))
    }
}
