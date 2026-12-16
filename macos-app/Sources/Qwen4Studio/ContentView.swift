import SwiftUI
import AppKit
import UniformTypeIdentifiers

enum SidebarDestination: String, CaseIterable, Identifiable {
    case chat
    case monitor
    case contextLab
    case history

    var id: String { rawValue }

    func title(lang: AppLanguage) -> String {
        switch self {
        case .chat: return lang.t("Trò chuyện", "Chat")
        case .monitor: return lang.t("Giám sát LLM & Máy", "LLM & System Monitor")
        case .contextLab: return lang.t("128K Context Lab", "128K Context Lab")
        case .history: return lang.t("Lịch sử đo", "Run History")
        }
    }

    var systemImage: String {
        switch self {
        case .chat: return "bubble.left.and.bubble.right"
        case .monitor: return "gauge.with.dots.needle.67percent"
        case .contextLab: return "cylinder.split.1x2"
        case .history: return "clock.arrow.trianglehead.counterclockwise.rotate.90"
        }
    }
}

struct ContentView: View {
    @Bindable var store: AppStore
    @State private var selection: SidebarDestination? = .chat
    @State private var showConnectionPopover = false
    @State private var isDropTargeted = false

    private var L: AppLanguage { store.language }

    var body: some View {
        NavigationSplitView {
            sidebarView
                .navigationSplitViewColumnWidth(min: 225, ideal: 252, max: 300)
        } detail: {
            Group {
                switch selection ?? .chat {
                case .chat:
                    ChatDetailView(
                        store: store,
                        isDropTargeted: $isDropTargeted,
                        onOpenMonitor: { selection = .monitor }
                    )
                case .monitor:
                    DashboardMonitorView(store: store)
                case .contextLab:
                    ContextLabView(store: store, onLaunchTest: {
                        selection = .chat
                        store.runNiahTest()
                    })
                case .history:
                    HistoryTableView(store: store)
                }
            }
            .frame(minWidth: 540, maxWidth: .infinity, maxHeight: .infinity)
            .inspector(isPresented: $store.showInspector) {
                TelemetryInspectorView(store: store)
                    .inspectorColumnWidth(min: 285, ideal: 325, max: 395)
            }
        }
        .navigationTitle("Qwen4 Studio")
        .navigationSubtitle(windowSubtitle)
        .toolbar {
            ToolbarItemGroup(placement: .principal) {
                Picker("Reasoning", selection: $store.reasoningEffort) {
                    ForEach(ReasoningEffort.allCases) { effort in
                        Text(effort.label).tag(effort)
                    }
                }
                .pickerStyle(.segmented)
                .frame(width: 168)
                .help(L.t("Chế độ suy luận <think>: Off / Low / High", "Reasoning mode <think>: Off / Low / High"))

                Menu {
                    ForEach(PrefillModeOption.allCases) { mode in
                        Button {
                            store.prefillMode = mode
                        } label: {
                            HStack {
                                Text("Prefill: \(mode.label)")
                                if store.prefillMode == mode {
                                    Image(systemName: "checkmark")
                                }
                            }
                        }
                    }
                    Divider()
                    Menu("Verify Top-K: \(store.topK)") {
                        ForEach([3, 4, 6, 8], id: \.self) { k in
                            Button {
                                store.topK = k
                            } label: {
                                HStack {
                                    Text("Top-\(k)" + (k == 6 ? L.t(" (Mặc định)", " (Default)") : ""))
                                    if store.topK == k { Image(systemName: "checkmark") }
                                }
                            }
                        }
                    }
                    Toggle("8-Node MTP Tree", isOn: $store.speculative)
                    Toggle(L.t("Giữ Context đa lượt", "Keep Multi-Turn Context"), isOn: $store.keepContext)
                    Toggle(L.t("Hiện thanh HUD trực tiếp", "Show Live HUD Strip"), isOn: $store.showLiveHudStrip)
                } label: {
                    Label(store.prefillMode.label, systemImage: "slider.horizontal.3")
                }
                .help(L.t("Chế độ Prefill & tham số LLM", "Prefill mode & LLM parameters"))
            }

            ToolbarItemGroup(placement: .primaryAction) {
                Menu {
                    ForEach(AppLanguage.allCases) { lang in
                        Button {
                            store.language = lang
                        } label: {
                            HStack {
                                Text("\(lang.displayName) (\(lang.shortCode))")
                                if store.language == lang {
                                    Image(systemName: "checkmark")
                                }
                            }
                        }
                    }
                } label: {
                    Label(store.language.shortCode, systemImage: "globe")
                        .font(.caption.weight(.semibold))
                }
                .help(L.t("Chuyển ngôn ngữ Tiếng Việt / English", "Switch language Vietnamese / English"))

                Button {
                    showConnectionPopover.toggle()
                } label: {
                    HStack(spacing: 6) {
                        Circle()
                            .fill(connectionDotColor)
                            .frame(width: 7, height: 7)
                        Text(connectionPillText)
                            .font(.caption.monospacedDigit())
                    }
                }
                .popover(isPresented: $showConnectionPopover, arrowEdge: .bottom) {
                    ConnectionPopoverView(store: store)
                }
                .help(L.t("Trạng thái kết nối backend qwen4-neon (không dừng Web UI)", "Backend qwen4-neon connection status (Web UI stays running)"))

                Button {
                    store.showRawMessages.toggle()
                } label: {
                    Image(systemName: store.showRawMessages ? "doc.plaintext.fill" : "doc.richtext")
                }
                .help(
                    store.showRawMessages
                        ? L.t("Chuyển về hiển thị Markdown", "Switch to Markdown rendering")
                        : L.t("Xem văn bản Raw (<think> gốc)", "Show raw text (including <think>)")
                )

                Button {
                    store.resetContext()
                } label: {
                    Image(systemName: "trash")
                }
                .disabled(store.isGenerating)
                .help(L.t("Xoá KV/GDN Context về 0 token (⌘K)", "Reset KV/GDN Context to 0 tokens (⌘K)"))

                Button {
                    withAnimation(.spring(response: 0.3, dampingFraction: 1.0)) {
                        store.showInspector.toggle()
                    }
                } label: {
                    Image(systemName: "sidebar.right")
                }
                .help(L.t("Ẩn/hiện bảng Telemetry & RAM (⌥⌘I)", "Toggle Telemetry & RAM Inspector (⌥⌘I)"))
            }
        }
        .onDrop(of: [.fileURL], isTargeted: $isDropTargeted) { providers in
            guard let item = providers.first else { return false }
            _ = item.loadObject(ofClass: URL.self) { url, _ in
                guard let url else { return }
                Task { @MainActor in
                    selection = .chat
                    store.attachFile(from: url)
                }
            }
            return true
        }
    }

    private var windowSubtitle: String {
        guard let st = store.status else {
            return store.connectionHealth.label(lang: L)
        }
        return "\(st.device) • Metal \(String(format: "%.2f", st.metalGib)) GiB • CPU \(Int(store.systemMetrics.cpuTotalPct))% • Ctx \(store.liveCtxTokens.formatted())/\((st.maxSeq / 1024))K"
    }

    private var connectionDotColor: Color {
        switch store.connectionHealth {
        case .connected: return .green
        case .connecting: return .orange
        case .busyExternal: return .yellow
        case .offline: return .red
        }
    }

    private var connectionPillText: String {
        switch store.connectionHealth {
        case .connected:
            return String(format: "%.2f GiB", store.livePhysGib)
        case .connecting:
            return L.t("Đang nối...", "Connecting...")
        case .busyExternal:
            return L.t("Web đang chạy", "Web Active")
        case .offline:
            return "Offline"
        }
    }

    private var sidebarView: some View {
        List(selection: $selection) {
            Section(L.t("Không gian làm việc", "Workspace")) {
                ForEach(SidebarDestination.allCases) { item in
                    Label {
                        HStack {
                            Text(item.title(lang: L))
                            Spacer()
                            if item == .history && !store.history.isEmpty {
                                Text("\(store.history.count)")
                                    .font(.caption2.monospacedDigit())
                                    .padding(.horizontal, 6)
                                    .padding(.vertical, 1)
                                    .background(Color.secondary.opacity(0.18), in: Capsule())
                            } else if item == .monitor {
                                Text("\(Int(store.systemMetrics.cpuTotalPct))%")
                                    .font(.caption2.monospacedDigit())
                                    .foregroundStyle(.secondary)
                            }
                        }
                    } icon: {
                        Image(systemName: item.systemImage)
                    }
                    .tag(item)
                }
            }

            Section(L.t("Mẫu câu hỏi nhanh", "Quick Presets")) {
                ForEach(PromptPreset.presets(for: L)) { preset in
                    Button {
                        selection = .chat
                        store.applyPreset(preset)
                    } label: {
                        Label(preset.title, systemImage: preset.icon)
                            .lineLimit(1)
                    }
                    .buttonStyle(.plain)
                }
            }

            Section(L.t("Nhanh • Máy & Engine", "Live • Machine & Engine")) {
                LabeledContent("Decode") {
                    Text(String(format: "%.1f tok/s", store.liveMetrics.overallTps))
                        .monospacedDigit()
                        .foregroundStyle(.cyan)
                }
                LabeledContent("Prefill") {
                    Text(store.liveMetrics.prefillTps > 0 ? String(format: "%.0f tok/s", store.liveMetrics.prefillTps) : "—")
                        .monospacedDigit()
                        .foregroundStyle(.blue)
                }
                if let st = store.status {
                    LabeledContent("Metal Wired") {
                        Text(String(format: "%.2f GiB", st.metalGib))
                            .monospacedDigit()
                            .foregroundStyle(.secondary)
                    }
                    LabeledContent("Cold Tier") {
                        Text(st.kvZeroWrite == true ? "0B SSD" : "SSD Slab")
                            .foregroundStyle(st.kvZeroWrite == true ? .green : .orange)
                    }
                }
                LabeledContent("Thermal") {
                    Text(store.systemMetrics.thermal.label(lang: L))
                        .font(.caption2)
                        .foregroundStyle(store.systemMetrics.thermal == .nominal ? .green : .orange)
                        .lineLimit(1)
                }
                Button {
                    store.openWebUIInBrowser()
                } label: {
                    Label(L.t("Mở song song Web UI", "Open Web UI Alongside"), systemImage: "safari")
                }
                .buttonStyle(.plain)
                .foregroundStyle(Color.accentColor)
            }
        }
        .listStyle(.sidebar)
    }
}

private struct LiveHudStrip: View {
    @Bindable var store: AppStore
    let onTapMonitor: () -> Void

    private var L: AppLanguage { store.language }

    var body: some View {
        let sys = store.systemMetrics
        let thermalCol: Color = switch sys.thermal {
        case .nominal: .green
        case .fair: .yellow
        case .serious: .orange
        case .critical: .red
        }
        let swapCol: Color = store.liveSwapGib > 6 ? .red : (store.liveSwapGib > 2 ? .orange : .green)

        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 10) {
                hudChip(
                    icon: "bolt.fill",
                    tint: .cyan,
                    label: "Decode",
                    value: String(format: "%.1f tok/s", store.liveMetrics.overallTps)
                )
                hudChip(
                    icon: "gauge.with.needle.fill",
                    tint: .blue,
                    label: "Prefill",
                    value: store.liveMetrics.prefillTps > 0
                        ? String(format: "%.0f tok/s", store.liveMetrics.prefillTps)
                        : (store.isGenerating && !store.prefillState.isCompleted
                            ? String(format: "%.1fs...", store.prefillState.elapsedS)
                            : "—")
                )
                hudChip(
                    icon: "brain.head.profile",
                    tint: .purple,
                    label: "LLM",
                    value: "Top-\(store.topK) • \(store.reasoningEffort.label) • \(store.prefillMode.label)"
                )
                hudChip(
                    icon: "memorychip",
                    tint: .indigo,
                    label: "RAM",
                    value: String(format: "%.2fG (Swap %.1fG)", store.liveMetalGib, store.liveSwapGib),
                    valueColor: swapCol
                )
                hudChip(
                    icon: "cpu",
                    tint: .orange,
                    label: "CPU",
                    value: String(format: "%.0f%%", sys.cpuTotalPct)
                )
                hudChip(
                    icon: "thermometer.medium",
                    tint: thermalCol,
                    label: L.t("Nhiệt", "Thermal"),
                    value: sys.thermal.label(lang: L),
                    valueColor: thermalCol
                )
            }
            .padding(.horizontal, 16)
            .padding(.vertical, 7)
        }
        .background(.bar)
        .contentShape(Rectangle())
        .onTapGesture(perform: onTapMonitor)
        .help(L.t("Bấm để mở màn hình Giám sát LLM & Máy đầy đủ", "Click to open full LLM & System Monitor dashboard"))
    }

    private func hudChip(
        icon: String,
        tint: Color,
        label: String,
        value: String,
        valueColor: Color = .primary
    ) -> some View {
        HStack(spacing: 5) {
            Image(systemName: icon)
                .font(.system(size: 10.5, weight: .semibold))
                .foregroundStyle(tint)
            Text(label)
                .font(.caption2)
                .foregroundStyle(.secondary)
            Text(value)
                .font(.caption2.weight(.semibold).monospacedDigit())
                .foregroundStyle(valueColor)
        }
        .padding(.horizontal, 8)
        .padding(.vertical, 4)
        .background(Color(nsColor: .controlBackgroundColor), in: Capsule())
        .overlay(
            Capsule().strokeBorder(Color(nsColor: .separatorColor).opacity(0.6), lineWidth: 0.5)
        )
    }
}

private struct ConnectionPopoverView: View {
    @Bindable var store: AppStore
    private var L: AppLanguage { store.language }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Label(L.t("Kết nối Backend", "Backend Connection"), systemImage: "network")
                    .font(.headline)
                Spacer()
                Text(store.connectionHealth.label(lang: L))
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(.secondary)
            }

            VStack(alignment: .leading, spacing: 4) {
                Text(L.t("Server URL (chạy chung với Web UI)", "Server URL (shared with Web UI)"))
                    .font(.caption)
                    .foregroundStyle(.secondary)
                TextField("http://127.0.0.1:7860", text: $store.serverURL)
                    .textFieldStyle(.roundedBorder)
                    .font(.system(.callout, design: .monospaced))
            }

            if let st = store.status {
                Divider()
                VStack(alignment: .leading, spacing: 4) {
                    Text("\(st.device) • \(st.drafter ?? "Native MTP")")
                        .font(.caption.weight(.medium))
                    Text(String(format: "Phys %.2f GiB • Budget %.1f GiB • Swap %.2f GiB", st.physGib, st.budgetGib ?? 0, st.swapGib ?? 0))
                        .font(.caption2.monospacedDigit())
                        .foregroundStyle(.secondary)
                }
            }

            HStack {
                Button(L.t("Kiểm tra lại", "Reconnect")) {
                    Task { await store.refreshStatusOnce() }
                }
                Spacer()
                Button {
                    store.openWebUIInBrowser()
                } label: {
                    Label(L.t("Mở Web UI", "Open Web UI"), systemImage: "arrow.up.right.square")
                }
                .buttonStyle(.borderedProminent)
            }
        }
        .padding(14)
        .frame(width: 320)
    }
}

private struct ChatDetailView: View {
    @Bindable var store: AppStore
    @Binding var isDropTargeted: Bool
    let onOpenMonitor: () -> Void

    private var L: AppLanguage { store.language }

    var body: some View {
        VStack(spacing: 0) {
            if store.showLiveHudStrip {
                LiveHudStrip(store: store, onTapMonitor: onOpenMonitor)
                Divider()
            }

            if store.prefillState.isVisible {
                PrefillProgressBanner(state: store.prefillState, isGenerating: store.isGenerating, lang: L) {
                    store.stopGeneration()
                }
                .padding(.horizontal, 16)
                .padding(.top, 12)
                .transition(.move(edge: .top).combined(with: .opacity))
            }

            if store.messages.isEmpty {
                emptyWelcomeView
            } else {
                ScrollViewReader { proxy in
                    ScrollView {
                        LazyVStack(alignment: .leading, spacing: 14) {
                            ForEach(store.messages) { msg in
                                ChatMessageRow(message: msg, showRaw: store.showRawMessages, lang: L)
                                    .id(msg.id)
                            }
                            Color.clear
                                .frame(height: 1)
                                .id("bottom-anchor")
                        }
                        .padding(.horizontal, 20)
                        .padding(.vertical, 16)
                    }
                    .onChange(of: store.messages.count) {
                        withAnimation(.spring(response: 0.3, dampingFraction: 1.0)) {
                            proxy.scrollTo("bottom-anchor", anchor: .bottom)
                        }
                    }
                    .onChange(of: store.messages.last?.rawText.count ?? 0) {
                        proxy.scrollTo("bottom-anchor", anchor: .bottom)
                    }
                    .onChange(of: store.prefillState.isCompleted) {
                        proxy.scrollTo("bottom-anchor", anchor: .bottom)
                    }
                }
            }

            Divider()
            ComposerBarView(store: store)
        }
        .background(Color(nsColor: .windowBackgroundColor))
        .overlay {
            if isDropTargeted {
                RoundedRectangle(cornerRadius: 14, style: .continuous)
                    .strokeBorder(Color.accentColor, style: StrokeStyle(lineWidth: 2.5, dash: [8, 5]))
                    .background(Color.accentColor.opacity(0.08), in: RoundedRectangle(cornerRadius: 14, style: .continuous))
                    .overlay {
                        VStack(spacing: 8) {
                            Image(systemName: "doc.badge.plus")
                                .font(.system(size: 36))
                                .foregroundStyle(Color.accentColor)
                            Text(L.t("Thả file văn bản / mã nguồn vào đây (tối đa 128K token)", "Drop text / source file here (up to 128K tokens)"))
                                .font(.headline)
                        }
                    }
                    .padding(12)
            }
        }
    }

    private var emptyWelcomeView: some View {
        ScrollView {
            VStack(spacing: 22) {
                Spacer(minLength: 28)
                VStack(spacing: 10) {
                    Image(systemName: "cpu.fill")
                        .font(.system(size: 42))
                        .foregroundStyle(
                            LinearGradient(colors: [.accentColor, .purple], startPoint: .topLeading, endPoint: .bottomTrailing)
                        )
                    Text("Qwen4-35B-A3B Studio")
                        .font(.largeTitle.weight(.semibold))
                    Text("Apple Silicon Metal 3.1 • Reasoning <think> • 128K Context • 8-Node MTP Tree")
                        .font(.subheadline)
                        .foregroundStyle(.secondary)
                        .multilineTextAlignment(.center)
                }

                LazyVGrid(columns: [GridItem(.flexible(), spacing: 12), GridItem(.flexible(), spacing: 12)], spacing: 12) {
                    ForEach(PromptPreset.presets(for: L)) { preset in
                        Button {
                            store.applyPreset(preset)
                        } label: {
                            VStack(alignment: .leading, spacing: 6) {
                                HStack {
                                    Image(systemName: preset.icon)
                                        .foregroundStyle(Color.accentColor)
                                    Text(preset.title)
                                        .font(.subheadline.weight(.semibold))
                                        .foregroundStyle(.primary)
                                    Spacer()
                                    Text(preset.suggestedReasoning.label.uppercased())
                                        .font(.system(size: 9.5, weight: .semibold))
                                        .padding(.horizontal, 6)
                                        .padding(.vertical, 2)
                                        .background(Color.purple.opacity(0.14), in: Capsule())
                                        .foregroundStyle(.purple)
                                }
                                Text(preset.prompt)
                                    .font(.caption)
                                    .foregroundStyle(.secondary)
                                    .lineLimit(2)
                                    .multilineTextAlignment(.leading)
                            }
                            .padding(12)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .background(Color(nsColor: .controlBackgroundColor))
                            .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
                            .overlay(
                                RoundedRectangle(cornerRadius: 10, style: .continuous)
                                    .strokeBorder(Color(nsColor: .separatorColor).opacity(0.7), lineWidth: 0.75)
                            )
                        }
                        .buttonStyle(.plain)
                    }
                }
                .frame(maxWidth: 640)

                Text(
                    L.t(
                        "Mẹo: Kéo thả file .txt/.md/.rs/.py trực tiếp vào cửa sổ để test context tới 128K token, hoặc mở tab \"Giám sát LLM & Máy\" bên trái.",
                        "Tip: Drag & drop .txt/.md/.rs/.py files into this window to test up to 128K context, or open \"LLM & System Monitor\" in the sidebar."
                    )
                )
                .font(.caption)
                .foregroundStyle(.tertiary)
                .multilineTextAlignment(.center)
                .frame(maxWidth: 540)
                Spacer()
            }
            .padding(24)
            .frame(maxWidth: .infinity)
        }
    }
}

private struct PrefillProgressBanner: View {
    let state: LivePrefillState
    let isGenerating: Bool
    let lang: AppLanguage
    let onStop: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 7) {
            HStack {
                Label {
                    if state.isCompleted {
                        Text(
                            lang.t(
                                "Prefill xong: \(state.totalTokens.formatted()) tok • \(String(format: "%.1f", state.prefillTps)) tok/s (\(formatSec(state.elapsedS)))",
                                "Prefill done: \(state.totalTokens.formatted()) tok • \(String(format: "%.1f", state.prefillTps)) tok/s (\(formatSec(state.elapsedS)))"
                            )
                        )
                        .font(.caption.weight(.semibold).monospacedDigit())
                    } else if state.pct > 0.1 {
                        Text("Prefill: \(state.doneTokens.formatted()) / \(state.totalTokens.formatted()) tok (\(String(format: "%.1f%%", state.pct)))")
                            .font(.caption.weight(.semibold).monospacedDigit())
                    } else if state.totalTokens > 0 {
                        Text(
                            lang.t(
                                "Đang Prefill \(state.totalTokens.formatted()) tok trên Metal GPU...",
                                "Prefilling \(state.totalTokens.formatted()) tokens on Metal GPU..."
                            )
                        )
                        .font(.caption.weight(.semibold).monospacedDigit())
                    } else if !state.serverAccepted && state.elapsedS > 2.0 {
                        Text(
                            lang.t(
                                "Đang chờ hàng đợi (Web UI / tab khác đang chạy trên GPU)...",
                                "Waiting in queue (Web UI / another client is currently using GPU)..."
                            )
                        )
                        .font(.caption.weight(.semibold))
                    } else {
                        Text(lang.t("Đang gửi prompt & khởi tạo Prefill...", "Sending prompt & starting Prefill..."))
                            .font(.caption.weight(.semibold))
                    }
                } icon: {
                    Image(systemName: state.isCompleted ? "checkmark.circle.fill" : "bolt.horizontal.fill")
                        .foregroundStyle(state.isCompleted ? .green : .cyan)
                }

                Spacer()

                if state.isCompleted {
                    Text("TTFT \(String(format: "%.0f ms", state.elapsedS * 1000.0))")
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(.secondary)
                } else if state.pct > 0.1 {
                    Text("\(String(format: "%.1f", state.prefillTps)) tok/s • \(lang.t("Đã chạy", "Elapsed")) \(formatSec(state.elapsedS)) • ETA ~\(formatSec(state.etaS))")
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(.secondary)
                } else {
                    Text("\(lang.t("Đã chạy", "Elapsed")) \(formatSec(state.elapsedS))")
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(.secondary)
                }

                if isGenerating && !state.isCompleted {
                    Button(lang.t("Dừng", "Stop"), role: .destructive, action: onStop)
                        .buttonStyle(.bordered)
                        .controlSize(.mini)
                }
            }

            if !state.isCompleted {
                if state.pct > 0.1 {
                    ProgressView(value: min(100.0, max(0.0, state.pct)), total: 100.0)
                        .tint(.accentColor)
                } else {
                    ProgressView()
                        .progressViewStyle(.linear)
                        .tint(.accentColor)
                }
            }

            HStack(spacing: 14) {
                Text("Mode: \(state.prefillMode.uppercased())")
                Text("Hot KV: \(state.kvHotCap.formatted())")
                Text("Cold RAM: \(String(format: "%.1f MiB", state.kvColdRamMib))")
                Text("Evicted: \(state.kvEvicted.formatted()) pg")
                Text("Swap-In: \(state.kvSwappedIn.formatted()) pg")
                Text("SSD W/R: \(String(format: "%.1f/%.1f MiB", state.kvSsdWriteMib, state.kvSsdReadMib))")
            }
            .font(.system(size: 10.5).monospacedDigit())
            .foregroundStyle(.secondary)
            .lineLimit(1)
        }
        .padding(11)
        .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 10, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 10, style: .continuous)
                .strokeBorder(Color.accentColor.opacity(0.35), lineWidth: 0.75)
        )
    }

    private func formatSec(_ s: Double) -> String {
        guard s.isFinite, s > 0 else { return "0s" }
        if s < 60 { return String(format: "%.1fs", s) }
        let m = Int(s) / 60
        let r = Int(s) % 60
        return String(format: "%dm %02ds", m, r)
    }
}

private struct ComposerBarView: View {
    @Bindable var store: AppStore
    private var L: AppLanguage { store.language }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            if let name = store.attachedFileName {
                HStack(spacing: 8) {
                    Image(systemName: "doc.text.fill")
                        .foregroundStyle(Color.accentColor)
                    Text("\(name) (\(String(format: "%.1f", Double(store.attachedFileBytes) / 1024.0)) KB)")
                        .font(.caption.weight(.medium).monospacedDigit())
                    Spacer()
                    Button {
                        store.clearAttachment()
                    } label: {
                        Image(systemName: "xmark.circle.fill")
                            .foregroundStyle(.secondary)
                    }
                    .buttonStyle(.plain)
                }
                .padding(.horizontal, 10)
                .padding(.vertical, 6)
                .background(Color.accentColor.opacity(0.1), in: RoundedRectangle(cornerRadius: 8))
            }

            HStack(alignment: .bottom, spacing: 8) {
                Button {
                    pickFile()
                } label: {
                    Image(systemName: "paperclip")
                        .font(.system(size: 15, weight: .medium))
                        .frame(width: 28, height: 28)
                }
                .buttonStyle(.borderless)
                .disabled(store.isGenerating)
                .help(L.t("Đính kèm file văn bản / mã nguồn ≤ 128K token (⌘O)", "Attach text / source file ≤ 128K tokens (⌘O)"))

                MacComposerTextView(
                    text: $store.promptText,
                    placeholder: L.t(
                        "Nhập câu hỏi cho Qwen4-35B-A3B... (Return gửi • Shift+Return xuống dòng)",
                        "Ask Qwen4-35B-A3B... (Return to send • Shift+Return for newline)"
                    ),
                    onSubmit: { store.sendPrompt() }
                )
                .frame(minHeight: 36, maxHeight: 130)

                if store.isGenerating {
                    Button {
                        store.stopGeneration()
                    } label: {
                        Image(systemName: "stop.circle.fill")
                            .font(.system(size: 24))
                            .foregroundStyle(.red)
                    }
                    .buttonStyle(.plain)
                    .help(L.t("Dừng sinh token / Prefill (⌘.)", "Stop generation / Prefill (⌘.)"))
                } else {
                    Button {
                        store.sendPrompt()
                    } label: {
                        Image(systemName: "arrow.up.circle.fill")
                            .font(.system(size: 24))
                            .foregroundStyle(canSend ? Color.accentColor : Color.secondary.opacity(0.4))
                    }
                    .buttonStyle(.plain)
                    .disabled(!canSend)
                    .help(L.t("Gửi câu hỏi (Return)", "Send prompt (Return)"))
                }
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 8)
            .background(Color(nsColor: .textBackgroundColor))
            .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 12, style: .continuous)
                    .strokeBorder(Color(nsColor: .separatorColor), lineWidth: 1)
            )
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 12)
        .background(.bar)
    }

    private var canSend: Bool {
        !store.promptText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || store.attachedFileContent != nil
    }

    private func pickFile() {
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = false
        panel.title = L.t("Chọn file văn bản / mã nguồn (≤ 128K token)", "Choose text / source file (≤ 128K tokens)")
        if panel.runModal() == .OK, let url = panel.url {
            store.attachFile(from: url)
        }
    }
}

/// Native macOS NSTextView composer: Return sends, Shift+Return inserts newline, respects Vietnamese IME composition!
struct MacComposerTextView: NSViewRepresentable {
    @Binding var text: String
    let placeholder: String
    let onSubmit: () -> Void

    func makeCoordinator() -> Coordinator {
        Coordinator(self)
    }

    func makeNSView(context: Context) -> NSScrollView {
        let scrollView = NSScrollView()
        scrollView.hasVerticalScroller = true
        scrollView.autohidesScrollers = true
        scrollView.drawsBackground = false
        scrollView.borderType = .noBorder

        let textView = SubmittingTextView()
        textView.delegate = context.coordinator
        textView.onSubmit = onSubmit
        textView.isRichText = false
        textView.isAutomaticQuoteSubstitutionEnabled = false
        textView.isAutomaticDashSubstitutionEnabled = false
        textView.allowsUndo = true
        textView.drawsBackground = false
        textView.font = NSFont.systemFont(ofSize: 13.5)
        textView.textColor = NSColor.labelColor
        textView.insertionPointColor = NSColor.controlAccentColor
        textView.textContainerInset = NSSize(width: 2, height: 6)
        textView.isVerticallyResizable = true
        textView.isHorizontallyResizable = false
        textView.autoresizingMask = [.width]
        textView.textContainer?.widthTracksTextView = true
        textView.placeholderText = placeholder

        scrollView.documentView = textView
        return scrollView
    }

    func updateNSView(_ scrollView: NSScrollView, context: Context) {
        guard let textView = scrollView.documentView as? SubmittingTextView else { return }
        textView.onSubmit = onSubmit
        if textView.placeholderText != placeholder {
            textView.placeholderText = placeholder
            textView.needsDisplay = true
        }
        if textView.string != text && !textView.hasMarkedText() {
            textView.string = text
            textView.needsDisplay = true
        }
    }

    final class Coordinator: NSObject, NSTextViewDelegate {
        var parent: MacComposerTextView
        init(_ parent: MacComposerTextView) { self.parent = parent }

        func textDidChange(_ notification: Notification) {
            guard let tv = notification.object as? NSTextView else { return }
            parent.text = tv.string
            tv.needsDisplay = true
        }
    }
}

final class SubmittingTextView: NSTextView {
    var onSubmit: (() -> Void)?
    var placeholderText: String = ""

    override func keyDown(with event: NSEvent) {
        let isReturn = event.keyCode == 36 || event.keyCode == 76
        if isReturn && !hasMarkedText() {
            let flags = event.modifierFlags.intersection(.deviceIndependentFlagsMask)
            if flags.contains(.shift) || flags.contains(.option) {
                super.keyDown(with: event)
                return
            }
            onSubmit?()
            return
        }
        super.keyDown(with: event)
    }

    override func draw(_ dirtyRect: NSRect) {
        super.draw(dirtyRect)
        if string.isEmpty && !placeholderText.isEmpty {
            let attrs: [NSAttributedString.Key: Any] = [
                .font: font ?? NSFont.systemFont(ofSize: 13.5),
                .foregroundColor: NSColor.placeholderTextColor
            ]
            placeholderText.draw(in: NSRect(x: 7, y: 6, width: bounds.width - 14, height: bounds.height - 12), withAttributes: attrs)
        }
    }
}

private struct ContextLabView: View {
    @Bindable var store: AppStore
    let onLaunchTest: () -> Void
    private var L: AppLanguage { store.language }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                VStack(alignment: .leading, spacing: 4) {
                    Text("128K Context & NIAH Stress Lab")
                        .font(.title2.weight(.semibold))
                    Text(
                        L.t(
                            "Kiểm tra độ chính xác truy xuất kim trong đống cỏ khô (Needle-in-a-Haystack) tới 130,048 token với Hot KV RAM + Cold RAM-Compressed (0B SSD Write) / KV-SSD Paging.",
                            "Verify Needle-in-a-Haystack retrieval accuracy up to 130,048 tokens using Hot KV RAM + Cold RAM-Compressed (0B SSD Write) / KV-SSD Paging."
                        )
                    )
                    .font(.subheadline)
                    .foregroundStyle(.secondary)
                }

                Form {
                    Section(L.t("Cấu hình bài test NIAH", "NIAH Test Configuration")) {
                        Picker(L.t("Độ dài Context chính xác", "Exact Context Length"), selection: $store.niahLength) {
                            ForEach(NiahLengthOption.allCases) { opt in
                                Text(opt.label).tag(opt)
                            }
                        }

                        Picker(L.t("Vị trí chôn mật mã (Depth)", "Needle Placement (Depth)"), selection: $store.niahDepthPct) {
                            Text(L.t("Đầu tài liệu (15%)", "Early (15%)")).tag(15)
                            Text(L.t("Giữa tài liệu (50%)", "Middle (50%)")).tag(50)
                            Text(L.t("Cuối tài liệu (85%)", "Deep (85%)")).tag(85)
                        }
                        .pickerStyle(.segmented)

                        TextField(L.t("Mật mã bí mật (Needle Key)", "Secret Needle Key"), text: $store.niahKey)
                            .font(.system(.body, design: .monospaced))

                        Picker(L.t("Chế độ Prefill", "Prefill Mode"), selection: $store.prefillMode) {
                            ForEach(PrefillModeOption.allCases) { m in
                                Text(m.label).tag(m)
                            }
                        }
                        .pickerStyle(.segmented)

                        Picker("Reasoning (<think>)", selection: $store.reasoningEffort) {
                            ForEach(ReasoningEffort.allCases) { r in
                                Text("\(r.label) — \(r.description(lang: L))").tag(r)
                            }
                        }
                    }

                    Section(L.t("Trạng thái bộ nhớ Context hiện tại", "Active Context Memory Tier")) {
                        let st = store.status
                        LabeledContent("Hot KV RAM Cap", value: "\((st?.kvHotCap ?? 8192).formatted()) tokens")
                        LabeledContent("Logical Max Sequence", value: "\((st?.maxSeq ?? 131_072).formatted()) tokens (128K)")
                        LabeledContent("Cold Tier Backend", value: st?.kvBackend ?? "RAM-Compressed (0B SSD Write)")
                        LabeledContent("Error-Bounded LSE ε", value: String(format: "%.4f", st?.kvGateEps ?? 0.0))
                        LabeledContent(L.t("Context đang lưu", "Active Context"), value: "\(store.liveCtxTokens.formatted()) tokens")
                    }
                }
                .formStyle(.grouped)

                HStack {
                    Button {
                        onLaunchTest()
                    } label: {
                        Label(
                            L.t("Chạy Test NIAH \(store.niahLength.shortLabel) ngay", "Run NIAH \(store.niahLength.shortLabel) Test"),
                            systemImage: "play.fill"
                        )
                        .frame(minWidth: 210)
                    }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.large)
                    .disabled(store.isGenerating)

                    Button(L.t("Xoá Context về 0", "Reset Context to 0")) {
                        store.resetContext()
                    }
                    .controlSize(.large)
                    .disabled(store.isGenerating)
                }
            }
            .padding(24)
            .frame(maxWidth: 740, alignment: .leading)
        }
        .background(Color(nsColor: .windowBackgroundColor))
    }
}

private struct HistoryTableView: View {
    @Bindable var store: AppStore
    private var L: AppLanguage { store.language }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack {
                VStack(alignment: .leading, spacing: 2) {
                    Text(L.t("Lịch sử đo hiệu năng & RAM", "Performance & RAM Run History"))
                        .font(.title3.weight(.semibold))
                    Text(L.t("\(store.history.count) lượt đã hoàn tất trong phiên này", "\(store.history.count) completed runs in this session"))
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                Spacer()
                if !store.history.isEmpty {
                    Button(L.t("Xoá lịch sử", "Clear History"), role: .destructive) {
                        store.history.removeAll()
                    }
                    .controlSize(.small)
                }
            }
            .padding(16)

            Divider()

            if store.history.isEmpty {
                ContentUnavailableView(
                    L.t("Chưa có lượt đo nào", "No Runs Recorded Yet"),
                    systemImage: "chart.bar.doc.horizontal",
                    description: Text(
                        L.t(
                            "Gửi câu hỏi ở tab Trò chuyện hoặc chạy 128K Context Lab để ghi lại số liệu Prefill, Decode và RAM.",
                            "Send a prompt in Chat or run the 128K Context Lab to record Prefill, Decode, and RAM metrics."
                        )
                    )
                )
            } else {
                Table(store.history) {
                    TableColumn("#") { row in
                        Text("#\(row.index)").monospacedDigit()
                    }
                    .width(34)

                    TableColumn("Mode") { row in
                        Text(row.reasoning.label.uppercased())
                            .font(.caption2.weight(.semibold))
                            .padding(.horizontal, 6)
                            .padding(.vertical, 2)
                            .background((row.reasoning == .off ? Color.secondary : Color.purple).opacity(0.15), in: Capsule())
                            .foregroundStyle(row.reasoning == .off ? Color.secondary : Color.purple)
                    }
                    .width(58)

                    TableColumn(L.t("Câu hỏi / Bài test", "Prompt / Test")) { row in
                        HStack(spacing: 6) {
                            if let hit = row.niahHit {
                                Image(systemName: hit ? "checkmark.seal.fill" : "xmark.octagon.fill")
                                    .foregroundStyle(hit ? .green : .red)
                            }
                            Text(row.title).lineLimit(1)
                        }
                    }

                    TableColumn("Prefill") { row in
                        Text(String(format: "%.1f tok/s", row.prefillTps))
                            .monospacedDigit()
                            .foregroundStyle(.cyan)
                    }
                    .width(88)

                    TableColumn("Decode") { row in
                        Text(String(format: "%.2f tok/s", row.overallTps))
                            .fontWeight(.semibold)
                            .monospacedDigit()
                    }
                    .width(88)

                    TableColumn("Tokens") { row in
                        Text("\(row.promptTokens) → \(row.generatedTokens)")
                            .monospacedDigit()
                            .foregroundStyle(.secondary)
                    }
                    .width(96)

                    TableColumn("Peak RAM") { row in
                        Text(String(format: "%.2f GiB", row.peakPhysGib))
                            .monospacedDigit()
                    }
                    .width(76)

                    TableColumn("Hit %") { row in
                        Text(String(format: "%.1f%%", row.hitRate))
                            .monospacedDigit()
                            .foregroundStyle(.green)
                    }
                    .width(58)
                }
            }
        }
        .background(Color(nsColor: .windowBackgroundColor))
    }
}

struct SettingsView: View {
    @Bindable var store: AppStore
    private var L: AppLanguage { store.language }

    var body: some View {
        Form {
            Section(L.t("Ngôn ngữ & Giao diện", "Language & Appearance")) {
                Picker(L.t("Ngôn ngữ giao diện", "Interface Language"), selection: $store.language) {
                    ForEach(AppLanguage.allCases) { lang in
                        Text("\(lang.displayName) (\(lang.shortCode))").tag(lang)
                    }
                }
                .pickerStyle(.segmented)

                Toggle(L.t("Hiện thanh HUD thông số phía trên khung Chat", "Show Live Telemetry HUD Strip above Chat"), isOn: $store.showLiveHudStrip)
            }

            Section(L.t("Kết nối Engine (không dừng Web UI)", "Engine Connection (Web UI stays running)")) {
                TextField("Server URL", text: $store.serverURL)
                    .font(.system(.body, design: .monospaced))
                Text(
                    L.t(
                        "Mặc định kết nối trực tiếp tới qwen4-neon ui đang chạy tại http://127.0.0.1:7860 — dùng chung Metal GPU arena, không nhân đôi RAM.",
                        "Connects directly to the running qwen4-neon ui backend at http://127.0.0.1:7860 — shares the Metal GPU arena with zero extra model RAM."
                    )
                )
                .font(.caption)
                .foregroundStyle(.secondary)
            }

            Section(L.t("Tham số sinh token (Sampling & Tree)", "Generation Parameters (Sampling & Tree)")) {
                Picker("Verify Top-K Experts", selection: $store.topK) {
                    Text(L.t("Top-3 (Siêu nhanh)", "Top-3 (Fastest)")).tag(3)
                    Text(L.t("Top-4 (Nhanh ε-KL)", "Top-4 (Fast ε-KL)")).tag(4)
                    Text(L.t("Top-6 (Mặc định cân bằng)", "Top-6 (Balanced Default)")).tag(6)
                    Text("Top-8 (Exact Full)").tag(8)
                }

                Toggle("8-Node MTP Speculative Tree", isOn: $store.speculative)
                Toggle(L.t("Giữ Context hội thoại đa lượt", "Keep Multi-Turn Context"), isOn: $store.keepContext)
                Toggle(L.t("Sinh trọn vẹn đến EOS (Full)", "Generate Full Until EOS"), isOn: $store.fullEOS)

                if !store.fullEOS {
                    Stepper("Max Tokens: \(store.maxTokens)", value: $store.maxTokens, in: 32...131072, step: 128)
                }

                HStack {
                    Text("Temperature")
                    Slider(value: $store.temperature, in: 0.0...1.5, step: 0.05)
                    Text(String(format: "%.2f", store.temperature))
                        .monospacedDigit()
                        .frame(width: 40, alignment: .trailing)
                }

                HStack {
                    Text("Repetition Penalty")
                    Slider(value: $store.repPenalty, in: 1.0...1.5, step: 0.02)
                    Text(String(format: "%.2f", store.repPenalty))
                        .monospacedDigit()
                        .frame(width: 40, alignment: .trailing)
                }
            }
        }
        .formStyle(.grouped)
        .frame(width: 480, height: 470)
    }
}
