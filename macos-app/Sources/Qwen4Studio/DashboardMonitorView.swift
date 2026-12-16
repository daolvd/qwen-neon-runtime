import SwiftUI
import Charts

struct DashboardMonitorView: View {
    @Bindable var store: AppStore

    private var L: AppLanguage { store.language }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                headerRow
                heroKpiGrid
                chartsGrid
                diagnosticsGrid
            }
            .padding(20)
        }
        .background(Color(nsColor: .windowBackgroundColor))
    }

    private var headerRow: some View {
        HStack(alignment: .center) {
            VStack(alignment: .leading, spacing: 3) {
                Text(L.t("Giám sát LLM & Tình trạng Máy", "LLM Telemetry & Machine Health"))
                    .font(.title2.weight(.semibold))
                Text(
                    L.t(
                        "Theo dõi trực tiếp Decode tok/s, Prefill tok/s, bộ nhớ Unified Memory, KV 128K và cảm biến phần cứng macOS.",
                        "Real-time tracking of Decode tok/s, Prefill tok/s, Unified Memory arenas, 128K KV tier, and native macOS hardware health."
                    )
                )
                .font(.subheadline)
                .foregroundStyle(.secondary)
            }
            Spacer()
            HStack(spacing: 8) {
                Text(store.phaseBadge)
                    .font(.caption.weight(.semibold))
                    .padding(.horizontal, 10)
                    .padding(.vertical, 5)
                    .background(Color.accentColor.opacity(0.14), in: Capsule())
                    .foregroundStyle(Color.accentColor)

                Button {
                    Task { await store.refreshStatusOnce() }
                } label: {
                    Label(L.t("Làm mới", "Refresh"), systemImage: "arrow.clockwise")
                }
                .controlSize(.small)
            }
        }
    }

    private var heroKpiGrid: some View {
        let sys = store.systemMetrics
        let st = store.status
        let pressure = store.memoryPressure

        return LazyVGrid(
            columns: [GridItem(.adaptive(minimum: 220), spacing: 12)],
            spacing: 12
        ) {
            // 1. Decode Speed
            DashboardHeroCard(
                title: L.t("Tốc độ Decode", "Decode Speed"),
                icon: "bolt.fill",
                tint: .cyan,
                value: String(format: "%.2f", store.liveMetrics.overallTps),
                unit: "tok/s",
                badge: store.liveMetrics.generatedTokens > 0 ? "\(store.liveMetrics.generatedTokens) tok" : "IDLE"
            ) {
                DashKV(L.t("Warm Cache", "Warm Cache"), String(format: "%.2f tok/s", store.liveMetrics.warmTps), .green)
                DashKV(L.t("Peak Burst", "Peak Burst"), String(format: "%.2f tok/s", store.liveMetrics.peakTps))
                DashKV("TPOT", String(format: "%.1f ms/tok", store.liveTpotMs))
            }

            // 2. Prefill Speed
            DashboardHeroCard(
                title: L.t("Tốc độ Prefill", "Prefill Speed"),
                icon: "gauge.with.needle.fill",
                tint: .blue,
                value: store.liveMetrics.prefillTps > 0 ? String(format: "%.1f", store.liveMetrics.prefillTps) : "0.0",
                unit: "tok/s",
                badge: store.prefillMode.label.uppercased()
            ) {
                DashKV("TTFT", store.liveMetrics.ttftMs > 0 ? String(format: "%.0f ms", store.liveMetrics.ttftMs) : "—")
                DashKV(L.t("Prompt gần nhất", "Last Prompt"), "\(store.liveMetrics.promptTokens.formatted()) tok")
                DashKV(
                    L.t("Context hiện tại", "Active Context"),
                    "\(store.liveCtxTokens.formatted()) / \((st?.maxSeq ?? 131_072) / 1024)K"
                )
            }

            // 3. LLM Memory
            DashboardHeroCard(
                title: L.t("Bộ nhớ LLM (Metal)", "LLM Unified Memory"),
                icon: "memorychip.fill",
                tint: .purple,
                value: String(format: "%.2f", store.livePhysGib),
                unit: "GiB",
                badge: st?.budgetGib != nil ? String(format: "Cap %.1fG", st?.budgetGib ?? 0) : "MACH VM"
            ) {
                DashKV("Metal Wired", String(format: "%.2f GiB", store.liveMetalGib))
                DashKV(
                    L.t("Expert Cache Hit", "Expert Cache Hit"),
                    String(format: "%.1f%% (%d/%d)", store.liveMetrics.hitRate, store.liveGdsfPop, store.liveGdsfCap),
                    .green
                )
                DashKV(L.t("RAM trống máy", "Host Free RAM"), String(format: "%.2f / %.0f GiB", store.liveSysAvailGib, sys.hostTotalRamGib))
            }

            // 4. Machine Health
            DashboardHeroCard(
                title: L.t("Tình trạng Máy", "Machine Health"),
                icon: "desktopcomputer",
                tint: thermalColor(sys.thermal),
                value: String(format: "%.0f", sys.cpuTotalPct),
                unit: "% CPU",
                badge: sys.thermal.label(lang: L)
            ) {
                DashKV(
                    L.t("Áp lực RAM", "Memory Pressure"),
                    pressure.label(lang: L),
                    pressureColor(pressure)
                )
                DashKV(
                    "macOS Swap",
                    String(format: "%.2f GiB", store.liveSwapGib),
                    store.liveSwapGib > 6 ? .red : (store.liveSwapGib > 2 ? .orange : .green)
                )
                DashKV(
                    L.t("Nguồn / Pin", "Power / Battery"),
                    sys.hasBattery
                        ? "\(sys.batteryPct)% • \(sys.isPluggedIn ? L.t("Cắm sạc", "AC Power") : L.t("Dùng pin", "Battery"))"
                        : L.t("Nguồn điện AC", "AC Power")
                )
            }
        }
    }

    private var chartsGrid: some View {
        LazyVGrid(columns: [GridItem(.flexible(), spacing: 12), GridItem(.flexible(), spacing: 12)], spacing: 12) {
            DashPanel(title: L.t("Biểu đồ Decode (tok/s)", "Live Decode Throughput (tok/s)"), icon: "chart.xyaxis.line", tint: .cyan) {
                if store.tpsSeries.isEmpty {
                    emptyPlot(L.t("Gửi câu hỏi ở tab Trò chuyện để ghi đồ thị Decode", "Send a prompt in Chat to stream live Decode throughput"))
                } else {
                    Chart(store.tpsSeries) { pt in
                        AreaMark(x: .value("Step", pt.id), y: .value("Instant", pt.value1))
                            .foregroundStyle(LinearGradient(colors: [.cyan.opacity(0.28), .clear], startPoint: .top, endPoint: .bottom))
                        LineMark(x: .value("Step", pt.id), y: .value("Instant", pt.value1))
                            .foregroundStyle(.cyan)
                            .lineStyle(StrokeStyle(lineWidth: 2))
                        LineMark(x: .value("Step", pt.id), y: .value("Average", pt.value2))
                            .foregroundStyle(.green)
                            .lineStyle(StrokeStyle(lineWidth: 1.6, dash: [4, 3]))
                    }
                    .chartXAxis(.hidden)
                    .frame(height: 145)
                }
            }

            DashPanel(title: L.t("Biểu đồ CPU Máy (%) & RAM Tiến Trình (GiB)", "Host CPU Load (%) & Engine RAM (GiB)"), icon: "cpu", tint: .orange) {
                if store.cpuSeries.isEmpty {
                    emptyPlot(L.t("Đang thu thập mẫu cảm biến phần cứng...", "Collecting live hardware samples..."))
                } else {
                    Chart(store.cpuSeries) { pt in
                        AreaMark(x: .value("T", pt.id), y: .value("CPU %", pt.value1))
                            .foregroundStyle(LinearGradient(colors: [.orange.opacity(0.25), .clear], startPoint: .top, endPoint: .bottom))
                        LineMark(x: .value("T", pt.id), y: .value("CPU %", pt.value1))
                            .foregroundStyle(.orange)
                            .lineStyle(StrokeStyle(lineWidth: 2))
                        LineMark(x: .value("T", pt.id), y: .value("Sys %", pt.value2))
                            .foregroundStyle(.red.opacity(0.75))
                            .lineStyle(StrokeStyle(lineWidth: 1.3, dash: [3, 3]))
                    }
                    .chartYScale(domain: 0...100)
                    .chartXAxis(.hidden)
                    .frame(height: 145)
                }
            }
        }
    }

    private var diagnosticsGrid: some View {
        let st = store.status
        let sys = store.systemMetrics

        return LazyVGrid(columns: [GridItem(.flexible(), spacing: 12), GridItem(.flexible(), spacing: 12)], spacing: 12) {
            // Left: Full LLM Parameters & Engine Metrics
            DashPanel(title: L.t("Thông số LLM & Động cơ suy luận", "LLM Parameters & Engine Metrics"), icon: "slider.horizontal.3", tint: .purple) {
                VStack(spacing: 7) {
                    DashKV(L.t("Mô hình", "Model"), "Qwen4-35B-A3B-IQ3_XXS + 20.5B PLE")
                    DashKV("GPU / Backend", "\(st?.device ?? "Apple Silicon") • Metal 3.1")
                    DashKV("Speculative Drafter", st?.drafter ?? "Native blk.40 8-Node MTP Tree")
                    DashKV("Reasoning / Prefill", "\(store.reasoningEffort.label.uppercased()) • \(store.prefillMode.label.uppercased())")
                    DashKV("Top-K / Temp / Rep", "Top-\(store.topK) • T=\(String(format: "%.2f", store.temperature)) • Rep=\(String(format: "%.2f", store.repPenalty))")
                    Divider()
                    DashKV(L.t("MTP Tok / Pass", "MTP Tok / Pass"), String(format: "%.2f tok/pass (Accept %.1f%%)", store.liveMetrics.avgTokPass, store.liveMetrics.accPct))
                    DashKV(L.t("Fast-49K Head / Tree-B", "Fast-49K Head / Tree-B"), "\(store.liveFast49k)/\(store.liveVerifyPasses) • Tree-B: \(store.liveTreeB)")
                    DashKV(L.t("2-Class Slab GDSF", "2-Class Slab GDSF"), "\(store.liveGdsfPop) / \(store.liveGdsfCap) (\(st?.banks ?? 1) bank)")
                    DashKV(L.t("Pinned Layers", "Pinned Layers"), (st?.allResident == true) ? "40/40 (All-Resident)" : "\(st?.pinnedLayers ?? 0)/40L")
                    DashKV(L.t("NVMe Read / tok", "NVMe Read / tok"), String(format: "%.2f MiB/tok (Total %.1f GiB)", store.liveMetrics.nvmePerTok, (st?.nvmeTotalMib ?? 0) / 1024.0))
                    Divider()
                    DashKV(L.t("Hot KV RAM → Max", "Hot KV RAM → Max"), "\((st?.kvHotCap ?? 8192).formatted()) → \((st?.maxSeq ?? 131_072).formatted()) tok")
                    DashKV(L.t("Cold Tier KV", "Cold Tier KV"), st?.kvBackend ?? "RAM-Compressed (0B SSD Write)")
                    DashKV(L.t("Cold RAM / Evicted / SwapIn", "Cold RAM / Evicted / SwapIn"), String(format: "%.1f MiB • %d / %d pg", st?.kvColdRamMib ?? 0, st?.kvEvicted ?? 0, st?.kvSwappedIn ?? 0))
                    DashKV("Error-Bounded LSE ε", String(format: "%.4f (Skips %d / Trig %d)", st?.kvGateEps ?? 0, st?.kvLseSkips ?? 0, st?.kvLseTriggers ?? 0))
                }
            }

            // Right: Machine Health & X-Ray Latency
            VStack(spacing: 12) {
                DashPanel(title: L.t("Tình trạng phần cứng macOS", "macOS Hardware Health"), icon: "waveform.path.ecg.rectangle", tint: .green) {
                    VStack(spacing: 8) {
                        // CPU Breakdown bar
                        VStack(alignment: .leading, spacing: 4) {
                            HStack {
                                Text(L.t("CPU Hệ thống (User / Kernel / Idle)", "Host CPU (User / Kernel / Idle)"))
                                    .font(.caption)
                                    .foregroundStyle(.secondary)
                                Spacer()
                                Text(String(format: "U %.0f%% • K %.0f%% • Idle %.0f%%", sys.cpuUserPct, sys.cpuSystemPct, sys.cpuIdlePct))
                                    .font(.caption.monospacedDigit())
                            }
                            GeometryReader { g in
                                HStack(spacing: 1) {
                                    Rectangle().fill(Color.blue).frame(width: max(0, g.size.width * sys.cpuUserPct / 100.0))
                                    Rectangle().fill(Color.red).frame(width: max(0, g.size.width * sys.cpuSystemPct / 100.0))
                                    Rectangle().fill(Color.secondary.opacity(0.18))
                                }
                                .clipShape(Capsule())
                            }
                            .frame(height: 7)
                        }

                        Divider()

                        DashKV(
                            L.t("Kiến trúc CPU", "CPU Topology"),
                            sys.perfCores > 0
                                ? "\(sys.perfCores) P-Cores + \(sys.effCores) E-Cores (\(sys.logicalCores) logical)"
                                : "\(sys.logicalCores) cores"
                        )
                        DashKV(
                            L.t("Tải hệ thống (1/5/15m)", "Load Average (1/5/15m)"),
                            String(format: "%.2f • %.2f • %.2f", sys.loadAvg1m, sys.loadAvg5m, sys.loadAvg15m)
                        )
                        DashKV(
                            L.t("Nhiệt độ / Thermal", "Thermal State"),
                            sys.thermal.label(lang: L),
                            thermalColor(sys.thermal)
                        )
                        DashKV(
                            L.t("Chế độ nguồn thấp", "Low Power Mode"),
                            sys.lowPowerMode ? L.t("Đang bật (giảm hiệu năng)", "Enabled (throttled)") : L.t("Tắt (Hiệu năng tối đa)", "Off (Full Performance)"),
                            sys.lowPowerMode ? .orange : .green
                        )
                        DashKV(
                            L.t("Wired / Compressor / Swap", "Wired / Compressor / Swap"),
                            String(format: "%.2f / %.2f / %.2f GiB", st?.wiredGib ?? 0, st?.compressorGib ?? 0, store.liveSwapGib)
                        )
                        DashKV(
                            L.t("Ổ đĩa APFS còn trống", "APFS Volume Free"),
                            String(format: "%.1f / %.0f GiB", sys.diskFreeGib, sys.diskTotalGib)
                        )
                        DashKV("macOS", sys.osVersionString)
                    }
                }

                DashPanel(title: L.t("Phân rã độ trễ X-Ray (ms/pass)", "X-Ray Per-Pass Latency (ms/pass)"), icon: "timer", tint: .orange) {
                    let x = store.xray
                    let tot = x.totalMs
                    VStack(spacing: 6) {
                        GeometryReader { g in
                            HStack(spacing: 1) {
                                Rectangle().fill(Color.blue).frame(width: max(0, g.size.width * x.trunkMs / tot))
                                Rectangle().fill(Color.purple).frame(width: max(0, g.size.width * x.mtpMs / tot))
                                Rectangle().fill(Color.pink).frame(width: max(0, g.size.width * x.nvmeMs / tot))
                                Rectangle().fill(Color.orange).frame(width: max(0, g.size.width * x.pleMs / tot))
                                Rectangle().fill(Color.green).frame(width: max(0, g.size.width * x.lmMs / tot))
                                Rectangle().fill(Color.cyan).frame(width: max(1, g.size.width * x.commitMs / tot))
                            }
                            .clipShape(Capsule())
                        }
                        .frame(height: 8)

                        HStack {
                            DashDotStat(color: .blue, label: "Trunk+MoE", val: String(format: "%.1fms", x.trunkMs))
                            DashDotStat(color: .purple, label: "MTP+BG", val: String(format: "%.1fms", x.mtpMs))
                            DashDotStat(color: .pink, label: "NVMe", val: String(format: "%.1fms", x.nvmeMs))
                            DashDotStat(color: .orange, label: "PLE", val: String(format: "%.1fms", x.pleMs))
                            DashDotStat(color: .green, label: "LM", val: String(format: "%.1fms", x.lmMs))
                        }
                    }
                }
            }
        }
    }

    private func emptyPlot(_ msg: String) -> some View {
        Text(msg)
            .font(.caption)
            .foregroundStyle(.tertiary)
            .frame(maxWidth: .infinity, minHeight: 145)
            .background(Color(nsColor: .textBackgroundColor).opacity(0.6), in: RoundedRectangle(cornerRadius: 8))
    }

    private func thermalColor(_ t: ThermalLevel) -> Color {
        switch t {
        case .nominal: return .green
        case .fair: return .yellow
        case .serious: return .orange
        case .critical: return .red
        }
    }

    private func pressureColor(_ p: MemoryPressureLevel) -> Color {
        switch p {
        case .normal: return .green
        case .elevated: return .orange
        case .high: return .red
        }
    }
}

private struct DashboardHeroCard<Content: View>: View {
    let title: String
    let icon: String
    let tint: Color
    let value: String
    let unit: String
    let badge: String
    @ViewBuilder let content: Content

    var body: some View {
        VStack(alignment: .leading, spacing: 9) {
            HStack {
                Label {
                    Text(title)
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(.secondary)
                } icon: {
                    Image(systemName: icon)
                        .foregroundStyle(tint)
                }
                Spacer()
                Text(badge)
                    .font(.system(size: 10, weight: .semibold))
                    .padding(.horizontal, 6)
                    .padding(.vertical, 2)
                    .background(tint.opacity(0.14), in: Capsule())
                    .foregroundStyle(tint)
                    .lineLimit(1)
            }

            HStack(alignment: .firstTextBaseline, spacing: 4) {
                Text(value)
                    .font(.system(size: 28, weight: .bold, design: .rounded))
                    .monospacedDigit()
                Text(unit)
                    .font(.caption.weight(.medium))
                    .foregroundStyle(.secondary)
            }

            Divider()

            VStack(spacing: 4) {
                content
            }
        }
        .padding(13)
        .background(Color(nsColor: .controlBackgroundColor))
        .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 12, style: .continuous)
                .strokeBorder(Color(nsColor: .separatorColor).opacity(0.65), lineWidth: 0.75)
        )
    }
}

private struct DashPanel<Content: View>: View {
    let title: String
    let icon: String
    let tint: Color
    @ViewBuilder let content: Content

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Label {
                Text(title)
                    .font(.subheadline.weight(.semibold))
            } icon: {
                Image(systemName: icon)
                    .foregroundStyle(tint)
            }

            content
        }
        .padding(14)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color(nsColor: .controlBackgroundColor))
        .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 12, style: .continuous)
                .strokeBorder(Color(nsColor: .separatorColor).opacity(0.65), lineWidth: 0.75)
        )
    }
}

private struct DashKV: View {
    let label: String
    let value: String
    let color: Color?

    init(_ label: String, _ value: String, _ color: Color? = nil) {
        self.label = label
        self.value = value
        self.color = color
    }

    var body: some View {
        HStack {
            Text(label)
                .font(.caption)
                .foregroundStyle(.secondary)
                .lineLimit(1)
            Spacer()
            Text(value)
                .font(.caption.weight(.medium).monospacedDigit())
                .foregroundStyle(color ?? .primary)
                .lineLimit(1)
        }
    }
}

private struct DashDotStat: View {
    let color: Color
    let label: String
    let val: String

    var body: some View {
        HStack(spacing: 4) {
            Circle().fill(color).frame(width: 6, height: 6)
            Text(label).font(.caption2).foregroundStyle(.secondary)
            Text(val).font(.caption2.weight(.semibold).monospacedDigit())
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}
