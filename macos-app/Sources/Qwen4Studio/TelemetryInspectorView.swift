import SwiftUI
import Charts

struct TelemetryInspectorView: View {
    @Bindable var store: AppStore

    private var L: AppLanguage { store.language }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                speedCard
                machineHealthCard
                memoryCard
                contextCard
                chartsCard
                xrayCard
                mtpAndSlabCard
            }
            .padding(14)
        }
        .background(Color(nsColor: .windowBackgroundColor))
    }

    private var speedCard: some View {
        InspectorSectionCard(title: L.t("Tốc độ Decode & Prefill", "Decode & Prefill Speed"), systemImage: "bolt.fill", tint: .cyan) {
            HStack(alignment: .firstTextBaseline) {
                Text(String(format: "%.2f", store.liveMetrics.overallTps))
                    .font(.system(size: 28, weight: .bold, design: .rounded))
                    .monospacedDigit()
                    .foregroundStyle(.primary)
                Text("tok/s")
                    .font(.caption.weight(.medium))
                    .foregroundStyle(.secondary)
                Spacer()
                Text(store.phaseBadge)
                    .font(.caption2.weight(.semibold))
                    .padding(.horizontal, 7)
                    .padding(.vertical, 3)
                    .background(Color.accentColor.opacity(0.14), in: Capsule())
                    .foregroundStyle(Color.accentColor)
            }

            Divider()

            MetricRow(label: "Warm Cache", value: String(format: "%.2f tok/s", store.liveMetrics.warmTps))
            MetricRow(label: "Peak Burst / TPOT", value: String(format: "%.1f tok/s • %.1f ms", store.liveMetrics.peakTps, store.liveTpotMs))
            MetricRow(
                label: "Prefill (TTFT)",
                value: store.liveMetrics.prefillTps > 0
                    ? String(format: "%.1f tok/s (%.0f ms)", store.liveMetrics.prefillTps, store.liveMetrics.ttftMs)
                    : "—"
            )
            MetricRow(
                label: L.t("Tokens sinh", "Generated"),
                value: "\(store.liveMetrics.generatedTokens.formatted()) tok (\(String(format: "%.2fs", store.liveMetrics.genMs / 1000.0)))"
            )
        }
    }

    private var machineHealthCard: some View {
        let sys = store.systemMetrics
        let pressure = store.memoryPressure
        let thermalCol: Color = switch sys.thermal {
        case .nominal: .green
        case .fair: .yellow
        case .serious: .orange
        case .critical: .red
        }
        let pressureCol: Color = switch pressure {
        case .normal: .green
        case .elevated: .orange
        case .high: .red
        }
        return InspectorSectionCard(title: L.t("Tình trạng Máy (macOS)", "Machine Health (macOS)"), systemImage: "desktopcomputer", tint: thermalCol) {
            HStack(alignment: .firstTextBaseline) {
                Text(String(format: "%.0f%%", sys.cpuTotalPct))
                    .font(.system(size: 22, weight: .bold, design: .rounded))
                    .monospacedDigit()
                Text("CPU")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                Spacer()
                Text(sys.thermal.label(lang: L))
                    .font(.caption2.weight(.semibold))
                    .padding(.horizontal, 7)
                    .padding(.vertical, 3)
                    .background(thermalCol.opacity(0.14), in: Capsule())
                    .foregroundStyle(thermalCol)
            }

            GeometryReader { g in
                HStack(spacing: 1) {
                    Rectangle().fill(Color.blue).frame(width: max(0, g.size.width * sys.cpuUserPct / 100.0))
                    Rectangle().fill(Color.red).frame(width: max(0, g.size.width * sys.cpuSystemPct / 100.0))
                    Rectangle().fill(Color.secondary.opacity(0.18))
                }
                .clipShape(Capsule())
            }
            .frame(height: 6)

            MetricRow(
                label: "User / Kernel",
                value: String(format: "%.0f%% / %.0f%% (Load %.2f)", sys.cpuUserPct, sys.cpuSystemPct, sys.loadAvg1m)
            )
            HStack {
                Text(L.t("Áp lực RAM", "Memory Pressure"))
                    .font(.caption)
                    .foregroundStyle(.secondary)
                Spacer()
                Text(pressure.label(lang: L))
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(pressureCol)
            }
            if sys.hasBattery {
                MetricRow(
                    label: L.t("Pin / Nguồn", "Power / Battery"),
                    value: "\(sys.batteryPct)% • \(sys.isPluggedIn ? L.t("Sạc AC", "AC Power") : L.t("Pin", "Battery"))"
                )
            }
            MetricRow(
                label: L.t("Đĩa APFS trống", "APFS Free Disk"),
                value: String(format: "%.1f GiB", sys.diskFreeGib)
            )
        }
    }

    private var memoryCard: some View {
        let st = store.status
        let swapVal = store.liveSwapGib
        let swapColor: Color = swapVal > 6 ? .red : (swapVal > 2 ? .orange : .green)
        return InspectorSectionCard(title: "Unified Memory (Mach VM)", systemImage: "memorychip", tint: .purple) {
            HStack(alignment: .firstTextBaseline) {
                Text(String(format: "%.3f", store.livePhysGib))
                    .font(.system(size: 24, weight: .bold, design: .rounded))
                    .monospacedDigit()
                Text("GiB Phys")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                Spacer()
                if let budget = st?.budgetGib {
                    Text(String(format: "Budget %.1fG", budget))
                        .font(.caption2.weight(.semibold).monospacedDigit())
                        .padding(.horizontal, 7)
                        .padding(.vertical, 3)
                        .background(Color.orange.opacity(0.14), in: Capsule())
                        .foregroundStyle(.orange)
                }
            }

            if let st {
                ArenaSplitBar(core: st.coreGib, exp: st.expGib, ctx: st.ctxGib, ple: (st.pleMib ?? 0) / 1024.0)
            }

            Divider()

            MetricRow(label: "Metal Wired", value: String(format: "%.2f GiB", store.liveMetalGib))
            MetricRow(label: "RSS / ΔRAM", value: String(format: "%.2f GiB / %+.1f MiB", store.liveRssGib, store.liveMetrics.deltaRamMib))
            MetricRow(
                label: L.t("RAM máy trống", "Host Free RAM"),
                value: String(format: "%.2f / %.0f GiB", store.liveSysAvailGib, st?.sysTotalGib ?? 18.0)
            )
            HStack {
                Text("macOS Swap")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                Spacer()
                Text(String(format: "%.2f GiB", swapVal))
                    .font(.caption.weight(.semibold).monospacedDigit())
                    .foregroundStyle(swapColor)
            }
            if let st {
                let modeLabel = (st.allResident == true)
                    ? "All-Resident (40/40L • \(st.banks ?? 1)B)"
                    : "Pinned \(st.pinnedLayers ?? 0)/40L • \(st.banks ?? 1)B"
                MetricRow(label: L.t("Phân bổ", "Layout"), value: modeLabel)
            }
        }
    }

    private var contextCard: some View {
        let st = store.status
        let maxSeq = st?.maxSeq ?? 131_072
        let hotCap = st?.kvHotCap ?? 8_192
        let ctxTok = store.liveCtxTokens
        let ratio = min(1.0, Double(ctxTok) / Double(max(1, maxSeq)))
        let coldMib = store.prefillState.isVisible ? store.prefillState.kvColdRamMib : (st?.kvColdRamMib ?? 0)
        let ssdWrite = store.prefillState.isVisible ? store.prefillState.kvSsdWriteMib : (st?.kvSsdWriteMib ?? 0)
        let evicted = store.prefillState.isVisible ? store.prefillState.kvEvicted : (st?.kvEvicted ?? 0)
        let swappedIn = store.prefillState.isVisible ? store.prefillState.kvSwappedIn : (st?.kvSwappedIn ?? 0)

        return InspectorSectionCard(title: "128K Context & KV Tier", systemImage: "cylinder.split.1x2", tint: .blue) {
            VStack(alignment: .leading, spacing: 6) {
                HStack {
                    Text("\(ctxTok.formatted()) / \(maxSeq.formatted()) tok")
                        .font(.callout.weight(.semibold).monospacedDigit())
                    Spacer()
                    Text(String(format: "%.1f%%", ratio * 100.0))
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(.secondary)
                }
                ProgressView(value: ratio)
                    .tint(.blue)
            }

            Divider()

            MetricRow(label: "Hot KV RAM Cap", value: "\(hotCap.formatted()) tok")
            MetricRow(label: "Cold Tier", value: st?.kvBackend ?? "RAM-Compressed")
            MetricRow(label: "Cold RAM / Evicted", value: String(format: "%.1f MiB • %d pg", coldMib, evicted))
            MetricRow(label: "Swap-In / SSD Write", value: String(format: "%d pg • %.2f MiB", swappedIn, ssdWrite))
            if let eps = st?.kvGateEps {
                MetricRow(label: "Error-Bounded LSE ε", value: String(format: "%.4f", eps))
            }
        }
    }

    private var chartsCard: some View {
        InspectorSectionCard(title: L.t("Biểu đồ thời gian thực", "Real-Time Charts"), systemImage: "chart.xyaxis.line", tint: .green) {
            VStack(alignment: .leading, spacing: 6) {
                Text(L.t("Tốc độ Decode (tok/s)", "Decode Speed (tok/s)"))
                    .font(.caption.weight(.medium))
                    .foregroundStyle(.secondary)
                if store.tpsSeries.isEmpty {
                    emptyChartPlaceholder(L.t("Chưa có dữ liệu bước Verify", "No verify step samples yet"))
                } else {
                    Chart(store.tpsSeries) { pt in
                        AreaMark(
                            x: .value("Step", pt.id),
                            y: .value("Instant", pt.value1)
                        )
                        .foregroundStyle(LinearGradient(colors: [.cyan.opacity(0.28), .clear], startPoint: .top, endPoint: .bottom))

                        LineMark(
                            x: .value("Step", pt.id),
                            y: .value("Instant", pt.value1)
                        )
                        .foregroundStyle(.cyan)
                        .lineStyle(StrokeStyle(lineWidth: 1.8))

                        LineMark(
                            x: .value("Step", pt.id),
                            y: .value("Avg", pt.value2)
                        )
                        .foregroundStyle(.green)
                        .lineStyle(StrokeStyle(lineWidth: 1.5, dash: [4, 3]))
                    }
                    .chartXAxis(.hidden)
                    .frame(height: 92)
                }
            }

            Divider()

            VStack(alignment: .leading, spacing: 6) {
                Text("Mach Phys Footprint (GiB)")
                    .font(.caption.weight(.medium))
                    .foregroundStyle(.secondary)
                if store.ramSeries.isEmpty {
                    emptyChartPlaceholder(L.t("Chưa có dữ liệu RAM lượt hỏi", "No RAM samples yet"))
                } else {
                    let minY = max(0, (store.ramSeries.map(\.value1).min() ?? 4.0) - 0.3)
                    let maxY = (store.ramSeries.map(\.value1).max() ?? 6.0) + 0.3
                    Chart(store.ramSeries) { pt in
                        AreaMark(
                            x: .value("Sample", pt.id),
                            y: .value("Phys GiB", pt.value1)
                        )
                        .foregroundStyle(LinearGradient(colors: [.purple.opacity(0.25), .clear], startPoint: .top, endPoint: .bottom))

                        LineMark(
                            x: .value("Sample", pt.id),
                            y: .value("Phys GiB", pt.value1)
                        )
                        .foregroundStyle(.purple)
                        .lineStyle(StrokeStyle(lineWidth: 1.8))

                        if store.askRamBaseline > 0 {
                            RuleMark(y: .value("Ask", store.askRamBaseline))
                                .foregroundStyle(.secondary.opacity(0.5))
                                .lineStyle(StrokeStyle(lineWidth: 1, dash: [4, 3]))
                        }
                    }
                    .chartYScale(domain: minY...maxY)
                    .chartXAxis(.hidden)
                    .frame(height: 86)
                }
            }
        }
    }

    private var xrayCard: some View {
        let x = store.xray
        let tot = x.totalMs
        return InspectorSectionCard(title: "X-Ray Latency (ms/pass)", systemImage: "waveform.path.ecg", tint: .orange) {
            HStack {
                Text(L.t("Tổng mỗi pass", "Total / pass"))
                    .font(.caption)
                    .foregroundStyle(.secondary)
                Spacer()
                Text(String(format: "%.2f ms", tot > 0.02 ? tot : 0.0))
                    .font(.caption.weight(.semibold).monospacedDigit())
            }

            GeometryReader { geo in
                HStack(spacing: 1) {
                    Rectangle().fill(Color.blue).frame(width: max(0, geo.size.width * x.trunkMs / tot))
                    Rectangle().fill(Color.purple).frame(width: max(0, geo.size.width * x.mtpMs / tot))
                    Rectangle().fill(Color.pink).frame(width: max(0, geo.size.width * x.nvmeMs / tot))
                    Rectangle().fill(Color.orange).frame(width: max(0, geo.size.width * x.pleMs / tot))
                    Rectangle().fill(Color.green).frame(width: max(0, geo.size.width * x.lmMs / tot))
                    Rectangle().fill(Color.cyan).frame(width: max(1, geo.size.width * x.commitMs / tot))
                }
                .clipShape(Capsule())
            }
            .frame(height: 8)

            VStack(spacing: 4) {
                XRayLegendRow(color: .blue, label: "Trunk + MoE + QSA GPU", ms: x.trunkMs)
                XRayLegendRow(color: .purple, label: "MTP Draft + BG-NVMe", ms: x.mtpMs)
                XRayLegendRow(color: .pink, label: "Sync NVMe Wait", ms: x.nvmeMs)
                XRayLegendRow(color: .orange, label: "20.5B PLE N-gram", ms: x.pleMs)
                XRayLegendRow(color: .green, label: "Stage-2 LM Head", ms: x.lmMs)
                XRayLegendRow(color: .cyan, label: "0-Copy Commit", ms: x.commitMs, decimals: 3)
            }
        }
    }

    private var mtpAndSlabCard: some View {
        InspectorSectionCard(title: "8-Node MTP & 2-Class Slab", systemImage: "point.3.connected.trianglepath.dotted", tint: .teal) {
            MetricRow(label: "Tok / Verify Pass", value: String(format: "%.2f tok/pass", store.liveMetrics.avgTokPass))
            MetricRow(label: "MTP Accept / Tree-B", value: String(format: "%.1f%% (%d)", store.liveMetrics.accPct, store.liveTreeB))
            MetricRow(label: "Fast-49K Head", value: "\(store.liveFast49k) / \(store.liveVerifyPasses)")
            Divider()
            MetricRow(label: "Expert Cache Hit", value: String(format: "%.1f%%", store.liveMetrics.hitRate))
            MetricRow(label: "GDSF Slots", value: "\(store.liveGdsfPop) / \(store.liveGdsfCap)")
            MetricRow(label: "Markov / Bypass", value: "\(store.liveMarkov) / \(store.liveBypasses)")
            MetricRow(label: "NVMe Read / tok", value: String(format: "%.2f MiB/tok", store.liveMetrics.nvmePerTok))
        }
    }

    private func emptyChartPlaceholder(_ msg: String) -> some View {
        Text(msg)
            .font(.caption2)
            .foregroundStyle(.tertiary)
            .frame(maxWidth: .infinity, minHeight: 56)
            .background(Color(nsColor: .textBackgroundColor).opacity(0.6), in: RoundedRectangle(cornerRadius: 6))
    }
}

private struct InspectorSectionCard<Content: View>: View {
    let title: String
    let systemImage: String
    let tint: Color
    @ViewBuilder let content: Content

    var body: some View {
        VStack(alignment: .leading, spacing: 9) {
            Label {
                Text(title)
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(.secondary)
            } icon: {
                Image(systemName: systemImage)
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(tint)
            }

            content
        }
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color(nsColor: .controlBackgroundColor))
        .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 10, style: .continuous)
                .strokeBorder(Color(nsColor: .separatorColor).opacity(0.65), lineWidth: 0.75)
        )
    }
}

private struct MetricRow: View {
    let label: String
    let value: String

    var body: some View {
        HStack {
            Text(label)
                .font(.caption)
                .foregroundStyle(.secondary)
            Spacer()
            Text(value)
                .font(.caption.weight(.medium).monospacedDigit())
                .foregroundStyle(.primary)
                .lineLimit(1)
        }
    }
}

private struct XRayLegendRow: View {
    let color: Color
    let label: String
    let ms: Double
    var decimals: Int = 2

    var body: some View {
        HStack(spacing: 6) {
            Circle().fill(color).frame(width: 6, height: 6)
            Text(label)
                .font(.caption2)
                .foregroundStyle(.secondary)
            Spacer()
            Text(String(format: "%.\(decimals)f ms", ms))
                .font(.caption2.weight(.medium).monospacedDigit())
        }
    }
}

private struct ArenaSplitBar: View {
    let core: Double
    let exp: Double
    let ctx: Double
    let ple: Double

    var body: some View {
        let total = max(0.01, core + exp + ctx + ple)
        VStack(alignment: .leading, spacing: 5) {
            GeometryReader { geo in
                HStack(spacing: 1.5) {
                    Rectangle().fill(Color.blue).frame(width: geo.size.width * core / total)
                    Rectangle().fill(Color.purple).frame(width: geo.size.width * exp / total)
                    Rectangle().fill(Color.teal).frame(width: geo.size.width * ctx / total)
                    Rectangle().fill(Color.orange).frame(width: max(2, geo.size.width * ple / total))
                }
                .clipShape(Capsule())
            }
            .frame(height: 6)

            Text(String(format: "Core %.2f • Exp %.2f • Ctx %.2f • PLE %.2f GiB", core, exp, ctx, ple))
                .font(.system(size: 10.5).monospacedDigit())
                .foregroundStyle(.secondary)
        }
    }
}
