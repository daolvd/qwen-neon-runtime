import SwiftUI
import AppKit

enum MarkdownSegment: Identifiable {
    case prose(id: Int, text: String)
    case code(id: Int, language: String, code: String)

    var id: Int {
        switch self {
        case .prose(let id, _): return id
        case .code(let id, _, _): return id
        }
    }
}

enum MarkdownSegmenter {
    static func split(_ input: String) -> [MarkdownSegment] {
        guard !input.isEmpty else { return [] }
        var segments: [MarkdownSegment] = []
        let lines = input.split(separator: "\n", omittingEmptySubsequences: false)
        var proseLines: [Substring] = []
        var codeLines: [Substring] = []
        var inCode = false
        var currentLang = ""
        var nextId = 0

        func flushProse() {
            guard !proseLines.isEmpty else { return }
            let joined = proseLines.joined(separator: "\n")
            if !joined.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                segments.append(.prose(id: nextId, text: joined))
                nextId += 1
            }
            proseLines.removeAll(keepingCapacity: true)
        }

        func flushCode() {
            let joined = codeLines.joined(separator: "\n")
            segments.append(.code(id: nextId, language: currentLang.isEmpty ? "code" : currentLang, code: joined))
            nextId += 1
            codeLines.removeAll(keepingCapacity: true)
            currentLang = ""
        }

        for line in lines {
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            if trimmed.hasPrefix("```") {
                if !inCode {
                    flushProse()
                    inCode = true
                    currentLang = String(trimmed.dropFirst(3)).trimmingCharacters(in: .whitespaces)
                } else {
                    flushCode()
                    inCode = false
                }
            } else if inCode {
                codeLines.append(line)
            } else {
                proseLines.append(line)
            }
        }

        if inCode {
            flushCode()
        } else {
            flushProse()
        }
        return segments
    }
}

struct MarkdownContentView: View {
    let text: String
    let isRaw: Bool
    let lang: AppLanguage

    var body: some View {
        if isRaw {
            Text(text)
                .font(.system(.callout, design: .monospaced))
                .textSelection(.enabled)
                .frame(maxWidth: .infinity, alignment: .leading)
        } else {
            let segments = MarkdownSegmenter.split(text)
            VStack(alignment: .leading, spacing: 10) {
                ForEach(segments) { seg in
                    switch seg {
                    case .prose(_, let prose):
                        ProseBlockView(markdown: prose)
                    case .code(_, let codeLang, let code):
                        CodeBlockCard(language: codeLang, code: code, appLang: lang)
                    }
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
    }
}

private struct ProseBlockView: View {
    let markdown: String

    var body: some View {
        let blocks = markdown.components(separatedBy: "\n\n")
        VStack(alignment: .leading, spacing: 8) {
            ForEach(Array(blocks.enumerated()), id: \.offset) { _, block in
                let trimmed = block.trimmingCharacters(in: .whitespacesAndNewlines)
                if !trimmed.isEmpty {
                    renderBlock(trimmed)
                }
            }
        }
    }

    @ViewBuilder
    private func renderBlock(_ block: String) -> some View {
        if block.hasPrefix("### ") {
            inlineText(String(block.dropFirst(4)))
                .font(.headline)
                .padding(.top, 2)
        } else if block.hasPrefix("## ") {
            inlineText(String(block.dropFirst(3)))
                .font(.title3.weight(.semibold))
                .padding(.top, 4)
        } else if block.hasPrefix("# ") {
            inlineText(String(block.dropFirst(2)))
                .font(.title2.weight(.bold))
                .padding(.top, 4)
        } else if block.hasPrefix("> ") {
            HStack(spacing: 10) {
                RoundedRectangle(cornerRadius: 2)
                    .fill(Color.accentColor.opacity(0.75))
                    .frame(width: 3)
                inlineText(String(block.dropFirst(2)))
                    .foregroundStyle(.secondary)
            }
            .padding(.vertical, 2)
        } else {
            inlineText(block)
                .font(.body)
                .lineSpacing(4)
        }
    }

    private func inlineText(_ str: String) -> Text {
        if let attr = try? AttributedString(
            markdown: str,
            options: .init(interpretedSyntax: .inlineOnlyPreservingWhitespace)
        ) {
            return Text(attr)
        }
        return Text(str)
    }
}

private struct CodeBlockCard: View {
    let language: String
    let code: String
    let appLang: AppLanguage
    @State private var copied = false

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack {
                Text(language.uppercased())
                    .font(.system(size: 10.5, weight: .semibold, design: .monospaced))
                    .foregroundStyle(.secondary)
                Spacer()
                Button {
                    NSPasteboard.general.clearContents()
                    NSPasteboard.general.setString(code, forType: .string)
                    withAnimation(.spring(response: 0.25, dampingFraction: 1.0)) {
                        copied = true
                    }
                    Task {
                        try? await Task.sleep(for: .seconds(1.4))
                        withAnimation(.spring(response: 0.25, dampingFraction: 1.0)) {
                            copied = false
                        }
                    }
                } label: {
                    Label(
                        copied ? appLang.t("Đã chép", "Copied") : appLang.t("Sao chép", "Copy"),
                        systemImage: copied ? "checkmark" : "doc.on.doc"
                    )
                    .font(.caption2.weight(.medium))
                }
                .buttonStyle(.borderless)
                .foregroundStyle(copied ? .green : .secondary)
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 7)
            .background(Color(nsColor: .quaternaryLabelColor).opacity(0.22))

            Divider()

            ScrollView(.horizontal, showsIndicators: true) {
                Text(code)
                    .font(.system(size: 12.5, design: .monospaced))
                    .textSelection(.enabled)
                    .padding(12)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
        .background(Color(nsColor: .textBackgroundColor))
        .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 8, style: .continuous)
                .strokeBorder(Color(nsColor: .separatorColor), lineWidth: 1)
        )
    }
}

struct ThinkingDisclosureView: View {
    let reasoningEffort: ReasoningEffort
    let text: String
    let isActive: Bool
    let durationSec: Double?
    let lang: AppLanguage

    @State private var isExpanded: Bool = true

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            Button {
                withAnimation(.spring(response: 0.32, dampingFraction: 1.0)) {
                    isExpanded.toggle()
                }
            } label: {
                HStack(spacing: 7) {
                    Image(systemName: "brain.head.profile")
                        .font(.system(size: 12.5, weight: .semibold))
                        .foregroundStyle(.purple)
                        .symbolEffect(.pulse, isActive: isActive)

                    if isActive {
                        Text(lang.t("Đang suy luận (\(reasoningEffort.label))...", "Thinking (\(reasoningEffort.label))..."))
                            .font(.subheadline.weight(.medium))
                            .foregroundStyle(.primary)
                        ProgressView()
                            .controlSize(.mini)
                    } else if let sec = durationSec {
                        Text(lang.t("Đã suy luận (\(reasoningEffort.label)) • \(String(format: "%.2f", sec))s", "Thought (\(reasoningEffort.label)) • \(String(format: "%.2f", sec))s"))
                            .font(.subheadline.weight(.medium))
                            .foregroundStyle(.primary)
                            .monospacedDigit()
                    } else {
                        Text(lang.t("Quá trình suy luận (\(reasoningEffort.label))", "Reasoning (\(reasoningEffort.label))"))
                            .font(.subheadline.weight(.medium))
                            .foregroundStyle(.primary)
                    }

                    Spacer()

                    Text("\(text.count.formatted()) \(lang.t("ký tự", "chars"))")
                        .font(.caption2.monospacedDigit())
                        .foregroundStyle(.secondary)

                    Image(systemName: "chevron.right")
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(.secondary)
                        .rotationEffect(.degrees(isExpanded ? 90 : 0))
                }
                .contentShape(Rectangle())
                .padding(.horizontal, 12)
                .padding(.vertical, 8)
            }
            .buttonStyle(.plain)

            if isExpanded {
                Divider()
                    .padding(.horizontal, 10)
                ScrollView {
                    Text(text.isEmpty ? "..." : text)
                        .font(.system(size: 12.5, design: .monospaced))
                        .foregroundStyle(.secondary)
                        .lineSpacing(3.5)
                        .textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(.horizontal, 12)
                        .padding(.vertical, 9)
                }
                .frame(maxHeight: 240)
            }
        }
        .background(Color.purple.opacity(0.06))
        .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 10, style: .continuous)
                .strokeBorder(Color.purple.opacity(isActive ? 0.45 : 0.22), lineWidth: 1)
        )
    }
}

struct ChatMessageRow: View {
    let message: ChatMessage
    let showRaw: Bool
    let lang: AppLanguage
    @State private var isHovering = false
    @State private var copied = false

    var body: some View {
        switch message.role {
        case .systemNotice:
            HStack(spacing: 8) {
                Image(systemName: "info.circle.fill")
                    .foregroundStyle(.secondary)
                Text(message.answerText)
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 7)
            .background(Color(nsColor: .controlBackgroundColor), in: Capsule())
            .frame(maxWidth: .infinity, alignment: .center)

        case .user:
            VStack(alignment: .trailing, spacing: 6) {
                if let attach = message.attachmentLabel {
                    Label(attach, systemImage: "paperclip")
                        .font(.caption.weight(.medium))
                        .foregroundStyle(.secondary)
                        .padding(.horizontal, 10)
                        .padding(.vertical, 4)
                        .background(.ultraThinMaterial, in: Capsule())
                }
                Group {
                    if message.answerText.count > 480 {
                        ScrollView {
                            Text(message.answerText)
                                .font(.body)
                                .textSelection(.enabled)
                                .frame(maxWidth: .infinity, alignment: .leading)
                        }
                        .frame(maxHeight: 210)
                    } else {
                        Text(message.answerText)
                            .font(.body)
                            .textSelection(.enabled)
                    }
                }
                .padding(.horizontal, 14)
                .padding(.vertical, 10)
                .background(Color.accentColor.opacity(0.14))
                .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: 14, style: .continuous)
                        .strokeBorder(Color.accentColor.opacity(0.28), lineWidth: 0.75)
                )
                .frame(maxWidth: 640, alignment: .trailing)
            }
            .frame(maxWidth: .infinity, alignment: .trailing)

        case .assistant:
            VStack(alignment: .leading, spacing: 10) {
                HStack(spacing: 8) {
                    Image(systemName: "cpu.fill")
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(Color.accentColor)
                    Text("Qwen4-35B-A3B")
                        .font(.subheadline.weight(.semibold))
                    if message.reasoningEffort != .off {
                        Text(message.reasoningEffort.label.uppercased())
                            .font(.system(size: 10, weight: .semibold))
                            .padding(.horizontal, 6)
                            .padding(.vertical, 2)
                            .background(Color.purple.opacity(0.15), in: Capsule())
                            .foregroundStyle(.purple)
                    }
                    if message.isStreaming {
                        ProgressView()
                            .controlSize(.mini)
                    }
                    Spacer()
                    if isHovering || copied {
                        Button {
                            let content = showRaw ? message.rawText : (message.answerText.isEmpty ? message.rawText : message.answerText)
                            NSPasteboard.general.clearContents()
                            NSPasteboard.general.setString(content, forType: .string)
                            withAnimation(.spring(response: 0.25, dampingFraction: 1.0)) {
                                copied = true
                            }
                            Task {
                                try? await Task.sleep(for: .seconds(1.4))
                                withAnimation(.spring(response: 0.25, dampingFraction: 1.0)) {
                                    copied = false
                                }
                            }
                        } label: {
                            Label(
                                copied ? lang.t("Đã chép", "Copied") : lang.t("Sao chép", "Copy"),
                                systemImage: copied ? "checkmark" : "doc.on.doc"
                            )
                            .font(.caption)
                        }
                        .buttonStyle(.borderless)
                        .foregroundStyle(copied ? .green : .secondary)
                    }
                }

                if let verdict = message.niahVerdict {
                    HStack(spacing: 8) {
                        Image(systemName: verdict.isHit ? "checkmark.seal.fill" : "xmark.octagon.fill")
                            .foregroundStyle(verdict.isHit ? .green : .red)
                        Text(
                            verdict.isHit
                                ? lang.t(
                                    "NIAH EXACT HIT — Tìm lại chính xác \"\(verdict.expectedKey)\" tại token #\(verdict.needlePos.formatted()) / \(verdict.totalPromptTokens.formatted())",
                                    "NIAH EXACT HIT — Retrieved \"\(verdict.expectedKey)\" at token #\(verdict.needlePos.formatted()) / \(verdict.totalPromptTokens.formatted())"
                                )
                                : lang.t(
                                    "NIAH MISS — Không thấy \"\(verdict.expectedKey)\" (vị trí kim #\(verdict.needlePos.formatted()) / \(verdict.totalPromptTokens.formatted()))",
                                    "NIAH MISS — \"\(verdict.expectedKey)\" not found (needle at #\(verdict.needlePos.formatted()) / \(verdict.totalPromptTokens.formatted()))"
                                )
                        )
                        .font(.caption.weight(.semibold).monospacedDigit())
                        .foregroundStyle(verdict.isHit ? .green : .red)
                    }
                    .padding(.horizontal, 10)
                    .padding(.vertical, 7)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background((verdict.isHit ? Color.green : Color.red).opacity(0.10))
                    .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
                }

                if message.hasThinking {
                    ThinkingDisclosureView(
                        reasoningEffort: message.reasoningEffort,
                        text: message.thinkingText,
                        isActive: message.isThinkingActive,
                        durationSec: message.thinkDurationSec,
                        lang: lang
                    )
                }

                if !message.answerText.isEmpty || showRaw {
                    MarkdownContentView(
                        text: showRaw ? message.rawText : message.answerText,
                        isRaw: showRaw,
                        lang: lang
                    )
                } else if message.isStreaming && !message.isThinkingActive {
                    Text(lang.t("Đang khởi tạo luồng Metal GPU...", "Starting Metal GPU stream..."))
                        .font(.callout)
                        .foregroundStyle(.secondary)
                }

                if let m = message.metrics, !message.isStreaming, m.generatedTokens > 0 {
                    HStack(spacing: 12) {
                        Label("\(m.generatedTokens) tok", systemImage: "text.word.spacing")
                        Label("\(String(format: "%.1f", m.overallTps)) tok/s", systemImage: "bolt.fill")
                        if m.prefillTps > 0 {
                            Label("Prefill \(String(format: "%.0f", m.prefillTps)) tok/s", systemImage: "gauge.with.needle")
                        }
                        Label("Hit \(String(format: "%.1f", m.hitRate))%", systemImage: "memorychip")
                        Label("RAM \(String(format: "%.2f", m.peakPhysGib)) GiB", systemImage: "internaldrive")
                    }
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(.secondary)
                    .padding(.top, 2)
                }
            }
            .padding(14)
            .background(Color(nsColor: .controlBackgroundColor).opacity(0.72))
            .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 14, style: .continuous)
                    .strokeBorder(Color(nsColor: .separatorColor).opacity(0.65), lineWidth: 0.75)
            )
            .onHover { hovering in
                isHovering = hovering
            }
        }
    }
}
