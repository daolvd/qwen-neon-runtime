import SwiftUI
import AppKit

@main
struct Qwen4StudioApp: App {
    @State private var store = AppStore()

    init() {
        NSApplication.shared.setActivationPolicy(.regular)
    }

    var body: some Scene {
        let L = store.language
        WindowGroup("Qwen4 Studio") {
            ContentView(store: store)
                .frame(minWidth: 980, minHeight: 650)
                .onAppear {
                    NSApplication.shared.activate(ignoringOtherApps: true)
                }
        }
        .windowStyle(.titleBar)
        .windowToolbarStyle(.unified(showsTitle: true))
        .defaultSize(width: 1280, height: 830)
        .commands {
            CommandGroup(replacing: .newItem) {
                Button(L.t("Xoá khung chat", "Clear Chat")) {
                    store.clearChatMessages()
                }
                .keyboardShortcut("n", modifiers: .command)
                .disabled(store.isGenerating)

                Button(L.t("Xoá KV/GDN Context về 0", "Reset KV/GDN Context")) {
                    store.resetContext()
                }
                .keyboardShortcut("k", modifiers: .command)
                .disabled(store.isGenerating)
            }

            CommandMenu(L.t("Mô hình", "Model")) {
                Picker("Reasoning (<think>)", selection: $store.reasoningEffort) {
                    ForEach(ReasoningEffort.allCases) { r in
                        Text(r.label).tag(r)
                    }
                }
                Picker("Prefill Mode", selection: $store.prefillMode) {
                    ForEach(PrefillModeOption.allCases) { m in
                        Text(m.label).tag(m)
                    }
                }
                Divider()
                Picker(L.t("Ngôn ngữ", "Language"), selection: $store.language) {
                    ForEach(AppLanguage.allCases) { lang in
                        Text(lang.displayName).tag(lang)
                    }
                }
                Divider()
                Button(L.t("Dừng sinh / Prefill", "Stop Generation / Prefill")) {
                    store.stopGeneration()
                }
                .keyboardShortcut(".", modifiers: .command)
                .disabled(!store.isGenerating)
            }

            CommandGroup(after: .sidebar) {
                Button(store.showInspector ? L.t("Ẩn bảng Telemetry & RAM", "Hide Telemetry Inspector") : L.t("Hiện bảng Telemetry & RAM", "Show Telemetry Inspector")) {
                    store.showInspector.toggle()
                }
                .keyboardShortcut("i", modifiers: [.command, .option])

                Button(store.showLiveHudStrip ? L.t("Ẩn thanh HUD trực tiếp", "Hide Live HUD Strip") : L.t("Hiện thanh HUD trực tiếp", "Show Live HUD Strip")) {
                    store.showLiveHudStrip.toggle()
                }

                Button(store.showRawMessages ? L.t("Hiển thị Markdown", "Show Markdown") : L.t("Hiển thị Raw (<think>)", "Show Raw (<think>)")) {
                    store.showRawMessages.toggle()
                }
                .keyboardShortcut("r", modifiers: [.command, .shift])

                Divider()
                Button(L.t("Mở song song Web UI", "Open Web UI Alongside")) {
                    store.openWebUIInBrowser()
                }
            }
        }

        Settings {
            SettingsView(store: store)
        }
    }
}
