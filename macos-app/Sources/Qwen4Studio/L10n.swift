import Foundation

enum AppLanguage: String, CaseIterable, Identifiable, Codable, Sendable {
    case vi
    case en

    var id: String { rawValue }

    var shortCode: String {
        switch self {
        case .vi: return "VI"
        case .en: return "EN"
        }
    }

    var displayName: String {
        switch self {
        case .vi: return "Tiếng Việt"
        case .en: return "English"
        }
    }

    /// Clean bilingual helper — returns Vietnamese when `.vi`, English when `.en`.
    func t(_ vi: String, _ en: String) -> String {
        self == .vi ? vi : en
    }
}
