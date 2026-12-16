// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "Qwen4Studio",
    platforms: [
        .macOS(.v15)
    ],
    products: [
        .executable(name: "Qwen4Studio", targets: ["Qwen4Studio"])
    ],
    targets: [
        .executableTarget(
            name: "Qwen4Studio",
            path: "Sources/Qwen4Studio",
            swiftSettings: [
                .swiftLanguageMode(.v6)
            ]
        )
    ]
)
