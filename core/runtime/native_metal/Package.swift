// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "MacMetalLLM",
    platforms: [.macOS(.v14)],
    products: [
        .executable(name: "MacMetalLLM", targets: ["MacMetalLLM"])
    ],
    targets: [
        .executableTarget(
            name: "MacMetalLLM",
            path: "Sources/MacMetalLLM",
            swiftSettings: [
                .swiftLanguageMode(.v5),
                .unsafeFlags(["-O"])
            ]
        )
    ]
)
