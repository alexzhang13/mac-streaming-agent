// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "TinyJarvisHUD",
    platforms: [.macOS(.v14)],
    products: [
        .executable(name: "TinyJarvisHUD", targets: ["TinyJarvisHUD"])
    ],
    targets: [
        .executableTarget(
            name: "TinyJarvisHUD",
            path: "Sources/TinyJarvisHUD",
            swiftSettings: [
                .swiftLanguageMode(.v5)
            ]
        )
    ]
)
