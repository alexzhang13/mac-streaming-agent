// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "MacProfiler",
    platforms: [.macOS(.v14)],
    products: [
        .executable(name: "MacProfiler", targets: ["MacProfiler"])
    ],
    targets: [
        .executableTarget(
            name: "MacProfiler",
            path: "Sources/MacProfiler",
            swiftSettings: [
                .swiftLanguageMode(.v5)
            ]
        )
    ]
)
