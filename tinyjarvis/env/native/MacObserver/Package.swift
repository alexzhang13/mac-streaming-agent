// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "MacObserver",
    platforms: [.macOS(.v14)],
    products: [
        .executable(name: "MacObserver", targets: ["MacObserver"])
    ],
    targets: [
        .executableTarget(
            name: "MacObserver",
            path: "Sources/MacObserver",
            swiftSettings: [
                .swiftLanguageMode(.v5)
            ]
        )
    ]
)
