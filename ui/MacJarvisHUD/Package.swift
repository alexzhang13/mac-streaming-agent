// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "MacJarvisHUD",
    platforms: [.macOS(.v14)],
    products: [
        .executable(name: "MacJarvisHUD", targets: ["MacJarvisHUD"])
    ],
    targets: [
        .executableTarget(
            name: "MacJarvisHUD",
            path: "Sources/MacJarvisHUD",
            swiftSettings: [
                .swiftLanguageMode(.v5)
            ]
        )
    ]
)
