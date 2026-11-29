// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "FakeNotion",
    platforms: [.macOS(.v14)],
    products: [
        .executable(name: "FakeNotion", targets: ["FakeNotion"])
    ],
    targets: [
        .executableTarget(
            name: "FakeNotion",
            path: "Sources/FakeNotion",
            swiftSettings: [
                .swiftLanguageMode(.v5)
            ]
        )
    ]
)
