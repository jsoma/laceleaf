// swift-tools-version: 5.9
import PackageDescription

#if os(macOS)
let native = Target.binaryTarget(name: "CLaceleaf", path: "CLaceleaf.xcframework")
#else
let native = Target.systemLibrary(name: "CLaceleaf")
#endif

let package = Package(
    name: "LaceleafCore",
    platforms: [.macOS(.v13)],
    products: [.library(name: "LaceleafCore", targets: ["LaceleafCore"])],
    targets: [
        native,
        .target(name: "LaceleafCore", dependencies: ["CLaceleaf"]),
        .testTarget(name: "LaceleafCoreTests", dependencies: ["LaceleafCore"]),
    ]
)
