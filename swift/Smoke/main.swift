import Foundation
import LaceleafCore
import MachO

// The app must use its own copy even if the XCFramework is still on disk.
let embedded = Bundle.main.privateFrameworksURL!
    .appendingPathComponent("CLaceleaf.framework/CLaceleaf").resolvingSymlinksInPath()
let loaded = (0..<_dyld_image_count()).contains { index in
    guard let path = _dyld_get_image_name(index) else { return false }
    return URL(fileURLWithPath: String(cString: path)).resolvingSymlinksInPath() == embedded
}
precondition(loaded, "CLaceleaf did not load from Contents/Frameworks")

let core = try Core(path: CommandLine.arguments[1])
let stream = try core.query("SELECT 'embedded-ok' AS result")
var ipc = Data()
while let chunk = try stream.next() { ipc.append(chunk) }
precondition(ipc.range(of: Data("embedded-ok".utf8)) != nil, "Unexpected query result")
print("Standalone app queried the embedded framework at \(embedded.path)")
