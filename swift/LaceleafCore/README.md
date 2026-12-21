# LaceleafCore

A synchronous Swift package for the local Rust bucket. Use it on one worker
thread or actor. Each query keeps its bucket alive and pins a snapshot until
the stream reaches EOF, fails, closes or is released.

## macOS 13 or newer

From the repository root, with Xcode and stable Rust installed via rustup:

```sh
scripts/build-macos-xcframework.sh
cd swift/LaceleafCore
swift test -c release
```

Build before opening the local package in Xcode. The generated XCFramework
contains a universal arm64 and x86_64 `CLaceleaf.framework`. The build
checks each slice's eight exports and runs the C smoke test on the host.
The framework uses an ad hoc signature for local testing.

For a Mac app, add the local package in Xcode and link the LaceleafCore
product. Xcode embeds the framework in the app. The example in
[`swift/Smoke`](../Smoke) tests this by opening a bucket and querying it.
CI moves the app outside the build tree, runs it without loader overrides,
and checks the loaded framework path.

## Example

```swift
import Foundation
import LaceleafCore

struct Blob: Decodable { let sha256: String }

func example(path: String) throws -> Data {
    let core = try Core(path: path)
    let blob = try core.call(["op": "put_blob"], bytes: Data("hello".utf8), as: Blob.self)
    let params = String(decoding: try JSONEncoder().encode([blob.sha256]), as: UTF8.self)
    let stream = try core.query("SELECT ? AS digest", parametersJSON: params)
    defer { stream.close() }
    var ipc = Data()
    while let chunk = try stream.next() { ipc.append(chunk) }
    return ipc
}
```

The chunks together form one Arrow IPC stream, including the schema for
empty results. For large queries, feed the chunks to a streaming consumer.
Use `try core.call(#"{"op":"gc"}"#)` to get raw JSON as Data. Native errors
throw `CoreError` with a stable `code` and a diagnostic `message`.

## Linux development

The system module uses the repository header directly. From the repository root:

```sh
cargo build --locked --release -p laceleaf-ffi
lib="$PWD/target/release"
cd swift/LaceleafCore
LD_LIBRARY_PATH="$lib" swift test -c release -Xlinker "-L$lib"
```
