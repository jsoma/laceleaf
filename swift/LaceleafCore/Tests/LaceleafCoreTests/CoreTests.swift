import Foundation
import XCTest
import LaceleafCore

final class CoreTests: XCTestCase {
    private let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)

    override func tearDownWithError() throws {
        if FileManager.default.fileExists(atPath: dir.path) {
            try FileManager.default.removeItem(at: dir)
        }
    }

    func testCallsAndErrors() throws {
        struct Blob: Decodable { let sha256: String }
        struct Read: Decodable { let hex: String }
        let core = try Core(path: dir.path)
        let blob = try core.call(["op": "put_blob"], bytes: Data([0, 255, 42]), as: Blob.self)
        let value = try core.call(["op": "read_blob", "sha256": blob.sha256], as: Read.self)
        XCTAssertEqual(value.hex, "00ff2a")
        let reader = try Core(path: dir.path, readOnly: true)
        XCTAssertThrowsError(try reader.call(#"{"op":"gc"}"#)) {
            XCTAssertEqual(($0 as? CoreError)?.code, "read_only")
        }
        XCTAssertThrowsError(try core.query("SELECT * FROM missing_table")) {
            XCTAssertEqual(($0 as? CoreError)?.code, "query_error")
        }
        XCTAssertThrowsError(try core.query("SELECT 1\0garbage"))
    }

    func testStreamRetainsBucketAndReleasesPinOnClose() throws {
        struct GC: Decodable { let skipped_busy: Bool }
        let writer = try Core(path: dir.path)
        var reader: Core? = try Core(path: dir.path, readOnly: true)
        weak var weakReader = reader
        let stream = try XCTUnwrap(reader).query("SELECT * FROM range(100000)")
        reader = nil
        XCTAssertNotNil(weakReader)
        XCTAssertNotNil(try stream.next())
        XCTAssertTrue(try writer.call(["op": "gc"], as: GC.self).skipped_busy)
        stream.close()
        stream.close()
        XCTAssertNil(weakReader)
        XCTAssertNil(try stream.next())
        XCTAssertFalse(try writer.call(["op": "gc"], as: GC.self).skipped_busy)
    }

    func testIPCWithParameterAndEmptyResult() throws {
        let core = try Core(path: dir.path)
        for predicate in ["true", "false"] {
            let stream = try core.query("SELECT ? AS caption WHERE \(predicate)", parametersJSON: #"["字🐭"]"#)
            var ipc = Data()
            while let chunk = try stream.next() { ipc.append(chunk) }
            XCTAssertNotNil(ipc.range(of: Data("caption".utf8)))
            XCTAssertEqual(ipc.range(of: Data("字🐭".utf8)) != nil, predicate == "true")
            XCTAssertEqual(ipc.suffix(8), Data([255, 255, 255, 255, 0, 0, 0, 0]))
            XCTAssertNil(try stream.next())
        }
    }
}
