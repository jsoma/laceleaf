import Foundation
import CLaceleaf

public struct CoreError: Error, Decodable, LocalizedError {
    public let code: String
    public let message: String
    public var errorDescription: String? { message }
}

private typealias CStringPointer = UnsafeMutablePointer<CChar>

private func check(_ status: Int32, _ error: CStringPointer?) throws {
    if let error {
        defer { ll_free_str(error) }
        throw try JSONDecoder().decode(CoreError.self, from: Data(String(cString: error).utf8))
    }
    if status < 0 {
        throw CoreError(code: "internal", message: "Native call failed without an error")
    }
}

private func checked(_ string: String) throws -> String {
    guard !string.utf8.contains(0) else {
        throw CoreError(code: "invalid_argument", message: "C strings cannot contain NUL")
    }
    return string
}

/// A local bucket. Keep the handle and its streams on one thread or actor.
public final class Core {
    private let handle: OpaquePointer

    public init(path: String, readOnly: Bool = false) throws {
        var result: OpaquePointer?
        var error: CStringPointer?
        let options = readOnly ? #"{"read_only":true}"# : "{}"
        let status = ll_open(try checked(path), options, &result, &error)
        try check(status, error)
        guard let result else { throw CoreError(code: "internal", message: "Missing bucket") }
        handle = result
    }

    deinit { ll_close(handle) }

    /// Send an operation with an optional binary payload and return the JSON response.
    public func call(_ json: String, bytes: Data = Data()) throws -> Data {
        var result: CStringPointer?
        var error: CStringPointer?
        let status = try bytes.withUnsafeBytes { buffer in
            ll_call(handle, try checked(json), buffer.bindMemory(to: UInt8.self).baseAddress,
                    buffer.count, &result, &error)
        }
        try check(status, error)
        guard let result else { throw CoreError(code: "internal", message: "Missing response") }
        defer { ll_free_str(result) }
        return Data(String(cString: result).utf8)
    }

    public func call<Request: Encodable, Response: Decodable>(
        _ request: Request, bytes: Data = Data(), as type: Response.Type
    ) throws -> Response {
        let json = String(decoding: try JSONEncoder().encode(request), as: UTF8.self)
        return try JSONDecoder().decode(type, from: call(json, bytes: bytes))
    }

    /// Bind scalar placeholders using a JSON array, e.g. `[42,"Alice"]`.
    public func query(_ sql: String, parametersJSON: String = "[]") throws -> QueryStream {
        var result: OpaquePointer?
        var error: CStringPointer?
        let status = ll_query_open(handle, try checked(sql), try checked(parametersJSON), &result, &error)
        try check(status, error)
        guard let result else { throw CoreError(code: "internal", message: "Missing stream") }
        return QueryStream(result, owner: self)
    }
}

/// Consume chunks in order to form one Arrow IPC stream. Close early to release the snapshot.
public final class QueryStream {
    private var stream: OpaquePointer?
    private var owner: Core?

    fileprivate init(_ stream: OpaquePointer, owner: Core) {
        self.stream = stream
        self.owner = owner
    }

    deinit { close() }

    public func close() {
        if let stream {
            ll_query_close(stream)
            self.stream = nil
            owner = nil
        }
    }

    /// Returns nil at EOF or after close. A query failure throws and closes the stream.
    public func next() throws -> Data? {
        guard let stream else { return nil }
        var bytes: UnsafeMutablePointer<UInt8>?
        var count = 0
        var error: CStringPointer?
        let status = ll_query_next_ipc(stream, &bytes, &count, &error)
        defer { if let bytes { ll_free_bytes(bytes, count) } }
        if status != 1 || error != nil {
            close()
            try check(status, error)
            return nil
        }
        guard let bytes else {
            close()
            throw CoreError(code: "internal", message: "Missing IPC chunk")
        }
        return Data(bytes: bytes, count: count)
    }
}
