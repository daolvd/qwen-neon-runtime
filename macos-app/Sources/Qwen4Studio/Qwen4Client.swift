import Foundation

enum Qwen4ClientError: LocalizedError, Sendable {
    case invalidURL(String)
    case badHTTPStatus(Int)
    case serverOffline(String)
    case decodeFailed(String, String)

    var errorDescription: String? {
        switch self {
        case .invalidURL(let url):
            return "URL server không hợp lệ: \(url)"
        case .badHTTPStatus(let code):
            return "Server trả về mã HTTP \(code)"
        case .serverOffline(let msg):
            return "Không kết nối được server: \(msg)"
        case .decodeFailed(let ev, let detail):
            return "Lỗi giải mã SSE '\(ev)': \(detail)"
        }
    }
}

/// Direct `URLSessionDataDelegate`-backed SSE stream handle.
/// Delivers each received network chunk immediately on its serial queue and forwards parsed events directly to the main queue,
/// avoiding `URLSession.AsyncBytes` byte-by-byte overhead and `AsyncThrowingStream` deque stalls.
final class SSEStreamHandle: NSObject, URLSessionDataDelegate, @unchecked Sendable {
    private let lock = NSLock()
    private var isCancelledFlag = false
    private var hasReceivedHeaders = false

    private var session: URLSession?
    private var dataTask: URLSessionDataTask?
    private let queue: OperationQueue

    private let decoder = JSONDecoder()
    private var lineBuf: [UInt8] = []
    private var currentEvent: String = "message"
    private var currentData: String = ""

    private let onHeaders: @Sendable () -> Void
    private let onEvent: @Sendable (SSEStreamEvent) -> Void
    private let onComplete: @Sendable (Error?) -> Void

    init(
        request: URLRequest,
        onHeaders: @escaping @Sendable () -> Void,
        onEvent: @escaping @Sendable (SSEStreamEvent) -> Void,
        onComplete: @escaping @Sendable (Error?) -> Void
    ) {
        self.onHeaders = onHeaders
        self.onEvent = onEvent
        self.onComplete = onComplete

        let q = OperationQueue()
        q.name = "local.qwen4.studio.sse"
        q.maxConcurrentOperationCount = 1
        q.qualityOfService = .userInitiated
        self.queue = q

        super.init()
        self.lineBuf.reserveCapacity(4096)

        let cfg = URLSessionConfiguration.ephemeral
        cfg.timeoutIntervalForRequest = 600
        cfg.timeoutIntervalForResource = 3600
        cfg.waitsForConnectivity = false
        cfg.requestCachePolicy = .reloadIgnoringLocalCacheData

        let sess = URLSession(configuration: cfg, delegate: self, delegateQueue: q)
        let task = sess.dataTask(with: request)
        self.session = sess
        self.dataTask = task
        task.resume()
    }

    func cancel() {
        lock.lock()
        let already = isCancelledFlag
        isCancelledFlag = true
        let dt = dataTask
        let sess = session
        dataTask = nil
        session = nil
        lock.unlock()

        if !already {
            dt?.cancel()
            sess?.invalidateAndCancel()
        }
    }

    private var cancelled: Bool {
        lock.lock()
        defer { lock.unlock() }
        return isCancelledFlag
    }

    func urlSession(
        _ session: URLSession,
        dataTask: URLSessionDataTask,
        didReceive response: URLResponse,
        completionHandler: @escaping (URLSession.ResponseDisposition) -> Void
    ) {
        if cancelled {
            completionHandler(.cancel)
            return
        }
        if let http = response as? HTTPURLResponse, !(200...299).contains(http.statusCode) {
            completionHandler(.cancel)
            finishOnce(with: Qwen4ClientError.badHTTPStatus(http.statusCode))
            return
        }
        lock.lock()
        let first = !hasReceivedHeaders
        hasReceivedHeaders = true
        lock.unlock()
        if first {
            let cb = onHeaders
            DispatchQueue.main.async { cb() }
        }
        completionHandler(.allow)
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
        guard !cancelled else { return }
        data.withUnsafeBytes { rawBuf in
            for byte in rawBuf {
                if byte == 0x0A { // '\n'
                    if lineBuf.last == 0x0D { // strip '\r'
                        lineBuf.removeLast()
                    }
                    if lineBuf.isEmpty {
                        flushEventBlock()
                    } else if let line = String(bytes: lineBuf, encoding: .utf8) {
                        if line.hasPrefix("event:") {
                            currentEvent = line.dropFirst(6).trimmingCharacters(in: .whitespaces)
                        } else if line.hasPrefix("data:") {
                            let piece = line.dropFirst(5).trimmingCharacters(in: .whitespaces)
                            if !currentData.isEmpty { currentData += "\n" }
                            currentData += piece
                        }
                    }
                    lineBuf.removeAll(keepingCapacity: true)
                } else {
                    lineBuf.append(byte)
                }
            }
        }
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        if !cancelled {
            if !lineBuf.isEmpty, let line = String(bytes: lineBuf, encoding: .utf8) {
                if line.hasPrefix("data:") {
                    currentData += line.dropFirst(5).trimmingCharacters(in: .whitespaces)
                }
            }
            flushEventBlock()
        }

        let finalError: Error?
        if cancelled {
            finalError = nil
        } else if let urlErr = error as? URLError, urlErr.code == .cancelled {
            finalError = nil
        } else {
            finalError = error
        }
        finishOnce(with: finalError)
    }

    private func flushEventBlock() {
        guard !currentData.isEmpty else {
            currentEvent = "message"
            return
        }
        let evName = currentEvent
        let payloadStr = currentData
        currentEvent = "message"
        currentData = ""

        guard !cancelled, let jsonData = payloadStr.data(using: .utf8) else { return }

        do {
            let parsed: SSEStreamEvent?
            switch evName {
            case "query_start":
                parsed = .queryStart(try decoder.decode(QueryStartPayload.self, from: jsonData))
            case "prefill_progress":
                parsed = .prefillProgress(try decoder.decode(PrefillProgressPayload.self, from: jsonData))
            case "prefill_done":
                parsed = .prefillDone(try decoder.decode(PrefillDonePayload.self, from: jsonData))
            case "step":
                parsed = .step(try decoder.decode(StepPayload.self, from: jsonData))
            case "done":
                parsed = .done(try decoder.decode(DonePayload.self, from: jsonData))
            default:
                parsed = nil
            }
            if let parsed {
                let cb = onEvent
                DispatchQueue.main.async { cb(parsed) }
            }
        } catch {
            NSLog("[Qwen4Studio SSE decode error] event=%@ err=%@", evName, String(describing: error))
        }
    }

    private func finishOnce(with error: Error?) {
        lock.lock()
        let sess = session
        session = nil
        dataTask = nil
        lock.unlock()

        sess?.finishTasksAndInvalidate()
        let cb = onComplete
        DispatchQueue.main.async { cb(error) }
    }
}

final class Qwen4Client: Sendable {
    private let statusSession: URLSession
    private let resetSession: URLSession

    init() {
        let statusCfg = URLSessionConfiguration.ephemeral
        statusCfg.timeoutIntervalForRequest = 2.5
        statusCfg.timeoutIntervalForResource = 3.0
        statusCfg.waitsForConnectivity = false
        self.statusSession = URLSession(configuration: statusCfg)

        let resetCfg = URLSessionConfiguration.ephemeral
        resetCfg.timeoutIntervalForRequest = 10
        resetCfg.timeoutIntervalForResource = 15
        resetCfg.waitsForConnectivity = false
        self.resetSession = URLSession(configuration: resetCfg)
    }

    func fetchStatus(baseURL: String) async throws -> ServerStatus {
        guard let url = URL(string: normalizedBase(baseURL) + "/api/status") else {
            throw Qwen4ClientError.invalidURL(baseURL)
        }
        var req = URLRequest(url: url)
        req.httpMethod = "GET"
        req.cachePolicy = .reloadIgnoringLocalCacheData

        let (data, resp) = try await statusSession.data(for: req)
        if let http = resp as? HTTPURLResponse, !(200...299).contains(http.statusCode) {
            throw Qwen4ClientError.badHTTPStatus(http.statusCode)
        }
        return try JSONDecoder().decode(ServerStatus.self, from: data)
    }

    func resetContext(baseURL: String) async throws -> ServerStatus {
        guard let url = URL(string: normalizedBase(baseURL) + "/api/reset") else {
            throw Qwen4ClientError.invalidURL(baseURL)
        }
        var req = URLRequest(url: url)
        req.httpMethod = "POST"

        let (data, resp) = try await resetSession.data(for: req)
        if let http = resp as? HTTPURLResponse, !(200...299).contains(http.statusCode) {
            throw Qwen4ClientError.badHTTPStatus(http.statusCode)
        }
        return try JSONDecoder().decode(ServerStatus.self, from: data)
    }

    func startStream(
        baseURL: String,
        params: StreamQueryParams,
        onHeaders: @escaping @Sendable () -> Void,
        onEvent: @escaping @Sendable (SSEStreamEvent) -> Void,
        onComplete: @escaping @Sendable (Error?) -> Void
    ) throws -> SSEStreamHandle {
        let endpoint = normalizedBase(baseURL) + "/api/stream"
        guard let url = URL(string: endpoint) else {
            throw Qwen4ClientError.invalidURL(endpoint)
        }
        var req = URLRequest(url: url)
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.setValue("text/event-stream", forHTTPHeaderField: "Accept")
        req.httpBody = params.encodeOrderedJSON()
        return SSEStreamHandle(
            request: req,
            onHeaders: onHeaders,
            onEvent: onEvent,
            onComplete: onComplete
        )
    }

    private func normalizedBase(_ raw: String) -> String {
        var s = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        while s.hasSuffix("/") { s.removeLast() }
        if !s.hasPrefix("http://") && !s.hasPrefix("https://") {
            s = "http://" + s
        }
        return s
    }
}
