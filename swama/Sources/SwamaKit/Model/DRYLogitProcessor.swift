//
//  DRYLogitProcessor.swift
//  SwamaKit
//
//  DRY (Don't Repeat Yourself) sequence-repetition sampler.
//
//  Port of the llama.cpp DRY sampler (src/llama-sampler.cpp, itself ported
//  from Koboldcpp PR #982, original author pi6am; parameter semantics from
//  p-e-w's original text-generation-webui / llama.cpp PRs). A candidate
//  token that would extend a verbatim match of length n >= allowedLength
//  against earlier context is penalized by multiplier * base^(n - allowedLength),
//  subtracted from its logit. Sequence breakers reset match runs so
//  structured text and code are not strangled.
//

import Foundation
import MLX
import MLXLMCommon
import OSLog
import Synchronization

private let dryLogger: Logger = .init(subsystem: "SwamaKit", category: "DRYLogitProcessor")

// MARK: - DRYParameters

/// Request-level DRY sampling parameters, using llama.cpp's names and defaults.
public struct DRYParameters: Sendable, Equatable {
    // MARK: Lifecycle

    public init(
        multiplier: Float,
        base: Float = 1.75,
        allowedLength: Int = 2,
        penaltyLastN: Int = -1,
        sequenceBreakers: [String] = DRYParameters.defaultSequenceBreakers
    ) {
        self.multiplier = multiplier
        self.base = base
        self.allowedLength = allowedLength
        self.penaltyLastN = penaltyLastN
        self.sequenceBreakers = sequenceBreakers
    }

    // MARK: Public

    /// llama.cpp's default breaker set: newline, colon, double quote, asterisk.
    public static let defaultSequenceBreakers = ["\n", ":", "\"", "*"]

    public var multiplier: Float
    public var base: Float
    public var allowedLength: Int
    /// Window of recent tokens considered; -1 means the whole context.
    public var penaltyLastN: Int
    public var sequenceBreakers: [String]

    /// Mirrors llama.cpp's enablement check (multiplier 0, base < 1, or a
    /// zero window all disable the sampler).
    public var isEnabled: Bool {
        multiplier != 0 && base >= 1 && penaltyLastN != 0
    }
}

// MARK: - DRYLogitProcessor

/// `LogitProcessor` implementing the DRY penalty.
///
/// Token history and the match scan live on the CPU (as in llama.cpp); the
/// resulting sparse penalties are applied to the logits in one scatter
/// subtract. Sampled tokens are read back lazily on the next `process` call
/// so the engine's `asyncEval` pipelining is not broken mid-step.
public final class DRYLogitProcessor: LogitProcessor {
    // MARK: Lifecycle

    /// - Parameters:
    ///   - parameters: request parameters; caller ensures `isEnabled`.
    ///   - resolvedPenaltyLastN: `penaltyLastN` with -1 already resolved to
    ///     the effective context limit; must be > 0.
    ///   - tokenizer: model tokenizer, used to build the breaker table.
    ///   - cacheKey: stable identity of the tokenizer's vocabulary (the
    ///     model name) for the process-wide breaker-table cache.
    public init(
        parameters: DRYParameters,
        resolvedPenaltyLastN: Int,
        tokenizer: any Tokenizer,
        cacheKey: String
    ) {
        self.multiplier = parameters.multiplier
        self.base = parameters.base
        self.allowedLength = max(parameters.allowedLength, 0)
        self.penaltyLastN = max(resolvedPenaltyLastN, 1)
        self.sequenceBreakers = parameters.sequenceBreakers
        self.tokenizer = tokenizer
        self.cacheKey = cacheKey
    }

    // MARK: Public

    public func prompt(_ prompt: MLXArray) {
        history = prompt.asType(.int32).asArray(Int32.self)
        pendingTokens.removeAll()
        trimHistory()
    }

    public func process(logits: MLXArray) -> MLXArray {
        drainPendingTokens()

        let table = breakerTable(vocabSize: logits.dim(-1))
        let penalties = computePenalties(table: table)
        guard !penalties.isEmpty else {
            return logits
        }

        let indices = MLXArray(penalties.map(\.token)).asType(.uint32)
        let amounts = MLXArray(penalties.map(\.penalty)).asType(logits.dtype)
        logits[0..., indices] = logits[0..., indices] - amounts
        return logits
    }

    public func didSample(token: MLXArray) {
        // Defer the GPU→CPU read: the value is consumed at the start of the
        // next `process` call, by which point the engine's own asyncEval has
        // already scheduled it.
        pendingTokens.append(token)
    }

    // MARK: Internal

    /// Exposed for deterministic unit tests (token stream in, penalties out).
    func penalties(vocabSize: Int) -> [(token: Int32, penalty: Float)] {
        computePenalties(table: breakerTable(vocabSize: vocabSize))
    }

    func appendToHistory(_ token: Int32) {
        history.append(token)
        trimHistory()
    }

    func loadHistory(_ tokens: [Int32]) {
        history = tokens
        trimHistory()
    }

    // MARK: Private

    /// Maximum breaker length in bytes and maximum tail length in tokens,
    /// from llama.cpp (bounds the restart scan to O(N)).
    private static let maxBreakerCharLength = 40
    private static let maxBreakerSequenceLength = 20

    /// Process-wide cache of processed breaker tables, keyed by model name,
    /// vocab size, and breaker set. The vocab scan is expensive (one decode
    /// per vocab entry) and its result is stable per model + breakers.
    private static let tableCache = Mutex<[String: [Int32: [[Int32]]]]>([:])

    private let multiplier: Float
    private let base: Float
    private let allowedLength: Int
    private let penaltyLastN: Int
    private let sequenceBreakers: [String]
    private let tokenizer: any Tokenizer
    private let cacheKey: String

    private var history: [Int32] = []
    private var pendingTokens: [MLXArray] = []
    private var resolvedTable: [Int32: [[Int32]]]?

    private func drainPendingTokens() {
        guard !pendingTokens.isEmpty else {
            return
        }
        for token in pendingTokens {
            if let value = token.asType(.int32).asArray(Int32.self).first {
                history.append(value)
            }
        }
        pendingTokens.removeAll()
        trimHistory()
    }

    private func trimHistory() {
        if history.count > penaltyLastN {
            history.removeFirst(history.count - penaltyLastN)
        }
    }

    // MARK: Breaker preprocessing

    private func breakerTable(vocabSize: Int) -> [Int32: [[Int32]]] {
        if let resolvedTable {
            return resolvedTable
        }

        let key = "\(cacheKey)|\(vocabSize)|\(sequenceBreakers.joined(separator: "\u{1F}"))"
        if let cached = Self.tableCache.withLock({ $0[key] }) {
            resolvedTable = cached
            return cached
        }

        let start = Date()
        let table = buildBreakerTable(vocabSize: vocabSize)
        dryLogger.info(
            "Built DRY breaker table for \(self.cacheKey, privacy: .public): \(table.count) head tokens in \(Date().timeIntervalSince(start))s"
        )

        Self.tableCache.withLock { $0[key] = table }
        resolvedTable = table
        return table
    }

    /// Port of llama.cpp's `get_overlapping_token_sequences`, run for every
    /// breaker: a vocab entry whose text contains the breaker is a break by
    /// itself (empty tail); one whose text ends with a proper prefix of the
    /// breaker heads a multi-token break completed by the tokenization of
    /// the breaker's remainder.
    private func buildBreakerTable(vocabSize: Int) -> [Int32: [[Int32]]] {
        var table: [Int32: [[Int32]]] = [:]

        let breakerByteSequences: [[UInt8]] = sequenceBreakers.compactMap { breaker in
            guard !breaker.isEmpty else {
                dryLogger.warning("Skipping empty DRY sequence breaker")
                return nil
            }
            var bytes = Array(breaker.utf8)
            if bytes.count > Self.maxBreakerCharLength {
                dryLogger.warning(
                    "Truncating DRY sequence breaker to \(Self.maxBreakerCharLength) bytes"
                )
                bytes = Array(bytes.prefix(Self.maxBreakerCharLength))
            }
            return bytes
        }
        guard !breakerByteSequences.isEmpty else {
            return table
        }

        for tokenId in 0 ..< vocabSize {
            let word = tokenizer.decode(tokenIds: [tokenId], skipSpecialTokens: false)
            guard !word.isEmpty else {
                continue
            }
            let wordBytes = Array(word.utf8)

            for breakerBytes in breakerByteSequences {
                if containsSubsequence(wordBytes, breakerBytes) {
                    appendUniqueTail(&table, head: Int32(tokenId), tail: [])
                    continue
                }

                // The token's text may end with a proper prefix of the
                // breaker; the rest of the breaker, tokenized, is the tail
                // that completes the break.
                var position = 0
                while position < wordBytes.count {
                    guard wordBytes[position] == breakerBytes[0] else {
                        position += 1
                        continue
                    }

                    var matchedLength = 1
                    var matches = true
                    while matchedLength < breakerBytes.count, position + matchedLength < wordBytes.count {
                        if wordBytes[position + matchedLength] != breakerBytes[matchedLength] {
                            matches = false
                            break
                        }
                        matchedLength += 1
                    }

                    if matches {
                        let tailText = String(decoding: breakerBytes[matchedLength...], as: UTF8.self)
                        var tail = tokenizer.encode(text: tailText, addSpecialTokens: false)
                            .map(Int32.init)
                        if tail.count > Self.maxBreakerSequenceLength {
                            tail = Array(tail.prefix(Self.maxBreakerSequenceLength))
                        }
                        appendUniqueTail(&table, head: Int32(tokenId), tail: tail)
                    }

                    position += 1
                }
            }
        }

        return table
    }

    private func appendUniqueTail(
        _ table: inout [Int32: [[Int32]]],
        head: Int32,
        tail: [Int32]
    ) {
        if table[head]?.contains(tail) == true {
            return
        }
        table[head, default: []].append(tail)
    }

    private func containsSubsequence(_ haystack: [UInt8], _ needle: [UInt8]) -> Bool {
        guard needle.count <= haystack.count else {
            return false
        }
        for start in 0 ... (haystack.count - needle.count) {
            var offset = 0
            while offset < needle.count, haystack[start + offset] == needle[offset] {
                offset += 1
            }
            if offset == needle.count {
                return true
            }
        }
        return false
    }

    // MARK: Penalty computation (llama.cpp `llama_sampler_dry_apply`)

    private func computePenalties(table: [Int32: [[Int32]]]) -> [(token: Int32, penalty: Float)] {
        let windowLength = min(history.count, penaltyLastN)
        guard windowLength > allowedLength else {
            return []
        }
        let window = Array(history.suffix(windowLength))

        // Reverse access: rat(0) is the newest token.
        func rat(_ index: Int) -> Int32 {
            window[windowLength - 1 - index]
        }

        // Step 1: scan backwards for the newest completed restart sequence;
        // matches may not extend across it.
        var repeatLimit = windowLength
        for index in 0 ..< windowLength {
            guard let tails = table[rat(index)] else {
                continue
            }
            var longestMatch = -1
            for tail in tails {
                let tailLength = tail.count
                guard tailLength > longestMatch, tailLength <= index else {
                    continue
                }
                var matches = true
                for offset in 0 ..< tailLength {
                    // The head token is already matched; the tail continues
                    // toward the end of the context.
                    if tail[offset] != rat(index - offset - 1) {
                        matches = false
                        break
                    }
                }
                if matches {
                    longestMatch = tailLength
                }
            }
            if longestMatch >= 0 {
                repeatLimit = index - longestMatch
                break
            }
        }
        guard repeatLimit >= allowedLength else {
            return []
        }

        // Step 2: reverse Z-algorithm over the window; repeatCount[i] is the
        // length of the longest suffix of the window that reappears ending
        // at position i.
        var repeatCount = [Int](repeating: 0, count: windowLength)
        let lastIndex = windowLength - 1
        var zBoxLeft = 0
        var zBoxRight = 0

        for k in 1 ..< windowLength {
            if k > zBoxRight {
                var n = 0
                while n + k < windowLength, rat(n) == rat(n + k) {
                    n += 1
                }
                repeatCount[lastIndex - k] = min(n, repeatLimit)
                if n > 0 {
                    zBoxLeft = k
                    zBoxRight = k + n - 1
                }
            }
            else {
                let pairIndex = k - zBoxLeft
                let rightPartLength = zBoxRight - k + 1

                if repeatCount[lastIndex - pairIndex] < rightPartLength {
                    repeatCount[lastIndex - k] = min(repeatCount[lastIndex - pairIndex], repeatLimit)
                }
                else {
                    var scan = zBoxRight + 1
                    while scan < windowLength, rat(scan) == rat(scan - k) {
                        scan += 1
                    }
                    repeatCount[lastIndex - k] = min(scan - k, repeatLimit)
                    zBoxLeft = k
                    zBoxRight = scan - 1
                }
            }
        }

        // Step 3: for each position ending a long-enough repeat, the token
        // that followed it earlier would extend the repetition now.
        var maxTokenRepeat: [Int32: Int] = [:]
        for index in 0 ..< (windowLength - 1) {
            let repeatLength = repeatCount[index]
            guard repeatLength >= allowedLength else {
                continue
            }
            let token = rat(windowLength - 2 - index)
            if let existing = maxTokenRepeat[token] {
                if existing < repeatLength {
                    maxTokenRepeat[token] = repeatLength
                }
            }
            else {
                maxTokenRepeat[token] = repeatLength
            }
        }
        guard !maxTokenRepeat.isEmpty else {
            return []
        }

        // Step 4: exponential penalties, clamped against float overflow;
        // single-token breakers are never penalized (breaking a repetition
        // with a breaker is exactly what we want to stay possible).
        let floatMaxLog: Float = 88.7228391
        let maxExponent: Int = base > 1.000001 ? Int(floatMaxLog / log(base)) : 0

        var penalties: [(token: Int32, penalty: Float)] = []
        penalties.reserveCapacity(maxTokenRepeat.count)
        for (token, repeatLength) in maxTokenRepeat.sorted(by: { $0.key < $1.key }) {
            if table[token]?.contains(where: \.isEmpty) == true {
                continue
            }
            var exponent = repeatLength - allowedLength
            if maxExponent > 0, exponent > maxExponent {
                exponent = maxExponent
            }
            penalties.append((token, multiplier * pow(base, Float(exponent))))
        }
        return penalties
    }
}

// MARK: - ChainedLogitProcessor

/// Composes multiple `LogitProcessor`s into one, applied in order.
struct ChainedLogitProcessor: LogitProcessor {
    // MARK: Lifecycle

    init?(processors: [any LogitProcessor]) {
        guard !processors.isEmpty else {
            return nil
        }
        self.processors = processors
    }

    // MARK: Internal

    mutating func prompt(_ prompt: MLXArray) {
        for index in processors.indices {
            processors[index].prompt(prompt)
        }
    }

    func process(logits: MLXArray) -> MLXArray {
        var logits = logits
        for processor in processors {
            logits = processor.process(logits: logits)
        }
        return logits
    }

    mutating func didSample(token: MLXArray) {
        for index in processors.indices {
            processors[index].didSample(token: token)
        }
    }

    // MARK: Private

    private var processors: [any LogitProcessor]
}
