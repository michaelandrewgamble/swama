import Foundation
import MLX
@preconcurrency import MLXLMCommon
@testable import SwamaKit
import Testing

// MARK: - StubTokenizer

/// Deterministic tokenizer over a tiny fixed vocabulary: decode is
/// concatenation of vocab pieces, encode is greedy longest-prefix match.
private struct StubTokenizer: MLXLMCommon.Tokenizer {
    // MARK: Internal

    /// 0:"a" 1:"b" 2:"c" 3:"d" 4:"e" 5:"w" 6:"x" 7:"y" 8:"z"
    /// 9:"\n" 10:"EN" 11:"D" 12:"ND" 13:"q" 14:"r" 15:"s"
    static let vocab: [String] = [
        "a", "b", "c", "d", "e", "w", "x", "y", "z",
        "\n", "EN", "D", "ND", "q", "r", "s"
    ]

    var bosToken: String? { nil }
    var eosToken: String? { nil }
    var unknownToken: String? { nil }

    func encode(text: String, addSpecialTokens _: Bool) -> [Int] {
        let byLengthDescending = Self.vocab.enumerated()
            .sorted { $0.element.count > $1.element.count }
        var result: [Int] = []
        var remaining = Substring(text)
        while !remaining.isEmpty {
            var matched = false
            for (id, piece) in byLengthDescending where remaining.hasPrefix(piece) {
                result.append(id)
                remaining = remaining.dropFirst(piece.count)
                matched = true
                break
            }
            if !matched {
                remaining = remaining.dropFirst()
            }
        }
        return result
    }

    func decode(tokenIds: [Int], skipSpecialTokens _: Bool) -> String {
        tokenIds.compactMap { Self.vocab.indices.contains($0) ? Self.vocab[$0] : nil }
            .joined()
    }

    func convertTokenToId(_ token: String) -> Int? {
        Self.vocab.firstIndex(of: token)
    }

    func convertIdToToken(_ id: Int) -> String? {
        Self.vocab.indices.contains(id) ? Self.vocab[id] : nil
    }

    func applyChatTemplate(
        messages _: [[String: any Sendable]],
        tools _: [[String: any Sendable]]?,
        additionalContext _: [String: any Sendable]?
    ) throws -> [Int] {
        []
    }
}

// MARK: - DRYLogitProcessorTests

final class DRYLogitProcessorTests {
    // MARK: Internal

    @Test func firstOccurrenceIsNeverPenalized() {
        let processor = makeProcessor()
        processor.loadHistory([0, 1, 2, 3, 4])

        #expect(processor.penalties(vocabSize: vocabSize).isEmpty)
    }

    @Test func shortOverlapIsFree() {
        // "a b x a": the trailing "a" matches earlier, but the match length
        // (1) is below allowedLength (2), so nothing is penalized.
        let processor = makeProcessor()
        processor.loadHistory([0, 1, 6, 0])

        #expect(processor.penalties(vocabSize: vocabSize).isEmpty)
    }

    @Test func repeatExtensionIsPenalizedExponentially() {
        // "a b c d a b c": the suffix "a b c" replays a phrase whose next
        // token was "d"; continuing costs multiplier * base^(3 - 2).
        let processor = makeProcessor()
        processor.loadHistory([0, 1, 2, 3, 0, 1, 2])

        let penalties = processor.penalties(vocabSize: vocabSize)
        #expect(penalties.count == 1)
        #expect(penalties.first?.token == 3)
        #expect(penalties.first?.penalty == 2.0) // 1.0 * 2^(3-2)

        // One token deeper into the replay, the penalty doubles: base^(4-2).
        let longer = makeProcessor()
        longer.loadHistory([0, 1, 2, 3, 4, 0, 1, 2, 3])

        let longerPenalties = longer.penalties(vocabSize: vocabSize)
        #expect(longerPenalties.count == 1)
        #expect(longerPenalties.first?.token == 4)
        #expect(longerPenalties.first?.penalty == 4.0) // 1.0 * 2^(4-2)
    }

    @Test func sequenceBreakerLimitsMatchLength() {
        // Without a breaker: "a b z c a b z c" — token "a" would extend a
        // 4-token replay, penalty base^(4-1) = 8.
        let unbroken = makeProcessor(allowedLength: 1)
        unbroken.loadHistory([0, 1, 8, 2, 0, 1, 8, 2])

        let unbrokenPenalties = unbroken.penalties(vocabSize: vocabSize)
        #expect(unbrokenPenalties.count == 1)
        #expect(unbrokenPenalties.first?.token == 0)
        #expect(unbrokenPenalties.first?.penalty == 8.0)

        // Same shape with "\n" (a breaker) in place of "z": the match run is
        // clipped at the breaker, so the penalty collapses to base^0 = 1.
        let broken = makeProcessor(allowedLength: 1)
        broken.loadHistory([0, 1, 9, 2, 0, 1, 9, 2])

        let brokenPenalties = broken.penalties(vocabSize: vocabSize)
        #expect(brokenPenalties.count == 1)
        #expect(brokenPenalties.first?.token == 0)
        #expect(brokenPenalties.first?.penalty == 1.0)
    }

    @Test func singleTokenBreakerIsNeverPenalized() {
        // "x y \n w x y": the replayed phrase's next token is "\n" — but
        // breakers must stay available to break the repetition, so no
        // penalty is emitted at all.
        let processor = makeProcessor()
        processor.loadHistory([6, 7, 9, 5, 6, 7])

        #expect(processor.penalties(vocabSize: vocabSize).isEmpty)
    }

    @Test func multiTokenBreakerResetsMatchRuns() {
        // Breaker "END" spans two vocab pieces: head "EN" (10) completed by
        // tail "D" (11). A completed head+tail occurrence resets the run.
        let broken = makeProcessor(
            allowedLength: 1,
            sequenceBreakers: ["END"],
            cacheKey: "stub-vocab-end-breaker"
        )
        broken.loadHistory([0, 1, 10, 11, 0, 1, 10, 11])
        #expect(broken.penalties(vocabSize: vocabSize).isEmpty)

        // The head alone ("EN" followed by something other than "D") is not
        // a break, so the replay is penalized normally: base^(4-1) = 8.
        let headOnly = makeProcessor(
            allowedLength: 1,
            sequenceBreakers: ["END"],
            cacheKey: "stub-vocab-end-breaker"
        )
        headOnly.loadHistory([0, 1, 10, 2, 0, 1, 10, 2])

        let penalties = headOnly.penalties(vocabSize: vocabSize)
        #expect(penalties.count == 1)
        #expect(penalties.first?.token == 0)
        #expect(penalties.first?.penalty == 8.0)
    }

    @Test func penaltyWindowIsRespected() {
        // With the window clamped to 4 tokens, the earlier "a b" occurrence
        // falls outside it and the trailing "a b" is a first occurrence.
        let processor = makeProcessor(resolvedPenaltyLastN: 4)
        processor.loadHistory([0, 1, 2, 6, 7, 8, 0, 1])

        #expect(processor.penalties(vocabSize: vocabSize).isEmpty)

        let unclamped = makeProcessor()
        unclamped.loadHistory([0, 1, 2, 6, 7, 8, 0, 1])
        #expect(unclamped.penalties(vocabSize: vocabSize).count == 1)
    }

    @Test func processSubtractsPenaltiesFromLogits() {
        let processor = makeProcessor()
        processor.prompt(MLXArray([0, 1, 2, 3, 0, 1, 2] as [Int32]))

        let logits = MLXArray.zeros([1, vocabSize], type: Float32.self)
        let processed = processor.process(logits: logits)

        let values = processed.asArray(Float32.self)
        #expect(values[3] == -2.0)
        #expect(values.enumerated().allSatisfy { $0.offset == 3 || $0.element == 0 })
    }

    @Test func sampledTokensJoinHistoryBeforeNextProcess() {
        let processor = makeProcessor()
        processor.prompt(MLXArray([0, 1, 2, 3, 0, 1, 2] as [Int32]))

        // The engine samples "d" (3); DRY must fold it into history before
        // judging the next step's logits: "a b c d a b c d" makes "a" the
        // 4-length continuation, penalty base^(4-2) = 4.
        processor.didSample(token: MLXArray([3] as [Int32]))

        let logits = MLXArray.zeros([1, vocabSize], type: Float32.self)
        let values = processor.process(logits: logits).asArray(Float32.self)
        #expect(values[0] == -4.0)
    }

    // MARK: Private

    private let vocabSize = StubTokenizer.vocab.count

    private func makeProcessor(
        multiplier: Float = 1.0,
        base: Float = 2.0,
        allowedLength: Int = 2,
        resolvedPenaltyLastN: Int = 64,
        sequenceBreakers: [String] = DRYParameters.defaultSequenceBreakers,
        cacheKey: String = "stub-vocab-default-breakers"
    ) -> DRYLogitProcessor {
        DRYLogitProcessor(
            parameters: DRYParameters(
                multiplier: multiplier,
                base: base,
                allowedLength: allowedLength,
                sequenceBreakers: sequenceBreakers
            ),
            resolvedPenaltyLastN: resolvedPenaltyLastN,
            tokenizer: StubTokenizer(),
            cacheKey: cacheKey
        )
    }
}
