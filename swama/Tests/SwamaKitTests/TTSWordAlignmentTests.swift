import Foundation
@preconcurrency import MLX
@testable import SwamaKit
import Testing

// MARK: - TTSWordAlignmentTests

//
// Unit tests for `TTSRunner.alignWords`, the word/duration alignment used by the
// `timestamps: true` speech endpoint (Kokoro today). Pure function, no model load —
// `durations` and `phonemized` are exactly the shapes `KokoroModel.generateWithDurations`
// documents: one duration per token, padded with a leading and trailing zero-duration
// pad token, aligned to `phonemized`'s Unicode scalars.

@Suite("TTS word/duration alignment")
struct TTSWordAlignmentTests {
    @Test
    func alignsTwoWordsSeparatedBySingleSpace() throws {
        // phonemized "ab cd" -> scalars [a, b, ' ', c, d] (5), so durations must carry
        // 5 interior entries + the leading/trailing pad = 7 total.
        let durations = MLXArray([Int32(0), 2, 3, 1, 4, 5, 0])

        // sampleRate 1 makes (sampleCount / sampleRate) / totalFrames come out to exactly
        // 1 second per frame (15 samples over 15 total frames) so expected times are exact.
        let words = try #require(TTSRunner.alignWords(
            inputText: "hi there",
            phonemized: "ab cd",
            durations: durations,
            sampleCount: 15,
            sampleRate: 1
        ))

        #expect(words.count == 2)
        #expect(words[0].text == "hi")
        #expect(words[0].start == 0)
        #expect(words[0].end == 5)
        #expect(words[1].text == "there")
        #expect(words[1].start == 6)
        #expect(words[1].end == 15)

        // Monotonic and never past the clip.
        #expect(words[0].end <= words[1].start)
        #expect(words.last!.end <= 15)
    }

    @Test
    func attachedPunctuationStaysOneWord() throws {
        // "Hello, world!" tokenizes with no whitespace between a word and punctuation
        // that had none in the source text (see EnglishG2P retokenize / MToken.whitespace),
        // so the phonemized string keeps "hello," and "world!" as single space-delimited
        // chunks, exactly like the two whitespace-delimited input words.
        let phonemized = "hi, bye!"
        // scalars: h i , space b y e ! -> 8 scalars, so 10 total durations.
        let durations = MLXArray([Int32(0), 1, 1, 1, 1, 1, 1, 1, 1, 0])

        let words = try #require(TTSRunner.alignWords(
            inputText: "Hi, bye!",
            phonemized: phonemized,
            durations: durations,
            sampleCount: 8,
            sampleRate: 1
        ))

        #expect(words.count == 2)
        #expect(words[0].text == "Hi,")
        #expect(words[1].text == "bye!")
    }

    @Test
    func trailingPunctuationIsExcludedFromWordEnd() throws {
        // "Hi, bye!" again, but this round's assertion is about the SPAN, not just
        // the text: the comma/exclamation each carry their own (nonzero) duration —
        // standing in for the pause Kokoro renders after real punctuation — and that
        // duration must land OUTSIDE both words' `end`, even though it still advances
        // the frame clock that positions "bye!"'s own start.
        //
        // scalars: h(1) i(1) ,(5) space(1) b(1) y(1) e(1) !(9) -> 8 scalars, frames
        // sum to 1+1+5+1+1+1+1+9 = 20, plus the leading/trailing pad = 20 total.
        let durations = MLXArray([Int32(0), 1, 1, 5, 1, 1, 1, 1, 9, 0])

        let words = try #require(TTSRunner.alignWords(
            inputText: "Hi, bye!",
            phonemized: "hi, bye!",
            durations: durations,
            sampleCount: 20,
            sampleRate: 1
        ))

        #expect(words.count == 2)
        // "Hi," starts at 0, and its content ("h", "i") ends at 2 — the comma's 5
        // frames are excluded, though they still separate it from "bye!".
        #expect(words[0].start == 0)
        #expect(words[0].end == 2)
        // "bye!" starts after h(1)+i(1)+,(5)+space(1) = 8 frames, and its content
        // ("b","y","e") ends 3 frames later at 11 — the "!"'s 9 frames are excluded.
        #expect(words[1].start == 8)
        #expect(words[1].end == 11)

        // The gap this round introduces: a word's end can now sit strictly before
        // the NEXT word's start (previously always ==, since the pause was folded
        // into the preceding word's own span).
        #expect(words[0].end < words[1].start)
        // The final word's own trailing punctuation is likewise excluded from the
        // clip: `end` (11) sits well before `sampleCount` (20), the pause that would
        // otherwise run all the way to the end of the clip.
        #expect(words[1].end < 20)
    }

    @Test
    func questionMarkIsExcludedFromWordEnd() throws {
        // "Bye?" — a different punctuation mark, same claim: the "?" contributes to
        // cumulative time (so a later word, if any, still starts in the right place)
        // but not to this word's own span.
        // scalars: b(1) y(1) e(1) ?(6) -> 4 scalars, frames sum to 9, total 9.
        let durations = MLXArray([Int32(0), 1, 1, 1, 6, 0])

        let words = try #require(TTSRunner.alignWords(
            inputText: "Bye?",
            phonemized: "bye?",
            durations: durations,
            sampleCount: 9,
            sampleRate: 1
        ))

        #expect(words.count == 1)
        #expect(words[0].start == 0)
        #expect(words[0].end == 3)
        #expect(words[0].end < 9)
    }

    @Test
    func punctuationOnlyTokenCollapsesToZeroLengthAtItsStart() throws {
        // "Wait -- what" — the middle input word is punctuation only (an em-dash
        // stand-in). It has no non-punctuation scalar to end at, so its span must
        // collapse to zero length at its own start rather than borrow either
        // neighbor's duration or crash on a missing content end.
        // scalars: w a i t [space] - - [space] w h a t -> 12 scalars (dashes keep
        // their own space-delimited slot, matching the input's 3 whitespace-
        // delimited tokens); frames 1,1,1,1, 1, 2,2, 1, 1,1,1,1 sum to 14, total 14.
        let durations = MLXArray([
            Int32(0), 1, 1, 1, 1, 1, 2, 2, 1, 1, 1, 1, 1, 0,
        ])

        let words = try #require(TTSRunner.alignWords(
            inputText: "Wait -- what",
            phonemized: "wait -- what",
            durations: durations,
            sampleCount: 14,
            sampleRate: 1
        ))

        #expect(words.count == 3)
        #expect(words[1].text == "--")
        // Starts right after "Wait " (4 letter-frames + 1 space-frame = 5) and
        // collapses to zero length there rather than spanning the dashes' own
        // 4 frames or reaching into "what".
        #expect(words[1].start == 5)
        #expect(words[1].end == 5)
        // Still a real word either side of it.
        #expect(words[0].text == "Wait")
        #expect(words[2].text == "what")
        #expect(words[0].end <= words[1].start)
        #expect(words[1].end <= words[2].start)
    }

    @Test
    func returnsNilWhenScalarCountDisagreesWithDurationCount() {
        // One too few interior durations for the 5 scalars in "ab cd".
        let durations = MLXArray([Int32(0), 2, 3, 1, 4, 0])

        let words = TTSRunner.alignWords(
            inputText: "hi there",
            phonemized: "ab cd",
            durations: durations,
            sampleCount: 10,
            sampleRate: 1
        )

        #expect(words == nil)
    }

    @Test
    func returnsNilWhenPhonemeWordCountDisagreesWithInputWordCount() {
        // "ab cd ef" phonemizes to three space-delimited chunks; the input text only
        // has two words (e.g. a number that expanded into more phonemized words than
        // the single input token it came from) — alignment must not guess.
        let durations = MLXArray([Int32(0), 1, 1, 1, 1, 1, 1, 1, 1, 0])

        let words = TTSRunner.alignWords(
            inputText: "hi there",
            phonemized: "ab cd ef",
            durations: durations,
            sampleCount: 8,
            sampleRate: 1
        )

        #expect(words == nil)
    }

    @Test
    func returnsNilForEmptyAudio() {
        let durations = MLXArray([Int32(0), 1, 1, 0])

        let words = TTSRunner.alignWords(
            inputText: "hi",
            phonemized: "ab",
            durations: durations,
            sampleCount: 0,
            sampleRate: 24000
        )

        #expect(words == nil)
    }

    @Test
    func returnsNilWhenDurationsAreTooShortToHavePadding() {
        let durations = MLXArray([Int32(0)])

        let words = TTSRunner.alignWords(
            inputText: "hi",
            phonemized: "ab",
            durations: durations,
            sampleCount: 5,
            sampleRate: 1
        )

        #expect(words == nil)
    }
}
