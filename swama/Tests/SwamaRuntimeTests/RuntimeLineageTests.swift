import CryptoKit
import Foundation
import Testing

// MARK: - RuntimeLineageTests

@Suite("SwamaRuntime source lineage")
struct RuntimeLineageTests {
    @Test func derivedSourcesStayPinnedToTheirReviewedLegacyInputs() throws {
        let package = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()

        for entry in lineage {
            let legacy = package.appendingPathComponent("Sources/SwamaKit/\(entry.path)")
            let runtime = package.appendingPathComponent("Sources/SwamaRuntime/\(entry.path)")
            let legacyData = try Data(contentsOf: legacy)
            let runtimeData = try Data(contentsOf: runtime)

            #expect(sha256(legacyData) == entry.legacySHA256, "legacy drift: \(entry.path)")
            #expect(sha256(runtimeData) == entry.runtimeSHA256, "runtime drift: \(entry.path)")

            let legacySource = try #require(String(data: legacyData, encoding: .utf8))
            let runtimeSource = try #require(String(data: runtimeData, encoding: .utf8))
            for symbol in entry.derivedSymbols {
                #expect(legacySource.contains(symbol), "missing legacy lineage symbol \(symbol)")
                #expect(runtimeSource.contains(symbol), "missing runtime lineage symbol \(symbol)")
            }
        }
    }

    private func sha256(_ data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }
}

// MARK: - LineageEntry

private struct LineageEntry {
    let path: String
    let legacySHA256: String
    let runtimeSHA256: String
    let derivedSymbols: [String]
}

private let lineage: [LineageEntry] = [
    .init(
        path: "Model/LocalTokenizerLoader.swift",
        legacySHA256: "9706bd4b8a2393bc41c2ccfd7b8576e5b28579b65eb40b69fa6840bf7afd92ed",
        runtimeSHA256: "9706bd4b8a2393bc41c2ccfd7b8576e5b28579b65eb40b69fa6840bf7afd92ed",
        derivedSymbols: ["struct LocalTokenizerLoader", "struct SwiftTransformersTokenizer"]
    ),
    .init(
        path: "Model/DecisionScoring.swift",
        legacySHA256: "fee4ef2430c763925ff712766828888204447781b443eb1c32f9e45a9726edf3",
        runtimeSHA256: "f49d9daaa68bacab62ebe22618eb87d6a3dd4f8e223bfbffbd64e0a7a5afc804",
        derivedSymbols: ["func scoreDecision", "struct DecisionLogits"]
    ),
    .init(
        path: "Config/ContextLimitConfig.swift",
        legacySHA256: "a3aff18e3af7605a2eb94a4766fcba7d86ded48d984d7139796b4479e6281e8c",
        runtimeSHA256: "d5eb46d9faf58f7a05cafb139b50d08c3c0e209eedcfafafc239c8630bb888ad",
        derivedSymbols: ["actor ContextLimitConfig"]
    ),
    .init(
        path: "Config/ContextLimitError.swift",
        legacySHA256: "903666bb82e065860f8574f1c7a27d905b9bb2570581b0d6952cf11622ae4076",
        runtimeSHA256: "0ab13b15d9a48fb723a9a8b9f8ee48df23521027398c2e8431f56ad266004fae",
        derivedSymbols: ["enum ContextLimitError"]
    ),
    .init(
        path: "Config/PromptCacheConfig.swift",
        // legacySHA256 updated 2026-09-12 (local/sync-2026-09-12): this file gained
        // `slotsPerModel`/`setSlotsPerModelOverride` for the per-model LRU cache (local commit
        // 80704f7, carried forward in the upstream sync); SwamaRuntime's copy is untouched, so
        // only the legacy side moves. `enum PromptCacheConfig` is still present in both.
        legacySHA256: "a806ae42263b7a3f511820a6f6b39abfba5c42f5ae4928a918c2aa6d403f22b0",
        runtimeSHA256: "53bae5a8074f438b11dd853c64b88423cca50cc66a0209e686d4fa2bc2c1ed86",
        derivedSymbols: ["enum PromptCacheConfig"]
    ),
    .init(
        path: "Diagnostics/DiagnosticTokenizerLoader.swift",
        legacySHA256: "23a050f962578acefbd59711b158058b6e65e30203909359264e07734f40da91",
        runtimeSHA256: "23a050f962578acefbd59711b158058b6e65e30203909359264e07734f40da91",
        derivedSymbols: ["struct DiagnosticTokenizerLoader", "final class ModelLoadPhaseRecorder"]
    ),
    .init(
        path: "Diagnostics/SwamaDiagnostics.swift",
        legacySHA256: "b886c8831c17c97e13e6e569a50340f6d439444fc50955641feb2d56b3bc1616",
        runtimeSHA256: "a39016f6a2d01fced147e5886badd4cbbc68b91f3fd29aa390761376296891c4",
        derivedSymbols: ["enum SwamaDiagnostics"]
    ),
    .init(
        path: "Model/Downloaders/BaseDownloader.swift",
        legacySHA256: "75a964d4e88a6e34840eb7736cd4617920566db5f08ac4eb0ad4e46faf0fef37",
        runtimeSHA256: "b87dfda04a55c009af50321581f8b9116b7a3acce19cbc021a163b9438042e43",
        derivedSymbols: ["class BaseDownloader"]
    ),
    .init(
        path: "Model/Downloaders/HuggingFaceDownloader.swift",
        legacySHA256: "85f077352f3fbbf88d8557e681499c654eb275c2388dd143fed188c33b0b06b8",
        runtimeSHA256: "d89246fc125561a4136d6885cd414133c61ace3634ef4668229f0940060df84b",
        derivedSymbols: ["class HuggingFaceDownloader"]
    ),
    .init(
        path: "Model/Downloaders/IDownloader.swift",
        legacySHA256: "dc8393e06054fbf71821f484444b621e4b1f0333bb2fe65f57d1ede44dcd4141",
        runtimeSHA256: "c886af25b4bbd0600f9fb2630a01d55692ab44d801577c9c68f68357f2c5166c",
        derivedSymbols: ["protocol IDownloader"]
    ),
    .init(
        path: "Model/Downloaders/ModelScopeDownloader.swift",
        legacySHA256: "424298731366a6b828ecff84d26422cb94cdf835e85a5e3cf9bb24398833c02d",
        runtimeSHA256: "bb52dae91598cf66cb845bb23f3e4163006cc0075dcb5590441939ee48d93c17",
        derivedSymbols: ["class ModelScopeDownloader"]
    ),
    .init(
        path: "Model/EmbeddingRunner.swift",
        legacySHA256: "ae53a14d154a76e1014479e1d1da848a74b6d2225ec6f203c959ba47507d6ecc",
        runtimeSHA256: "d4e6e3c89fb26ebd43d10343e9919e0687838a2e5eb5969ca1ec1001c0a312ab",
        derivedSymbols: ["actor EmbeddingRunner", "func generateEmbeddings", "struct EmbeddingUsage"]
    ),
    .init(
        path: "Model/LocalOnlyModelDownloader.swift",
        legacySHA256: "43e770126412872e274cdafaba7541de0c75ae832ada0764db09f96641416ccb",
        runtimeSHA256: "43e770126412872e274cdafaba7541de0c75ae832ada0764db09f96641416ccb",
        derivedSymbols: ["struct LocalOnlyModelDownloader"]
    ),
    .init(
        path: "Model/ModelAliases.swift",
        legacySHA256: "bf30d5e039dbb2e6333c59b73b0dc15374c1c56adc88f2ff8d862e71632062d3",
        runtimeSHA256: "24ce5a5eb690c712cf2dd468b03b808ce8bcc61219714f1fd1cc03e9c4e13180",
        derivedSymbols: ["enum ModelAliasResolver", "static func resolve"]
    ),
    .init(
        path: "Model/ModelCreator.swift",
        legacySHA256: "5a1887f4d13f8a230c72241a4fe9e232170ded5beb1e71226db9a8cf05f7d77e",
        runtimeSHA256: "0c43f694704ec7595f9c084eec0788c6a360e4cdc8aefdd94186e6eaf0b0ed49",
        derivedSymbols: ["enum ModelCreator"]
    ),
    .init(
        path: "Model/ModelDownloader.swift",
        legacySHA256: "2c9d70bf028ea98e445518b62cd7306791a1d1833640fbf6c4ae6b13bbda6bd3",
        runtimeSHA256: "9483e3b49da81478966c1cfee4b741db5ba744fef75d5dca094208ed5b00d682",
        derivedSymbols: ["enum ModelDownloader", "static func downloadModel", "static func fetchModel"]
    ),
    .init(
        path: "Model/ModelManager.swift",
        legacySHA256: "24b73c4993bba9f271e6ac6b991fd409a7bf13b2c619a509b0a31f3245594870",
        runtimeSHA256: "69352f2209b50329093c8cfc35b1d26ccdb6095f21df3c379f769286be08ac0d",
        derivedSymbols: ["enum ModelManager"]
    ),
    .init(
        path: "Model/ModelPaths.swift",
        legacySHA256: "6a9d06eccae50a263918f02d20db2c080c283bc1a39091b43aced760dd61b970",
        runtimeSHA256: "ee60a32027ad95d701f0e5a025b77825a9e0f45edd9ebdabf58778afc653608b",
        derivedSymbols: ["enum ModelPaths", "static func getModelDirectory", "static func removeModel"]
    ),
    .init(
        // legacySHA256 updated 2026-11-30: the configurable model idle timeout
        // (SWAMA_MODEL_IDLE_TIMEOUT_SECONDS / serve --idle-timeout) was added to the legacy
        // copy only. SwamaRuntime's copy is untouched, so only the legacy side moves.
        // Updated again 2026-12-05: per-model idle timeouts (SWAMA_MODEL_IDLE_TIMEOUTS /
        // serve --idle-timeout-for), again legacy copy only.
        path: "Model/ModelPool.swift",
        legacySHA256: "8034106893c822128a2b9977472e0459e24d0695182071364c12190b409e5f08",
        runtimeSHA256: "e9eb9df67f27f420f10454d55eb062b761f548e49eeed26828b14dffc1c9a8b0",
        derivedSymbols: [
            "actor ModelPool",
            "func run<",
            "func runEmbeddingWithConcurrencyControl",
            "func clearCache",
            "func remove",
            "func finishLoad",
            "func evictModel"
        ]
    ),
    .init(
        // legacySHA256 updated 2026-09-12 (local/sync-2026-09-12): DRY-processor injection and
        // disk (L2) checkpoint scheduling (local commits 521a29e, 38bf2d8, carried forward in
        // the upstream sync) were added to the legacy copy only. SwamaRuntime's copy is
        // untouched, so only the legacy side moves. All three derived symbols are still present.
        // Hashes re-pinned 2026-12-21 (engine sync onto upstream/main 0f44cf6): upstream's tool and
        // reasoning-event changes merged with the local DRY path in the legacy copy.
        path: "Model/ModelRunner.swift",
        legacySHA256: "8a3315eb8464757b9716180872424c817c3cb94ca3ed99854deaa3d1a39df3cb",
        runtimeSHA256: "0335f3d220f07402b3386b64917b26b005301bbcd6abadc891907f007a1092d9",
        derivedSymbols: ["actor ModelRunner", "struct ChatRunResult", "func runChat"]
    ),
    // Model/PromptCacheStore.swift intentionally dropped from this lineage 2026-09-12
    // (local/sync-2026-09-12): the legacy copy now carries the per-model LRU generalization
    // (local commit 80704f7) on top of upstream's epoch/kvConfig hardening (PR #123's review
    // round, commit a93b209) -- `checkout`/`checkoutOrCurrentEpoch` no longer exist there,
    // replaced by the LRU-aware `takeBestMatch`, so this file has permanently diverged from
    // SwamaRuntime's copy rather than merely drifted in hash. See
    // claude/specs/settings/status.md's 2026-09-12 entries in the paired-product-design repo.
    .init(
        path: "Model/StreamingDetokenizer.swift",
        legacySHA256: "03ab47960c87c34da70d6fc2fab9c88d2e3b6726af86c15473f8472079e29b9d",
        runtimeSHA256: "b0fb921ebd73475808a30aafc9a4a21f1b89fb3cce6580b2fb740b4a94fc0fdf",
        derivedSymbols: ["struct StreamingDetokenizer"]
    ),
    .init(
        path: "Model/TerminalUI/ProgressBar.swift",
        legacySHA256: "d3698593bdac3abfb6ee6f7a1b0970d69f46baf3aa369c60e9ba119f49ae7354",
        runtimeSHA256: "d3698593bdac3abfb6ee6f7a1b0970d69f46baf3aa369c60e9ba119f49ae7354",
        derivedSymbols: ["class ProgressBar"]
    ),
    .init(
        path: "Model/TokenizerCache.swift",
        legacySHA256: "e7743b4db4b67f5e70463e14d63356e36f12b2566cf7d7cac69db5558763cafc",
        runtimeSHA256: "e7743b4db4b67f5e70463e14d63356e36f12b2566cf7d7cac69db5558763cafc",
        derivedSymbols: ["final class TokenizerCache", "func load", "func purge"]
    ),
]
