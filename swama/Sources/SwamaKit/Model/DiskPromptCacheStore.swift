//
//  DiskPromptCacheStore.swift
//  SwamaKit
//
//  L2 (disk) layer under `PromptCacheStore`'s in-memory L1 slots: periodically checkpoints a
//  model's prompt/KV-cache state to a safetensors file so a restart or an L1 eviction doesn't
//  force a full prefill on the next request for a conversation that was already warm. See
//  claude/specs/prompt-cache/plan.md ("Phase 3 (approved 2026-08-18)") for the design this
//  implements.
//
//  Entirely inert (zero filesystem access, `isEnabled == false`) unless constructed -- or later
//  `configure(directory:)`d -- with a non-nil directory. See `DiskPromptCacheConfig` for how that
//  directory is resolved from the `serve` CLI's `--prompt-cache-dir` / `SWAMA_PROMPT_CACHE_DIR`.
//
//  2026-09-12 sync merge note: the original (local commit 38bf2d8) fingerprinted only
//  `maxKVSize`. Upstream's PR #123 review round (commit a93b209) found the equivalent gap in the
//  in-memory L1 store -- a slot could be reused across a `kvBits`/`kvGroupSize`/
//  `quantizedKVStart` change -- and fixed it there with `PromptCacheKVConfig`. This file now
//  fingerprints on the same `PromptCacheKVConfig` for L1/L2 parity, so the disk layer cannot
//  reintroduce the class of bug the memory layer was just hardened against. `resolve` returns a
//  local `DiskPromptCacheHit` rather than a `PromptCacheResolution` directly: this store has no
//  way to mint a `PromptCacheEpoch` (that counter belongs to `PromptCacheStore`, L1's own state),
//  so `ModelRunner` wraps a hit using the epoch it already captured for the L1 `no_slot` miss that
//  triggered this consultation in the first place.
//
//  NOTE on file layout stability (parity target: LM Studio's mlx-engine disk checkpoints):
//  the exact manifest schema and checkpoint-granularity policy here are this project's own
//  choices, not a spec pulled from upstream -- mlx-lm's own disk-cache support (tracked as
//  mlx-lm#1405 at the time this was written) had not merged, so there was nothing to match
//  exactly. The *mechanism* (safetensors checkpoints keyed by a manifest, longest-prefix restore,
//  LRU eviction) is stable; the on-disk shape may need to change if/when mlx-lm's own convention
//  lands, since this format is not currently required to interoperate with anything else on disk.
//

import Foundation
@preconcurrency import MLXLMCommon
import OSLog

private let diskPromptCacheLogger: Logger = .init(subsystem: "SwamaKit", category: "DiskPromptCacheStore")

// MARK: - DiskPromptCacheManifestEntry

/// One persisted checkpoint's bookkeeping, kept in `manifest.json` alongside the directory of
/// `<id>.safetensors` files. `tokens` is duplicated here (it is also embedded in the
/// safetensors file's own metadata, written independently) so longest-prefix matching over every
/// entry for a model can run entirely in memory, without opening any file, until a single winning
/// candidate is actually loaded -- and so a manifest/file disagreement is itself detectable as
/// corruption at load time.
struct DiskPromptCacheManifestEntry: Codable, Sendable, Equatable {
    var id: String
    var modelName: String
    var maxKVSize: Int
    var kvBits: Int?
    var kvGroupSize: Int
    var quantizedKVStart: Int
    var formatVersion: Int
    var tokens: [Int]
    var lastUsed: Date

    var kvConfig: PromptCacheKVConfig {
        PromptCacheKVConfig(
            maxKVSize: maxKVSize, kvBits: kvBits, kvGroupSize: kvGroupSize, quantizedKVStart: quantizedKVStart
        )
    }
}

// MARK: - DiskPromptCacheHit

/// A usable disk-restored cache, already trimmed to `matchedLength`. Deliberately not a
/// `PromptCacheResolution` -- this store cannot mint a `PromptCacheEpoch` (see the file header) --
/// so `ModelRunner` wraps this into `.reuse(..., source: .disk, epoch:)` using the epoch it
/// already captured for the L1 `no_slot` miss.
struct DiskPromptCacheHit: @unchecked Sendable {
    let matchedLength: Int
    let cache: [KVCache]
    let reason: PromptCacheMissReason?
}

// MARK: - DiskPromptCacheStore

/// L2 prompt/KV-cache persistence: `<dir>/manifest.json` plus one `<uuid>.safetensors` file per
/// checkpoint. An actor, so every manifest read/write serializes through it regardless of what
/// concurrency exists above it -- `ModelPool` already serializes inference per model name, but
/// this makes no assumption about that (per the plan's "an actor is fine").
///
/// A single growing conversation occupies exactly one manifest entry: `checkpointIfNeeded`
/// extends (overwrites in place) the existing entry whose recorded tokens are a prefix of the new
/// tokens, rather than appending a new row every time it fires. Distinct conversations -- or the
/// same conversation continued after a mid-history edit -- get their own entries, and the LRU cap
/// applies across all of them (and across models) globally.
public actor DiskPromptCacheStore {
    // MARK: Lifecycle

    /// - Parameters:
    ///   - directory: where `manifest.json` and checkpoint files live. `nil` disables the store
    ///     entirely -- every method below becomes a no-op that never touches the filesystem.
    ///   - cap: maximum manifest entries kept (across all models); the oldest-by-`lastUsed` is
    ///     evicted, and its file deleted, whenever a write would exceed this.
    public init(directory: URL?, cap: Int = 8) {
        self.directory = directory
        self.cap = cap
    }

    // MARK: Public

    /// Process-wide singleton, constructed inert (`directory == nil`). `serve` calls
    /// `configure(directory:)` once at startup with the resolved `--prompt-cache-dir` /
    /// `SWAMA_PROMPT_CACHE_DIR`; if neither is set the directory stays `nil` and this store never
    /// touches the filesystem for the lifetime of the process.
    public static let shared = DiskPromptCacheStore(directory: nil)

    /// The on-disk format version embedded in every checkpoint's metadata. Bump whenever the
    /// safetensors metadata schema below changes incompatibly; a mismatch on read is treated
    /// exactly like a corrupt file -- deleted, logged, fall through to full prefill.
    public static let formatVersion = 2

    /// Minimum token-count growth since a conversation's last persisted checkpoint before writing
    /// a new one. Bounds write amplification: mlx-swift-lm's KV state is roughly 144 KiB/token
    /// for a Qwen3-4B-class model (see plan.md), so writing on every turn would mean rewriting a
    /// multi-hundred-MB file per turn on a long conversation.
    public static let checkpointGranularity = 256

    /// Whether this instance was constructed/configured with a directory. `false` means every
    /// other method is already a guaranteed no-op; callers use this to skip even the `await` when
    /// the feature is off, so a disabled store never allocates so much as a Task.
    public var isEnabled: Bool { directory != nil }

    /// Re-points this store at a new directory (or disables it, if `nil`), discarding any
    /// in-memory manifest state so it is re-read (or left empty) from the new location on next
    /// use. Used once, at `serve` startup, to apply the resolved CLI/env configuration to the
    /// shared singleton -- never called mid-request.
    public func configure(directory: URL?) {
        self.directory = directory
        manifest = []
        manifestLoaded = false
    }

    /// Attempts to reuse a persisted checkpoint for `modelName` against `newTokens`: the manifest
    /// entry for this model and `kvConfig` with the longest common token-prefix, loaded and
    /// trimmed exactly like an in-memory (L1) hit -- same iterator-needs->=1-token cap, same
    /// `.partialMismatch` labeling when the match is shorter than the whole entry.
    ///
    /// Returns `nil` when disabled, when no entry matches at all, or when the winning candidate
    /// fails to load or its own metadata doesn't check out against the manifest -- in every one
    /// of those failure cases the bad entry (if any) is deleted and logged, and the caller falls
    /// through to a full prefill exactly as if this store didn't exist. A disk-cache problem must
    /// never fail the request.
    func resolve(modelName: String, newTokens: [Int], kvConfig: PromptCacheKVConfig) -> DiskPromptCacheHit? {
        guard let directory else {
            return nil
        }
        ensureManifestLoaded(directory: directory)

        guard let (entry, _) = bestMatch(modelName: modelName, kvConfig: kvConfig, tokens: newTokens) else {
            return nil
        }

        let fileURL = safetensorsURL(for: entry.id, in: directory)
        let loaded: ([KVCache], [String: String])
        do {
            loaded = try loadPromptCache(url: fileURL)
        }
        catch {
            diskPromptCacheLogger.error(
                "prompt_cache disk load failed id=\(entry.id, privacy: .public) model=\(modelName, privacy: .public) error=\(String(describing: error), privacy: .public)"
            )
            deleteEntry(id: entry.id, directory: directory)
            persistManifest(directory: directory)
            return nil
        }
        let (cache, metadata) = loaded

        guard
            metadata["model"] == modelName,
            metadata["maxKVSize"] == String(kvConfig.maxKVSize),
            metadata["kvBits"] == Self.encodeOptionalInt(kvConfig.kvBits),
            metadata["kvGroupSize"] == String(kvConfig.kvGroupSize),
            metadata["quantizedKVStart"] == String(kvConfig.quantizedKVStart),
            metadata["version"] == String(Self.formatVersion),
            let tokensField = metadata["tokens"],
            let loadedTokens = Self.decodeTokens(tokensField),
            loadedTokens == entry.tokens,
            promptCacheIsReusable(cache)
        else {
            diskPromptCacheLogger.error(
                "prompt_cache disk metadata mismatch id=\(entry.id, privacy: .public) model=\(modelName, privacy: .public)"
            )
            deleteEntry(id: entry.id, directory: directory)
            persistManifest(directory: directory)
            return nil
        }

        let matched = promptCacheLongestCommonPrefix(loadedTokens, newTokens)
        guard matched > 0 else {
            // Unreachable in practice (bestMatch already required matched > 0 against the
            // manifest's own copy of these same tokens); kept as an assert-don't-assume guard
            // rather than a force-unwrap of that assumption.
            return nil
        }
        let trimTarget = min(matched, max(newTokens.count - 1, 0))
        for layer in cache {
            layer.trim(layer.offset - trimTarget)
        }

        touchEntry(id: entry.id)
        persistManifest(directory: directory)

        let reason: PromptCacheMissReason? = matched < loadedTokens.count ? .partialMismatch : nil
        return DiskPromptCacheHit(matchedLength: trimTarget, cache: cache, reason: reason)
    }

    /// Persists `slot.cache` as a checkpoint for `modelName`, but only when `slot.tokens.count` has
    /// grown by at least `checkpointGranularity` since the last checkpoint that covers this same
    /// conversation (the existing manifest entry, if any, whose tokens are an exact prefix of
    /// `slot.tokens`). That existing entry's file is overwritten in place (same id) rather than
    /// adding a new manifest row, so one growing conversation occupies a single LRU slot, not one
    /// per checkpoint. A brand-new conversation (no existing continuation) is measured against a
    /// baseline of 0, so it isn't checkpointed until it is itself at least `checkpointGranularity`
    /// tokens long.
    ///
    /// - Parameter slot: takes the same `@unchecked Sendable` shape `PromptCacheStore` itself
    ///   uses (`PromptCacheSlot`) purely so `[KVCache]` can cross into this actor-isolated method
    ///   without Swift's sending-parameter check on a bare, non-Sendable `[KVCache]` -- not
    ///   because this is an L1 slot. `slot.cache` must already be an independent copy the caller
    ///   made *before* handing the live cache back to any slot a subsequent request could check
    ///   out and mutate: this method (and the detached Task it typically runs inside) may read
    ///   from it for as long as the write takes, and must never race a concurrent mutation of
    ///   state it doesn't own. See `ModelRunner`'s write-path for where that copy is made,
    ///   synchronously, before this is ever called off-path.
    ///
    /// No-op (never touches the filesystem) when disabled, and never throws -- a write failure is
    /// logged and nothing else changes; the caller's live path is unaffected either way, since
    /// this only ever runs off the response path.
    func checkpointIfNeeded(modelName: String, slot: PromptCacheSlot) {
        guard let directory else {
            return
        }
        ensureManifestLoaded(directory: directory)

        let tokens = slot.tokens
        let cache = slot.cache
        let kvConfig = slot.kvConfig

        // Assert-don't-assume: the caller (ModelRunner, right after a clean L1 store) already
        // guarantees only non-rotated, trimmable state reaches here. The failure mode of
        // persisting a rotated/untrimmable state anyway is silent corruption on the next restore,
        // not merely wasted latency, so this is re-checked rather than trusted.
        guard promptCacheIsReusable(cache) else {
            diskPromptCacheLogger.error(
                "prompt_cache disk checkpoint skipped (not reusable, should be unreachable) model=\(modelName, privacy: .public)"
            )
            return
        }

        let continuation = continuationEntry(modelName: modelName, kvConfig: kvConfig, tokens: tokens)
        let baseline = continuation?.tokens.count ?? 0
        guard tokens.count - baseline >= Self.checkpointGranularity else {
            return
        }

        let id = continuation?.id ?? UUID().uuidString
        let finalURL = safetensorsURL(for: id, in: directory)
        // Must still end in ".safetensors" -- `savePromptCache` dispatches on `url.pathExtension`
        // and throws `unknownExtension` for anything else, so the "temp" part of the name has to
        // go *before* the extension, not after it.
        let tmpURL = directory.appendingPathComponent("\(id).tmp-\(UUID().uuidString).safetensors")

        do {
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            let metadata: [String: String] = [
                "model": modelName,
                "maxKVSize": String(kvConfig.maxKVSize),
                "kvBits": Self.encodeOptionalInt(kvConfig.kvBits),
                "kvGroupSize": String(kvConfig.kvGroupSize),
                "quantizedKVStart": String(kvConfig.quantizedKVStart),
                "version": String(Self.formatVersion),
                "tokens": Self.encodeTokens(tokens)
            ]
            try savePromptCache(url: tmpURL, cache: cache, metadata: metadata)
            if FileManager.default.fileExists(atPath: finalURL.path) {
                try FileManager.default.removeItem(at: finalURL)
            }
            try FileManager.default.moveItem(at: tmpURL, to: finalURL)
        }
        catch {
            try? FileManager.default.removeItem(at: tmpURL)
            diskPromptCacheLogger.error(
                "prompt_cache disk checkpoint write failed model=\(modelName, privacy: .public) error=\(String(describing: error), privacy: .public)"
            )
            return
        }

        upsertEntry(id: id, modelName: modelName, kvConfig: kvConfig, tokens: tokens)
        evictOverCapIfNeeded(directory: directory)
        persistManifest(directory: directory)
    }

    /// Read-only snapshot of the current manifest, for diagnostics and tests. Loads the manifest
    /// on first access (the same lazy path every other method uses) but never writes.
    func manifestSnapshot() -> [DiskPromptCacheManifestEntry] {
        guard let directory else {
            return []
        }
        ensureManifestLoaded(directory: directory)
        return manifest
    }

    // MARK: Private

    private var directory: URL?
    private let cap: Int
    private var manifest: [DiskPromptCacheManifestEntry] = []
    private var manifestLoaded = false

    private func safetensorsURL(for id: String, in directory: URL) -> URL {
        directory.appendingPathComponent("\(id).safetensors")
    }

    /// Loads `manifest.json` once (idempotent per `configure`/init). A missing file means an
    /// empty store (first run); a present-but-corrupt file is logged and treated the same way --
    /// never crashes, never propagates the parse error, just starts fresh.
    private func ensureManifestLoaded(directory: URL) {
        guard !manifestLoaded else {
            return
        }
        manifestLoaded = true

        let url = directory.appendingPathComponent("manifest.json")
        guard let data = try? Data(contentsOf: url), !data.isEmpty else {
            manifest = []
            return
        }
        guard let decoded = try? JSONDecoder().decode([DiskPromptCacheManifestEntry].self, from: data) else {
            diskPromptCacheLogger.error(
                "prompt_cache disk manifest corrupt at \(url.path, privacy: .public); starting fresh"
            )
            manifest = []
            return
        }
        manifest = decoded
    }

    /// Atomic write (`Data.write(options: .atomic)` writes to a temp file next to the destination
    /// and renames, exactly like the manual temp+rename this store does for safetensors files,
    /// which have no such built-in option).
    private func persistManifest(directory: URL) {
        do {
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            let data = try JSONEncoder().encode(manifest)
            try data.write(to: directory.appendingPathComponent("manifest.json"), options: .atomic)
        }
        catch {
            diskPromptCacheLogger.error(
                "prompt_cache disk manifest write failed: \(String(describing: error), privacy: .public)"
            )
        }
    }

    /// The existing entry (for this model and `kvConfig`) whose recorded tokens are an exact
    /// prefix of `tokens` -- i.e. this checkpoint extends it, rather than being a different
    /// conversation that merely happens to share a partial prefix. `nil` means `tokens` starts a
    /// new conversation as far as the manifest is concerned.
    private func continuationEntry(
        modelName: String, kvConfig: PromptCacheKVConfig, tokens: [Int]
    ) -> DiskPromptCacheManifestEntry? {
        manifest
            .filter { $0.modelName == modelName && $0.kvConfig == kvConfig }
            .filter { entry in
                !entry.tokens.isEmpty
                    && promptCacheLongestCommonPrefix(entry.tokens, tokens) == entry.tokens.count
            }
            .max { $0.tokens.count < $1.tokens.count }
    }

    /// The entry (for this model and `kvConfig`) with the longest common token-prefix with
    /// `tokens`, regardless of direction -- unlike `continuationEntry`, a partial match (a
    /// mid-history edit relative to what's on disk) still counts, exactly like L1's
    /// `resolvePromptCacheReuse`.
    private func bestMatch(
        modelName: String, kvConfig: PromptCacheKVConfig, tokens: [Int]
    ) -> (entry: DiskPromptCacheManifestEntry, matched: Int)? {
        manifest
            .filter { $0.modelName == modelName && $0.kvConfig == kvConfig }
            .compactMap { entry -> (DiskPromptCacheManifestEntry, Int)? in
                let matched = promptCacheLongestCommonPrefix(entry.tokens, tokens)
                return matched > 0 ? (entry, matched) : nil
            }
            .max { $0.1 < $1.1 }
    }

    private func upsertEntry(id: String, modelName: String, kvConfig: PromptCacheKVConfig, tokens: [Int]) {
        let now = Date()
        if let index = manifest.firstIndex(where: { $0.id == id }) {
            manifest[index].tokens = tokens
            manifest[index].lastUsed = now
        }
        else {
            manifest.append(
                DiskPromptCacheManifestEntry(
                    id: id, modelName: modelName,
                    maxKVSize: kvConfig.maxKVSize, kvBits: kvConfig.kvBits,
                    kvGroupSize: kvConfig.kvGroupSize, quantizedKVStart: kvConfig.quantizedKVStart,
                    formatVersion: Self.formatVersion, tokens: tokens, lastUsed: now
                )
            )
        }
    }

    private func touchEntry(id: String) {
        if let index = manifest.firstIndex(where: { $0.id == id }) {
            manifest[index].lastUsed = Date()
        }
    }

    private func deleteEntry(id: String, directory: URL) {
        manifest.removeAll { $0.id == id }
        try? FileManager.default.removeItem(at: safetensorsURL(for: id, in: directory))
    }

    private func evictOverCapIfNeeded(directory: URL) {
        guard manifest.count > cap else {
            return
        }
        let oldestFirst = manifest.sorted { $0.lastUsed < $1.lastUsed }
        for entry in oldestFirst.prefix(manifest.count - cap) {
            deleteEntry(id: entry.id, directory: directory)
        }
    }

    private static func encodeTokens(_ tokens: [Int]) -> String {
        guard let data = try? JSONEncoder().encode(tokens), let string = String(data: data, encoding: .utf8) else {
            return "[]"
        }
        return string
    }

    private static func decodeTokens(_ string: String) -> [Int]? {
        guard let data = string.data(using: .utf8) else {
            return nil
        }
        return try? JSONDecoder().decode([Int].self, from: data)
    }

    /// `kvBits` metadata values must round-trip through the safetensors string-metadata dict
    /// exactly, including the unset case -- a bare "nil"/absent-key encoding would collide with a
    /// legitimately-absent-and-therefore-`nil` request on the read side, which is exactly the
    /// ambiguity a fingerprint field must not have.
    private static func encodeOptionalInt(_ value: Int?) -> String {
        value.map(String.init) ?? "nil"
    }
}
