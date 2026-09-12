//
//  PromptCacheStore.swift
//  SwamaKit
//
//  In-memory prompt/KV-cache used by `ModelRunner.runChat` to avoid re-prefilling the shared
//  prefix of a multi-turn conversation. Each model keeps a small LRU of slots (default 2,
//  `SWAMA_PROMPT_CACHE_SLOTS` / `--prompt-cache-slots`) rather than a single one, so a utility
//  generation on the same model (e.g. a background summarization job with a different prompt
//  prefix) does not evict a live conversation's warm prefix.
//
//  This is a 2026-09-12 sync merge: upstream (Trans-N-ai/swama) rewrote the single-slot v1 store
//  for epoch-versioned invalidation and a full KV-config fingerprint (PR #123 review round,
//  commit a93b209) after this project's own single-slot -> LRU generalization (local commit
//  80704f7) had already shipped against the pre-review v1 shape. This file carries both forward
//  together: `Entry`/`State.slots: [String: [Entry]]`/`takeBestMatch` is the LRU generalization;
//  `PromptCacheEpoch`/`modelEpochs`/`globalEpoch`/`PromptCacheKVConfig` (replacing the old bare
//  `maxKVSize` fingerprint) is upstream's hardening. See claude/specs/prompt-cache/plan.md and
//  claude/specs/prompt-cache-lru/ in the paired-product-design repo for the original designs.
//

import Foundation
@preconcurrency import MLXLMCommon
import OSLog
import Synchronization

private let promptCacheStoreLogger: Logger = .init(subsystem: "SwamaKit", category: "PromptCacheStore")

// MARK: - PromptCacheMissReason

/// Why a request could not reuse cached KV state. Logged on every miss (including a *partial*
/// reuse, which still counts as one for diagnostic purposes -- see `PromptCacheResolution`)
/// so a silently-zero-hit cache is diagnosable rather than looking identical to a working one.
public enum PromptCacheMissReason: String, Sendable {
    /// `SWAMA_PROMPT_CACHE=0`.
    case disabled

    /// No slot exists for this model yet (first request, or every previous slot was dropped by
    /// eviction/memory pressure/cancellation). Also covers a model swap, since slots are keyed
    /// by model name.
    case noSlot = "no_slot"

    /// The request carries image/video content; multimodal requests bypass the cache entirely
    /// (both restore and store), since image embeddings are not represented in the token
    /// sequence a KV cache indexes by.
    case multimodal

    /// The new token sequence shares no prefix at all with any cached one (position 0 already
    /// differs everywhere) -- typically a system-prompt change or an unrelated conversation.
    /// Existing slots are left untouched, so the conversations they belong to stay warm.
    case mismatchAtZero = "mismatch_at_0"

    /// The new token sequence shares a non-empty prefix with the best cached one, but not that
    /// slot's whole cached prefix -- a mid-history edit, or a different conversation that merely
    /// shares an opening (chat-template preamble, common system prompt). The shared prefix is
    /// still reused (causal attention means cache state at position i depends only on
    /// tokens[0..<i], so this remains exact) on a *copy* of the slot's cache, leaving the slot
    /// itself in place for its own conversation's next turn; this reason exists purely to flag
    /// that the reuse was partial.
    case partialMismatch = "partial_mismatch"

    /// Every candidate slot's `KVCache` has rotated (a `RotatingKVCache` at or past `maxSize`)
    /// or is otherwise not trimmable; its layout no longer corresponds to a simple prefix of the
    /// original sequence, so it cannot be reused at all. Rotated slots are dropped on discovery.
    case rotated

    /// Slots exist for this model, but all were built with a different `PromptCacheKVConfig`
    /// than this request wants -- `maxKVSize`, `kvBits`, `kvGroupSize`, or `quantizedKVStart`
    /// differs.
    case kvConfigChanged = "kv_config_changed"

    /// This request's `PromptCacheEpoch` (captured at lookup, or at `currentEpoch` on a miss) no
    /// longer matched the store's current epoch by the time the request tried to check its slot
    /// back in -- `drop(modelName:)` or `dropAll()` ran while this request's generation was
    /// still in flight. The freshly-built or reused-and-trimmed cache this request produced is
    /// discarded rather than resurrecting state the store had already invalidated (see
    /// `PromptCacheEpoch`).
    case invalidated

    /// A cache hit whose reuse would need `FullHistoryLogitProcessor` (a penalty and/or DRY
    /// processor is configured, so the wrapper must re-prime it with the full history) together
    /// with a caller-requested quantized KV cache (`GenerateParameters.kvBits != nil`). The
    /// `TokenIterator` overload that accepts a custom processor hardcodes
    /// `kvBits: nil`/`kvGroupSize: 64`/`quantizedKVStart: 0` and cannot be told otherwise --
    /// those are internal `let`s, set only by the sibling initializer that derives them from
    /// `GenerateParameters`, which does not itself accept a custom processor. Rather than
    /// silently drop the caller's quantization request, `ModelRunner.runChat` declines this
    /// cache hit entirely and falls back to an ordinary, uncached, fully-quantization-correct
    /// prefill for this one request. See `PromptCacheIteratorStrategy.bypass`.
    case kvQuantizationUnsupported = "kv_quantization_unsupported"
}

// MARK: - PromptCacheHitSource

/// Which layer served a `.reuse` resolution -- the in-memory L1 slots (`PromptCacheStore`) or the
/// on-disk L2 checkpoint (`DiskPromptCacheStore`, consulted only after an L1 `no_slot` miss). Kept
/// as a field on `PromptCacheResolution.reuse` rather than a distinct miss-reason-style taxonomy,
/// since a disk hit is otherwise classified exactly like a memory hit (same `matchedLength`/
/// `reason` semantics) -- this is purely a diagnosability tag for the metrics log, so a
/// silently-disk-served request is distinguishable from an in-memory one without changing what
/// "hit" or "partial" mean.
public enum PromptCacheHitSource: String, Sendable {
    case memory
    case disk
}

// MARK: - PromptCacheEpoch

/// A snapshot of `PromptCacheStore`'s invalidation counters, captured up front (at the lookup that
/// produced a `.reuse`, or at `currentEpoch` on a miss) and re-checked at `checkin`.
///
/// This closes the race described on `ModelPool.clearCache()`'s call to `PromptCacheStore
/// .shared.dropAll()`: `ModelPool.run` suspends while an inference is in flight, so
/// `clearCache()`/`remove(modelName:)` can run -- and mutate the store -- while a still-running
/// `ModelRunner` already holds (or is about to build) a slot for the very model being cleared.
/// Without this token, that runner's eventual `checkin` would silently resurrect a slot the store
/// had already dropped, undoing the clear/remove and leaking the resurrected slot's KV memory
/// forever. `checkin` only stores when the token presented still equals the store's current one;
/// otherwise the slot the caller built is simply discarded.
public struct PromptCacheEpoch: Equatable, Sendable {
    fileprivate let global: UInt64
    fileprivate let perModel: UInt64
}

// MARK: - PromptCacheResolution

/// The outcome of trying to reuse a model's prompt cache for one request's token sequence.
///
/// `@unchecked Sendable`: carries `[KVCache]` (see `PromptCacheSlot`); this value is built once
/// per request, handed across a single `container.perform` boundary, and not shared afterward.
enum PromptCacheResolution: @unchecked Sendable {
    /// Reuse the cache starting at `matchedLength` tokens in (already capped so the caller has
    /// at least one suffix token to feed the `TokenIterator`, and already trimmed to that
    /// offset). `reason` is `.partialMismatch` when the match was shorter than the entire
    /// cached prefix, `nil` for a clean full-prefix hit (a plain append). `source` says which
    /// layer served it -- see `PromptCacheHitSource`. `epoch` is the token captured atomically
    /// with the lookup that produced this slot -- carried by the caller all the way through
    /// generation and presented back to `checkin`.
    case reuse(
        matchedLength: Int,
        cache: [KVCache],
        reason: PromptCacheMissReason?,
        source: PromptCacheHitSource,
        epoch: PromptCacheEpoch
    )

    /// No reuse at all; the caller must prefill the full prompt. `epoch` is `nil` for
    /// `.disabled`/`.multimodal`, which never touch the store at all (nothing will ever be
    /// checked in for this request), and otherwise the token captured before generation starts
    /// -- in every other case.
    case miss(reason: PromptCacheMissReason, epoch: PromptCacheEpoch?)
}

// MARK: - PromptCacheKVConfig

/// The KV-cache *layout* a slot's `KVCache` layers were built with -- everything that changes the
/// shape or numeric representation of the cache tensors themselves, as opposed to the token
/// content they represent. A mismatch on any field here means the stored `KVCache` layers are
/// simply the wrong shape/type for this request's iterator to keep appending to, independent of
/// whether the token prefix matches: `maxKVSize` selects `RotatingKVCache` vs `KVCacheSimple` (and
/// its window size), while `kvBits`/`kvGroupSize`/`quantizedKVStart` select whether/when the
/// cache gets transparently swapped for a `QuantizedKVCache` mid-generation (see
/// `maybeQuantizeKVCache`). Compared as a whole struct so a change to any one field -- not just
/// `maxKVSize` -- correctly forces a `.kvConfigChanged` miss rather than reusing a cache whose
/// layout no longer matches what this request's `GenerateParameters` asked for.
public struct PromptCacheKVConfig: Equatable, Sendable {
    public var maxKVSize: Int
    public var kvBits: Int?
    public var kvGroupSize: Int
    public var quantizedKVStart: Int

    public init(maxKVSize: Int, kvBits: Int? = nil, kvGroupSize: Int = 64, quantizedKVStart: Int = 0) {
        self.maxKVSize = maxKVSize
        self.kvBits = kvBits
        self.kvGroupSize = kvGroupSize
        self.quantizedKVStart = quantizedKVStart
    }

    /// Builds a config from `GenerateParameters`, with `maxKVSize` supplied separately since
    /// `ModelRunner.runChat` computes the *effective* value (falling back to the context limit
    /// when the caller left `parameters.maxKVSize` unset) rather than trusting
    /// `parameters.maxKVSize` directly.
    public init(parameters: GenerateParameters, maxKVSize: Int) {
        self.init(
            maxKVSize: maxKVSize,
            kvBits: parameters.kvBits,
            kvGroupSize: parameters.kvGroupSize,
            quantizedKVStart: parameters.quantizedKVStart
        )
    }
}

// MARK: - PromptCacheSlot

/// One cached prompt/KV state: the exact token sequence the cache represents, the live
/// `KVCache` layers (one per model layer), and the `PromptCacheKVConfig` the cache was built with
/// (a mismatch there means the stored layers are the wrong shape/layout, so the cache cannot be
/// reused as-is even if the tokens match).
///
/// `@unchecked Sendable`: `KVCache` is a mutable, non-Sendable MLX type. Safety comes from
/// `PromptCacheStore`'s ownership discipline, not from the type system -- the cache
/// `takeBestMatch` hands out has exactly one owner (the requesting generation): a full-prefix
/// match transfers the slot's own cache out of the store, and a partial match hands out an
/// independent `copy()` while the slot's own cache never leaves (see `PromptCacheStore`).
public struct PromptCacheSlot: @unchecked Sendable {
    public var tokens: [Int]
    public var cache: [KVCache]
    public var kvConfig: PromptCacheKVConfig

    public init(tokens: [Int], cache: [KVCache], kvConfig: PromptCacheKVConfig) {
        self.tokens = tokens
        self.cache = cache
        self.kvConfig = kvConfig
    }
}

// MARK: - PromptCacheBestMatch

/// The atomic outcome of `PromptCacheStore.takeBestMatch` -- either a usable cache (with
/// exclusive ownership, see `PromptCacheSlot`'s ownership note) or which kind of nothing was
/// found, in enough detail for `resolvePromptCacheReuse` to map onto the public miss taxonomy.
/// Every case carries the `PromptCacheEpoch` in force at the instant of the lookup -- captured
/// under the same lock as the slot mutation/inspection, never as a separate read afterward (see
/// `PromptCacheEpoch`).
enum PromptCacheBestMatch: @unchecked Sendable {
    /// The model has no slots at all.
    case noSlots(epoch: PromptCacheEpoch)

    /// Slots exist, but none was built with the requested `PromptCacheKVConfig`.
    case kvConfigMismatch(epoch: PromptCacheEpoch)

    /// Config-matching slots existed but every one had rotated (all were dropped -- a rotated
    /// cache can never serve again). Should be unreachable, since `checkin` refuses rotated
    /// caches; kept per the design's assert-don't-assume rotation guard.
    case rotatedOnly(epoch: PromptCacheEpoch)

    /// Usable slots exist, but the best common prefix with any of them is empty. The slots are
    /// left untouched.
    case noPrefixMatch(epoch: PromptCacheEpoch)

    /// A usable slot matched. `isPartial` means `matchedLength < cachedTokenCount` (the slot
    /// stayed in the store and `cache` is an independent copy); a full match transfers the
    /// slot's own cache and removes the slot (the caller's eventual `checkin` supersedes it).
    case matched(cache: [KVCache], matchedLength: Int, cachedTokenCount: Int, isPartial: Bool, epoch: PromptCacheEpoch)
}

// MARK: - PromptCacheStore

/// A small per-model LRU of prompt/KV-cache slots (see `PromptCacheConfig.slotsPerModel`; default
/// 2), so two prompt families on the same model -- a conversation and a background utility job,
/// or two interleaved conversations -- each keep their own prefix warm instead of evicting each
/// other every request.
///
/// Ownership discipline (what makes cancellation safety free): the cache `takeBestMatch` returns
/// is exclusively the caller's. On a full-prefix match the slot is atomically removed as its
/// cache is handed out, so a caller that hits an error, is cancelled, or decides the resulting
/// cache is unusable simply never calls `checkin`, and the slot stays absent -- there is no way
/// to leave a half-written slot behind. On a partial match the caller gets an independent
/// `KVCache.copy()` and the slot itself never leaves the store, so an abort costs nothing at all
/// (MLX's functional update semantics guarantee mutations through the copy never alias the
/// original). Other slots are never disturbed by either kind of lookup.
///
/// Epoch-versioned invalidation supplements that ownership discipline for the one gap it does not
/// close on its own: `ModelPool.run` suspends while an inference is in flight, so
/// `clearCache()`/`remove(modelName:)` can run -- and drop this model's slots -- while a
/// still-running generation already holds (or is about to build) a slot for it. `checkin` only
/// stores when the `PromptCacheEpoch` presented still matches; see `PromptCacheEpoch`.
///
/// Access is a simple mutex rather than an actor: `ModelPool.run` already serializes inference
/// per model name, so contention is not expected, but the store itself makes no assumption
/// about that -- `takeBestMatch`/`checkin`/`drop` are individually atomic regardless, and the
/// epoch counters live under the same lock as the slots so "is this token still current" and
/// "mutate the slots" can never observe each other torn.
public final class PromptCacheStore: Sendable {
    // MARK: Lifecycle

    /// - Parameter slotsPerModel: fixed slot cap for this instance, or `nil` (the default and
    ///   the production configuration) to read `PromptCacheConfig.slotsPerModel` on every
    ///   `checkin` -- the same read-per-use pattern `PromptCacheConfig.isEnabled` uses, so tests
    ///   can pin a cap without mutating process env. Clamped to at least 1 either way.
    public init(slotsPerModel: Int? = nil) {
        self.slotsPerModelOverride = slotsPerModel
    }

    // MARK: Public

    public static let shared = PromptCacheStore()

    /// Non-destructive snapshot of a model's slots in most-recently-used-first order, for
    /// diagnostics and tests -- does not affect recency or ownership.
    public func peek(modelName: String) -> [PromptCacheSlot] {
        state.withLock { state in
            (state.slots[modelName] ?? [])
                .sorted { $0.lastUsed > $1.lastUsed }
                .map(\.slot)
        }
    }

    /// The `PromptCacheEpoch` in force for `modelName` right now, without touching any slot --
    /// for the disabled/multimodal miss paths, which never call `takeBestMatch` at all but must
    /// still capture nothing (they pass `epoch: nil` and never check in) and for tests.
    public func currentEpoch(modelName: String) -> PromptCacheEpoch {
        state.withLock { $0.currentEpoch(modelName: modelName) }
    }

    /// Stores `slot` for `modelName` after a clean completion, but only if `epoch` still equals
    /// the store's current epoch for `modelName` -- a mismatch means `drop(modelName:)` or
    /// `dropAll()` ran while this slot's generation was in flight, so the slot is dropped on the
    /// floor (releasing its KV arrays) rather than resurrecting state the store had already
    /// invalidated. Updates recency and evicts the least-recently-used slot(s) beyond the
    /// per-model cap. Rotation is the *caller's* store-side concern
    /// (`ModelRunner.storePromptCacheIfReusable` never checks a rotated cache in), and
    /// `takeBestMatch` re-verifies on the way out regardless.
    ///
    /// Redundant entries are collapsed rather than duplicated: if an existing same-config slot's
    /// tokens already cover `slot.tokens` as a prefix (e.g. a verbatim replay of an older,
    /// shorter prompt was served from a partial match of the longer slot), the longer slot is
    /// simply touched and `slot` is not inserted -- it could never serve a request the existing
    /// one couldn't. Conversely, any existing slot whose tokens are a prefix of `slot.tokens` is
    /// superseded and removed.
    ///
    /// Returns whether the slot was actually stored, so the caller can log a rejection (and skip
    /// scheduling a disk checkpoint) for diagnosability.
    @discardableResult
    public func checkin(modelName: String, slot: PromptCacheSlot, epoch: PromptCacheEpoch) -> Bool {
        let cap = max(1, slotsPerModelOverride ?? PromptCacheConfig.slotsPerModel)
        let (stored, ramLogLine): (Bool, String?) = state.withLock { state in
            guard state.currentEpoch(modelName: modelName) == epoch else {
                return (false, nil)
            }

            state.tick += 1
            var entries = state.slots[modelName] ?? []

            if let coveringIndex = entries.firstIndex(where: { entry in
                entry.slot.kvConfig == slot.kvConfig
                    && promptCacheLongestCommonPrefix(entry.slot.tokens, slot.tokens) == slot.tokens.count
            }) {
                entries[coveringIndex].lastUsed = state.tick
                state.slots[modelName] = entries
                return (true, nil)
            }

            entries.removeAll { entry in
                entry.slot.kvConfig == slot.kvConfig
                    && promptCacheLongestCommonPrefix(entry.slot.tokens, slot.tokens) == entry.slot.tokens.count
            }
            entries.append(Entry(slot: slot, lastUsed: state.tick))
            while entries.count > cap {
                if let oldestIndex = entries.indices.min(by: { entries[$0].lastUsed < entries[$1].lastUsed }) {
                    entries.remove(at: oldestIndex)
                }
            }
            state.slots[modelName] = entries

            guard !state.ramLoggedModels.contains(modelName) else {
                return (true, nil)
            }
            state.ramLoggedModels.insert(modelName)
            return (true, Self.ramBoundDescription(modelName: modelName, slot: slot, cap: cap))
        }
        if let ramLogLine {
            promptCacheStoreLogger.info("\(ramLogLine, privacy: .public)")
        }
        return stored
    }

    /// Drops every slot for `modelName` and bumps that model's epoch -- used on model eviction
    /// and under memory pressure, where the cache's underlying weights/buffers are going away
    /// regardless of the slots' content, and available for explicit invalidation elsewhere. The
    /// epoch bump happens unconditionally, even when no slot is currently present, so a
    /// generation that is mid-flight for this model right now is still correctly invalidated
    /// when it tries to check in later.
    public func drop(modelName: String) {
        state.withLock { state in
            _ = state.slots.removeValue(forKey: modelName)
            state.modelEpochs[modelName, default: 0] += 1
        }
    }

    /// Drops every slot for every model and bumps the global epoch -- used when the whole model
    /// cache is cleared. Per-model epoch counters are left untouched (bumping the global epoch
    /// already invalidates every model), and are never reset by this call either.
    public func dropAll() {
        state.withLock { state in
            state.slots.removeAll()
            state.globalEpoch += 1
        }
    }

    // MARK: Internal

    /// Atomically finds the usable slot with the longest common token-prefix with `newTokens`
    /// (ties broken by recency) and hands out a cache for it -- the slot's own cache on a
    /// full-prefix match (removing the slot; the caller's `checkin` supersedes it), an
    /// independent `copy()` on a partial one (the slot stays, and is touched as recently used).
    /// Slots that can never serve again (rotated) are dropped on discovery; everything else is
    /// left exactly as it was, whatever the outcome -- a lookup must never cost an unrelated
    /// conversation its warm prefix. The epoch returned in every case is captured under the same
    /// lock as the rest of the decision (see `PromptCacheEpoch`).
    func takeBestMatch(modelName: String, newTokens: [Int], kvConfig: PromptCacheKVConfig) -> PromptCacheBestMatch {
        state.withLock { state in
            let epoch = state.currentEpoch(modelName: modelName)
            guard var entries = state.slots[modelName], !entries.isEmpty else {
                return .noSlots(epoch: epoch)
            }
            guard entries.contains(where: { $0.slot.kvConfig == kvConfig }) else {
                return .kvConfigMismatch(epoch: epoch)
            }

            entries.removeAll { entry in
                entry.slot.kvConfig == kvConfig && !promptCacheIsReusable(entry.slot.cache)
            }
            state.slots[modelName] = entries
            guard entries.contains(where: { $0.slot.kvConfig == kvConfig }) else {
                return .rotatedOnly(epoch: epoch)
            }

            var bestIndex: Int?
            var bestMatched = 0
            for index in entries.indices where entries[index].slot.kvConfig == kvConfig {
                let matched = promptCacheLongestCommonPrefix(entries[index].slot.tokens, newTokens)
                if matched > bestMatched
                    || (matched == bestMatched && matched > 0
                        && entries[index].lastUsed > entries[bestIndex!].lastUsed)
                {
                    bestIndex = index
                    bestMatched = matched
                }
            }
            guard let bestIndex, bestMatched > 0 else {
                return .noPrefixMatch(epoch: epoch)
            }

            let best = entries[bestIndex]
            state.tick += 1
            if bestMatched == best.slot.tokens.count {
                entries.remove(at: bestIndex)
                state.slots[modelName] = entries
                return .matched(
                    cache: best.slot.cache,
                    matchedLength: bestMatched,
                    cachedTokenCount: best.slot.tokens.count,
                    isPartial: false,
                    epoch: epoch
                )
            }

            entries[bestIndex].lastUsed = state.tick
            state.slots[modelName] = entries
            return .matched(
                cache: best.slot.cache.map { $0.copy() },
                matchedLength: bestMatched,
                cachedTokenCount: best.slot.tokens.count,
                isPartial: true,
                epoch: epoch
            )
        }
    }

    // MARK: Private

    private struct Entry {
        var slot: PromptCacheSlot
        var lastUsed: UInt64
    }

    /// Bundles the slots with the epoch counters that guard them so both live under one lock.
    private struct State {
        var slots: [String: [Entry]] = [:]
        var tick: UInt64 = 0
        var ramLoggedModels: Set<String> = []

        /// Per-model invalidation counters, bumped by `drop(modelName:)`. Deliberately **not**
        /// cleared when a model's slots are removed -- a model with no live slot right now must
        /// still correctly invalidate a write-back a past generation for that model is about to
        /// attempt.
        var modelEpochs: [String: UInt64] = [:]

        /// Global invalidation counter, bumped by `dropAll()`.
        var globalEpoch: UInt64 = 0

        func currentEpoch(modelName: String) -> PromptCacheEpoch {
            PromptCacheEpoch(global: globalEpoch, perModel: modelEpochs[modelName] ?? 0)
        }
    }

    private let state = Mutex<State>(State())
    private let slotsPerModelOverride: Int?

    /// The per-model RAM bound, measured from the first real slot rather than estimated from
    /// model config (the per-token KV size isn't knowable until a model has actually produced
    /// cache state): N slots x maxKVSize tokens x measured bytes/token. Logged once per model;
    /// `serve` prints the formula and slot count at startup. `nbytes` is shape metadata -- this
    /// never forces an MLX eval.
    private static func ramBoundDescription(modelName: String, slot: PromptCacheSlot, cap: Int) -> String? {
        let tokenCount = slot.tokens.count
        guard tokenCount > 0 else {
            return nil
        }
        let stateBytes = slot.cache.reduce(0) { sum, layer in
            sum + layer.state.reduce(0) { $0 + $1.nbytes }
        }
        guard stateBytes > 0 else {
            return nil
        }
        let perTokenBytes = stateBytes / tokenCount
        let boundBytes = cap * slot.kvConfig.maxKVSize * perTokenBytes
        let boundMiB = Double(boundBytes) / (1024 * 1024)
        return String(
            format: "prompt_cache ram_bound model=%@ slots=%d per_token_kv_bytes=%d max_cached_tokens=%d bound=%.0f MiB",
            modelName, cap, perTokenBytes, slot.kvConfig.maxKVSize, boundMiB
        )
    }
}

// MARK: - Pure helpers (free functions for direct unit testing via @testable import)

/// Longest common prefix length of two token sequences.
func promptCacheLongestCommonPrefix(_ a: [Int], _ b: [Int]) -> Int {
    var index = 0
    let limit = min(a.count, b.count)
    while index < limit, a[index] == b[index] {
        index += 1
    }
    return index
}

/// Whether a single cache layer can still be trimmed and treated as an exact prefix of the
/// original sequence. `RotatingKVCache.isTrimmable` already encodes `offset < maxSize`, but the
/// `maxSize` check is repeated explicitly here (rather than trusting `isTrimmable` alone) per
/// the design's "assert, don't assume" rotation guard: the failure mode on getting this wrong is
/// corrupt output, not extra latency.
func promptCacheLayerIsReusable(_ layer: KVCache) -> Bool {
    guard layer.isTrimmable else {
        return false
    }
    if let maxSize = layer.maxSize {
        return layer.offset < maxSize
    }
    return true
}

/// Whether every layer of a cache can still be trimmed and reused.
func promptCacheIsReusable(_ cache: [KVCache]) -> Bool {
    !cache.isEmpty && cache.allSatisfy(promptCacheLayerIsReusable)
}

/// Resolves whether `newTokens` can reuse any of `store`'s slots for `modelName`. A full-prefix
/// match takes ownership of that slot's cache (removing the slot; the caller's eventual `checkin`
/// supersedes it -- and an aborted caller simply never checks in, per the store's ownership
/// discipline). A partial match generates on an independent copy and the matched slot stays warm
/// for its own conversation. Every other slot is untouched in all cases, so a lookup can never
/// cost an unrelated conversation its cached prefix.
///
/// `hasMediaInput` and `!enabled` short-circuit before the store is consulted at all, so a
/// multimodal or cache-disabled request never disturbs any slot, and capture no epoch (nothing
/// will ever be checked in for these).
func resolvePromptCacheReuse(
    enabled: Bool,
    hasMediaInput: Bool,
    modelName: String,
    newTokens: [Int],
    kvConfig: PromptCacheKVConfig,
    store: PromptCacheStore
) -> PromptCacheResolution {
    guard enabled else {
        return .miss(reason: .disabled, epoch: nil)
    }
    guard !hasMediaInput else {
        return .miss(reason: .multimodal, epoch: nil)
    }

    switch store.takeBestMatch(modelName: modelName, newTokens: newTokens, kvConfig: kvConfig) {
    case let .noSlots(epoch):
        return .miss(reason: .noSlot, epoch: epoch)
    case let .kvConfigMismatch(epoch):
        return .miss(reason: .kvConfigChanged, epoch: epoch)
    case let .rotatedOnly(epoch):
        return .miss(reason: .rotated, epoch: epoch)
    case let .noPrefixMatch(epoch):
        return .miss(reason: .mismatchAtZero, epoch: epoch)
    case let .matched(cache, matchedLength, _, isPartial, epoch):
        // The TokenIterator needs at least one prompt token to prime the pump, so a full-prefix
        // match (matchedLength == newTokens.count) still leaves the last token to be fed as the
        // suffix.
        let trimTarget = min(matchedLength, max(newTokens.count - 1, 0))
        for layer in cache {
            layer.trim(layer.offset - trimTarget)
        }
        let reason: PromptCacheMissReason? = isPartial ? .partialMismatch : nil
        return .reuse(matchedLength: trimTarget, cache: cache, reason: reason, source: .memory, epoch: epoch)
    }
}
