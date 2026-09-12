import Foundation
import Synchronization

/// Configuration for the in-memory prompt/KV-cache on the OpenAI-compatible chat path
/// (longest-common-prefix restore against `PromptCacheStore`, suffix-only prefill).
public enum PromptCacheConfig {
    /// Whether the cache is on at all. On by default. Set `SWAMA_PROMPT_CACHE=0` to force every
    /// request through the uncached full-prefill path -- an escape hatch for A/B latency
    /// comparisons, or to rule out a cache-related issue in the field without a redeploy. The
    /// environment is re-read on every access (rather than cached once at process start) so the
    /// switch can be toggled within a single process, which is also what lets it be exercised
    /// directly in tests; the cost is one dictionary lookup per chat request, not per token.
    public static var isEnabled: Bool {
        ProcessInfo.processInfo.environment["SWAMA_PROMPT_CACHE"] != "0"
    }

    /// Default number of in-memory cache slots kept per model. Two is the minimum that lets a
    /// conversation and one utility generation (a background summarizer, a second interleaved
    /// conversation) each keep their own prefix warm instead of evicting each other every
    /// request.
    public static let defaultSlotsPerModel = 2

    /// Number of in-memory cache slots kept per model: the `--prompt-cache-slots` CLI value when
    /// `serve` set one, else `SWAMA_PROMPT_CACHE_SLOTS`, else `defaultSlotsPerModel`; clamped to
    /// at least 1. Read per use, same as `isEnabled` (and same reasoning).
    public static var slotsPerModel: Int {
        if let override = cliSlotsOverride.withLock({ $0 }) {
            return max(1, override)
        }
        if let raw = ProcessInfo.processInfo.environment["SWAMA_PROMPT_CACHE_SLOTS"],
           let parsed = Int(raw)
        {
            return max(1, parsed)
        }
        return defaultSlotsPerModel
    }

    /// Applies the `--prompt-cache-slots` CLI option. Called once at `serve` startup (mirroring
    /// how `DiskPromptCacheConfig.resolveDirectory(explicit:)` handles `--prompt-cache-dir`);
    /// `nil` clears back to env/default resolution.
    public static func setSlotsPerModelOverride(_ slots: Int?) {
        cliSlotsOverride.withLock { $0 = slots }
    }

    private static let cliSlotsOverride = Mutex<Int?>(nil)
}
