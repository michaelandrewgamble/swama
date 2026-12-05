import Foundation
import Synchronization

/// Resolves how long an idle model may sit resident in `ModelPool` before the periodic
/// eviction sweep unloads it (`ModelPool.performPeriodicMemoryCleanup`).
///
/// Precedence mirrors `PromptCacheConfig.slotsPerModel`: the `serve --idle-timeout` CLI value
/// (set via `setOverride`) wins if present, else `SWAMA_MODEL_IDLE_TIMEOUT_SECONDS`, else
/// `defaultSeconds` -- today's hard-coded 5 minutes, unchanged. `0` means "never evict on idle".
///
/// Unlike `PromptCacheConfig`'s per-access properties, `ModelPool.init()` calls
/// `resolveSeconds()` exactly once and caches the result for that pool's lifetime, so the override
/// must be set (by `serve`, at CLI startup) before `ModelPool.shared` is first touched.
///
/// Per-model overrides: `SWAMA_MODEL_IDLE_TIMEOUTS` (comma-separated `model=seconds`, e.g.
/// `mlx-community/Qwen3.5-27B-4bit=600,qwen3.5-9b=1800`) and the repeatable
/// `serve --idle-timeout-for model=seconds` (a flag entry beats an env entry for the same model)
/// give individual models their own timeout; models without one use the global value above.
/// Each entry is split on its LAST `=`, names and values are trimmed, negative seconds clamp to
/// `0` (never evict that model), and malformed entries are skipped and reported in
/// `ModelIdleTimeoutOverrides.malformed`. A model name may be an alias (`qwen3.5-27b`): it is run
/// through `ModelAliasResolver`, because that is how the server resolves a request's model before
/// it reaches `ModelPool`, which keys its models by the resolved name. Matching against that
/// name is otherwise exact (case-sensitive), so use the full repo id for non-alias models.
public enum ModelIdleTimeoutConfig {
    /// Default idle timeout in seconds when neither the CLI flag nor the environment variable
    /// sets one. Matches `ModelPool`'s previous hard-coded `maxIdleTime`.
    public static let defaultSeconds = 5 * 60

    /// Applies the `serve --idle-timeout` CLI option. Called once at `serve` startup, before
    /// `ModelPool` is first touched. `nil` clears back to env/default resolution.
    public static func setOverride(_ seconds: Int?) {
        cliOverride.withLock { $0 = seconds }
    }

    /// Resolves the effective idle timeout in seconds: the CLI override if `serve` set one, else
    /// `SWAMA_MODEL_IDLE_TIMEOUT_SECONDS` (an unparseable or absent value falls through), else
    /// `defaultSeconds`. Negative values clamp to `0` (never evict).
    public static func resolveSeconds(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Int {
        if let override = cliOverride.withLock({ $0 }) {
            return max(0, override)
        }
        if let raw = environment["SWAMA_MODEL_IDLE_TIMEOUT_SECONDS"], let parsed = Int(raw) {
            return max(0, parsed)
        }
        return defaultSeconds
    }

    /// Applies the repeatable `serve --idle-timeout-for model=seconds` option. Called once at
    /// `serve` startup, before `ModelPool` is first touched. An empty array clears it.
    public static func setModelOverrides(_ entries: [String]) {
        cliModelEntries.withLock { $0 = entries }
    }

    /// Resolves the per-model idle timeouts (seconds, keyed by resolved model name): entries from
    /// `SWAMA_MODEL_IDLE_TIMEOUTS`, then entries from `serve --idle-timeout-for`, which win for
    /// the same model. A `0` value means "never evict this model", even when the global timeout is
    /// positive; a positive value evicts the model after that long even when the global timeout is `0`.
    public static func resolveModelOverrides(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> ModelIdleTimeoutOverrides {
        var result = ModelIdleTimeoutOverrides()
        if let raw = environment["SWAMA_MODEL_IDLE_TIMEOUTS"] {
            result.merge(parseOverrides(raw))
        }
        for entry in cliModelEntries.withLock({ $0 }) {
            result.merge(parseOverrides(entry))
        }
        return result
    }

    /// Parses one comma-separated `model=seconds` list. Each entry splits on its last `=`; empty
    /// entries are skipped silently, other unparseable ones land in `malformed`. A repeated
    /// model keeps its last value.
    static func parseOverrides(_ raw: String) -> ModelIdleTimeoutOverrides {
        var result = ModelIdleTimeoutOverrides()
        for piece in raw.split(separator: ",") {
            let entry = piece.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !entry.isEmpty else {
                continue
            }
            guard
                let separator = entry.lastIndex(of: "="),
                case let name = entry[..<separator].trimmingCharacters(in: .whitespacesAndNewlines),
                !name.isEmpty,
                let seconds = Int(entry[entry.index(after: separator)...].trimmingCharacters(in: .whitespacesAndNewlines))
            else {
                result.malformed.append(entry)
                continue
            }
            result.seconds[ModelAliasResolver.resolve(name: name)] = max(0, seconds)
        }
        return result
    }

    private static let cliOverride = Mutex<Int?>(nil)
    private static let cliModelEntries = Mutex<[String]>([])
}

// MARK: - ModelIdleTimeoutOverrides

/// Per-model idle timeouts in seconds, keyed by resolved model name, plus the entries that could
/// not be parsed (so the caller can log them once).
public struct ModelIdleTimeoutOverrides: Equatable, Sendable {
    public var seconds: [String: Int] = [:]
    public var malformed: [String] = []

    public init() {}

    mutating func merge(_ other: ModelIdleTimeoutOverrides) {
        seconds.merge(other.seconds) { _, new in new }
        malformed.append(contentsOf: other.malformed)
    }
}
