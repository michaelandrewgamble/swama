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

    private static let cliOverride = Mutex<Int?>(nil)
}
