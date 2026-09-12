import Foundation

/// Resolves the on-disk directory for the prompt/KV-cache's L2 persistence layer (see
/// `DiskPromptCacheStore` and claude/specs/prompt-cache/plan.md's "Phase 3" design). `nil` means
/// the feature is entirely disabled -- no manifest is ever read, no checkpoint is ever written.
///
/// An explicit value (the `serve` CLI's `--prompt-cache-dir`) always wins; otherwise this falls
/// back to the `SWAMA_PROMPT_CACHE_DIR` environment variable; otherwise disabled. This mirrors
/// `ContextLimitConfig`'s CLI-flag-beats-env-var precedence, but unlike that config there is no
/// runtime default to fall back to -- disk persistence opts in only when the operator names a
/// directory, since the directory holds recoverable conversation content (prompt tokens and KV
/// state) and is otherwise user-chosen and user-owned.
public enum DiskPromptCacheConfig {
    public static func resolveDirectory(explicit: String?) -> URL? {
        let candidate = (explicit?.isEmpty == false ? explicit : nil)
            ?? ProcessInfo.processInfo.environment["SWAMA_PROMPT_CACHE_DIR"]
        guard let candidate, !candidate.isEmpty else {
            return nil
        }
        return URL(fileURLWithPath: candidate, isDirectory: true)
    }
}
