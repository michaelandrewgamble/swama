@testable import SwamaKit
import Testing

// MARK: - ModelIdleTimeoutConfigTests
//
// `ModelPool` has no seam for observing its actual eviction timer deterministically (idle time
// is measured against the real wall clock, and the only test seams that exist --
// `cacheContainerForTesting` / `evictModelForTesting` -- don't populate `modelUsageInfo`, so
// there's no fast, non-sleeping way to drive `getIdleModels()`'s private gating logic from a
// test). This instead focuses on `ModelIdleTimeoutConfig.resolveSeconds`, the pure parsing/
// precedence function `ModelPool.init()` calls exactly once -- fast, deterministic coverage of
// the actual defect surface (flag-beats-env-beats-default, and `0`/negative handling).
@Suite("ModelIdleTimeoutConfig resolves CLI override, env var, and default in order", .serialized)
struct ModelIdleTimeoutConfigTests {
    @Test func defaultsTo300SecondsWithNoOverrideAndNoEnv() {
        ModelIdleTimeoutConfig.setOverride(nil)
        defer { ModelIdleTimeoutConfig.setOverride(nil) }

        #expect(ModelIdleTimeoutConfig.resolveSeconds(environment: [:]) == 300)
        #expect(ModelIdleTimeoutConfig.resolveSeconds(environment: [:]) == ModelIdleTimeoutConfig.defaultSeconds)
    }

    @Test func envVarWinsOverDefault() {
        ModelIdleTimeoutConfig.setOverride(nil)
        defer { ModelIdleTimeoutConfig.setOverride(nil) }

        let env = ["SWAMA_MODEL_IDLE_TIMEOUT_SECONDS": "120"]
        #expect(ModelIdleTimeoutConfig.resolveSeconds(environment: env) == 120)
    }

    @Test func cliOverrideWinsOverEnvVar() {
        ModelIdleTimeoutConfig.setOverride(45)
        defer { ModelIdleTimeoutConfig.setOverride(nil) }

        let env = ["SWAMA_MODEL_IDLE_TIMEOUT_SECONDS": "120"]
        #expect(ModelIdleTimeoutConfig.resolveSeconds(environment: env) == 45)
    }

    @Test func zeroMeansNeverEvictAndSurvivesFromEitherSource() {
        defer { ModelIdleTimeoutConfig.setOverride(nil) }

        ModelIdleTimeoutConfig.setOverride(0)
        #expect(ModelIdleTimeoutConfig.resolveSeconds(environment: [:]) == 0)

        ModelIdleTimeoutConfig.setOverride(nil)
        #expect(ModelIdleTimeoutConfig.resolveSeconds(environment: ["SWAMA_MODEL_IDLE_TIMEOUT_SECONDS": "0"]) == 0)
    }

    @Test func negativeOverrideClampsToZeroRatherThanGoingNegative() {
        ModelIdleTimeoutConfig.setOverride(-5)
        defer { ModelIdleTimeoutConfig.setOverride(nil) }

        #expect(ModelIdleTimeoutConfig.resolveSeconds(environment: [:]) == 0)
    }

    @Test func unparseableEnvValueFallsThroughToDefault() {
        ModelIdleTimeoutConfig.setOverride(nil)
        defer { ModelIdleTimeoutConfig.setOverride(nil) }

        let env = ["SWAMA_MODEL_IDLE_TIMEOUT_SECONDS": "not-a-number"]
        #expect(ModelIdleTimeoutConfig.resolveSeconds(environment: env) == ModelIdleTimeoutConfig.defaultSeconds)
    }
}
