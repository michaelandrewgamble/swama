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

    // MARK: Per-model overrides (SWAMA_MODEL_IDLE_TIMEOUTS / serve --idle-timeout-for)

    private static let overridesVar = "SWAMA_MODEL_IDLE_TIMEOUTS"

    @Test func perModelOverridesParseCommaSeparatedEntries() {
        ModelIdleTimeoutConfig.setModelOverrides([])
        let env = [Self.overridesVar: "mlx-community/Qwen3.8-27B-4bit-local=600,mlx-community/Arch-Router-1.5B-mlx-8Bit=1800"]

        let result = ModelIdleTimeoutConfig.resolveModelOverrides(environment: env)

        #expect(result.seconds == [
            "mlx-community/Qwen3.8-27B-4bit-local": 600,
            "mlx-community/Arch-Router-1.5B-mlx-8Bit": 1800,
        ])
        #expect(result.malformed.isEmpty)
    }

    @Test func perModelOverridesAbsentMeansNoOverrides() {
        ModelIdleTimeoutConfig.setModelOverrides([])

        let result = ModelIdleTimeoutConfig.resolveModelOverrides(environment: [:])

        #expect(result.seconds.isEmpty)
        #expect(result.malformed.isEmpty)
    }

    @Test func perModelEntrySplitsOnLastEqualsAndTrimsWhitespace() {
        let result = ModelIdleTimeoutConfig.parseOverrides("  org/odd=name = 90 ,\t org/plain\t=\t15  ")

        #expect(result.seconds == ["org/odd=name": 90, "org/plain": 15])
        #expect(result.malformed.isEmpty)
    }

    @Test func malformedPerModelEntriesAreIgnoredAndReported() {
        let result = ModelIdleTimeoutConfig.parseOverrides(
            "no-equals,=600,org/empty-value=,org/not-a-number=soon,org/float=1.5,org/good=60,,"
        )

        #expect(result.seconds == ["org/good": 60])
        #expect(result.malformed == ["no-equals", "=600", "org/empty-value=", "org/not-a-number=soon", "org/float=1.5"])
    }

    @Test func negativePerModelValueClampsToZeroNeverEvict() {
        let result = ModelIdleTimeoutConfig.parseOverrides("org/pinned=-1,org/other=-300")

        #expect(result.seconds == ["org/pinned": 0, "org/other": 0])
    }

    @Test func repeatedModelKeepsLastValue() {
        let result = ModelIdleTimeoutConfig.parseOverrides("org/m=10,org/m=20")

        #expect(result.seconds == ["org/m": 20])
    }

    @Test func aliasInOverrideResolvesToTheFullModelName() {
        let result = ModelIdleTimeoutConfig.parseOverrides("Qwen3.5-27B=600")

        #expect(result.seconds == [ModelAliasResolver.resolve(name: "qwen3.5-27b"): 600])
        #expect(result.seconds["mlx-community/Qwen3.5-27B-4bit"] == 600)
    }

    @Test func nonAliasNamesAreMatchedAsGiven() {
        let result = ModelIdleTimeoutConfig.parseOverrides("MLX-Community/Some-Local-Model=5")

        #expect(result.seconds == ["MLX-Community/Some-Local-Model": 5])
    }

    @Test func cliPerModelEntriesBeatEnvForTheSameModelAndMergeOtherwise() {
        ModelIdleTimeoutConfig.setModelOverrides(["org/a=5", "org/c=7", "bad"])
        defer { ModelIdleTimeoutConfig.setModelOverrides([]) }
        let env = [Self.overridesVar: "org/a=100,org/b=200"]

        let result = ModelIdleTimeoutConfig.resolveModelOverrides(environment: env)

        #expect(result.seconds == ["org/a": 5, "org/b": 200, "org/c": 7])
        #expect(result.malformed == ["bad"])
    }

    @Test func modelsWithoutAnOverrideFallBackToTheGlobalValue() {
        ModelIdleTimeoutConfig.setOverride(nil)
        ModelIdleTimeoutConfig.setModelOverrides([])
        defer { ModelIdleTimeoutConfig.setOverride(nil) }
        let env = [
            "SWAMA_MODEL_IDLE_TIMEOUT_SECONDS": "120",
            Self.overridesVar: "org/special=600",
        ]

        let overrides = ModelIdleTimeoutConfig.resolveModelOverrides(environment: env)

        // This mirrors ModelPool's lookup: `modelMaxIdleTimes[name] ?? maxIdleTime`.
        #expect(overrides.seconds["org/special"] ?? ModelIdleTimeoutConfig.resolveSeconds(environment: env) == 600)
        #expect(overrides.seconds["org/other"] ?? ModelIdleTimeoutConfig.resolveSeconds(environment: env) == 120)
    }

    @Test func positivePerModelOverrideSurvivesGlobalZero() {
        ModelIdleTimeoutConfig.setOverride(0)
        ModelIdleTimeoutConfig.setModelOverrides([])
        defer { ModelIdleTimeoutConfig.setOverride(nil) }
        let env = [Self.overridesVar: "org/evictable=600"]

        #expect(ModelIdleTimeoutConfig.resolveSeconds(environment: env) == 0)
        #expect(ModelIdleTimeoutConfig.resolveModelOverrides(environment: env).seconds == ["org/evictable": 600])
    }
}
