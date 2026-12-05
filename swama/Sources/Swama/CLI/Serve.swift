import ArgumentParser
import SwamaKit
import SwamaServer

struct Serve: AsyncParsableCommand {
    static let configuration: CommandConfiguration = .init(
        abstract: "Start the Swama API service (NIO)"
    )

    @Option(name: .long, help: "Host to bind to (default: 0.0.0.0)")
    var host: String = "0.0.0.0"

    @Option(name: .long, help: "Port to bind to (default: from SWAMA_PORT env var or 28100)")
    var port: Int?

    @Option(
        name: .long,
        help: "Directory to persist prompt/KV-cache checkpoints to disk across restarts (default: SWAMA_PROMPT_CACHE_DIR env var, or disabled)."
    )
    var promptCacheDir: String?

    @Option(
        name: .long,
        help: "In-memory prompt/KV-cache slots kept per model, so concurrent prompt families don't evict each other (default: SWAMA_PROMPT_CACHE_SLOTS env var, or \(PromptCacheConfig.defaultSlotsPerModel); minimum 1)."
    )
    var promptCacheSlots: Int?

    @Option(
        name: .long,
        help: "Seconds an unused model may sit idle before it's evicted from memory; 0 disables idle eviction (default: SWAMA_MODEL_IDLE_TIMEOUT_SECONDS env var, or \(ModelIdleTimeoutConfig.defaultSeconds))."
    )
    var idleTimeout: Int?

    @Option(
        name: .long,
        help: "Per-model idle timeout as model=seconds (repeatable; the model may be an alias). Overrides --idle-timeout for that model; 0 never evicts it. Also read from SWAMA_MODEL_IDLE_TIMEOUTS (comma-separated); this flag wins for the same model."
    )
    var idleTimeoutFor: [String] = []

    @OptionGroup()
    var commonOptions: CommonRunOptions

    func run() async throws {
        // Set before anything can touch `ModelPool.shared` -- its `init()` resolves the idle
        // timeout once, from this override if present else the env var else the default.
        ModelIdleTimeoutConfig.setOverride(idleTimeout)
        ModelIdleTimeoutConfig.setModelOverrides(idleTimeoutFor)

        try await SwamaDiagnostics.withSession(mode: .serve) {
            // Use the ServerManager from SwamaKit to run the server in CLI mode.
            // Create a new instance of ServerManager for the CLI.
            // The ServerManager's properties (group, channel) are not used by runForCLI directly,
            // as runForCLI manages its own NIO resources.
            let serverManager = SwamaServer.ServerManager()
            print("CLI Serve: Initialized SwamaKit.ServerManager for CLI operation.")

            // Use provided port or fallback to environment variable/default
            let actualPort = port ?? SwamaServer.ServerManager.defaultPort()

            if let limit = commonOptions.resolvedContextLimit {
                await ContextLimitConfig.shared.updateLimit(limit)
                print("CLI Serve: Context limit set to \(limit) tokens.")
            }

            PromptCacheConfig.setSlotsPerModelOverride(promptCacheSlots)
            print(
                "CLI Serve: Prompt cache keeping up to \(PromptCacheConfig.slotsPerModel) in-memory slot(s) per model "
                    + "(RAM bound per model: slots x max cached tokens x per-token KV size; the measured bound is "
                    + "logged at each model's first cache store)."
            )

            let resolvedPromptCacheDir = DiskPromptCacheConfig.resolveDirectory(explicit: promptCacheDir)
            await DiskPromptCacheStore.shared.configure(directory: resolvedPromptCacheDir)
            if let resolvedPromptCacheDir {
                print("CLI Serve: Prompt cache disk persistence enabled at \(resolvedPromptCacheDir.path)")
            }

            // The runForCLI method now encapsulates the NIO server setup and lifecycle for the CLI.
            try await serverManager.runForCLI(host: host, port: actualPort)

            print("CLI Serve: Server (via SwamaKit.ServerManager.runForCLI) has shut down.")
        }
    }
}
