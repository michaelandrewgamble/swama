import ArgumentParser
import NIO
import NIOHTTP1
import SwamaKit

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

    @OptionGroup()
    var commonOptions: CommonRunOptions

    func run() async throws {
        // Use the ServerManager from SwamaKit to run the server in CLI mode.
        // Create a new instance of ServerManager for the CLI.
        // The ServerManager's properties (group, channel) are not used by runForCLI directly,
        // as runForCLI manages its own NIO resources.
        let serverManager = SwamaKit.ServerManager()
        print("CLI Serve: Initialized SwamaKit.ServerManager for CLI operation.")

        // Use provided port or fallback to environment variable/default
        let actualPort = port ?? SwamaKit.ServerManager.defaultPort()

        if let limit = commonOptions.resolvedContextLimit {
            await ContextLimitConfig.shared.updateLimit(limit)
            print("CLI Serve: Context limit set to \(limit) tokens.")
        }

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
