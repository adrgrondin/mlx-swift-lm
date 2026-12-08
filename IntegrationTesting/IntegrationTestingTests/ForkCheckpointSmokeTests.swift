import CoreImage
import Foundation
import IntegrationTestHelpers
import MLXHuggingFace
import MLXLLM
import MLXLMCommon
import MLXVLM
import Testing
import Tokenizers

private let checkpointRoot = ProcessInfo.processInfo.environment["MLX_FORK_CHECKPOINT_DIR"]

/// Set `TEST_RUNNER_MLX_FORK_CHECKPOINT_DIR` to a directory of local snapshots.
@Suite(.serialized, .timeLimit(.minutes(10)), .enabled(if: checkpointRoot != nil))
struct ForkCheckpointSmokeTests {
    private func checkpoint(_ name: String) throws -> URL {
        let root = try #require(checkpointRoot)
        return URL(filePath: root, directoryHint: .isDirectory).appending(path: name)
    }

    @Test func gemmaE2BMobileImageTurns() async throws {
        try await gemmaMobileImageTurns("gemma-4-E2B-it-qat-mobile")
    }

    @Test func gemmaE4BMobileImageTurns() async throws {
        try await gemmaMobileImageTurns("gemma-4-E4B-it-qat-mobile")
    }

    private func gemmaMobileImageTurns(_ name: String) async throws {
        let container = try await VLMModelFactory.shared.loadContainer(
            from: checkpoint(name), using: #huggingFaceTokenizerLoader())
        let session = ChatSession(
            container, generateParameters: .init(maxTokens: 128, temperature: 0),
            additionalContext: ["enable_thinking": false])
        let prompt = "What color is this image? Reply with just the color."
        let red = VisionTestImages.solidColor(.red, size: 256)
        let blue = VisionTestImages.solidColor(.blue, size: 256)
        let cold = try await session.respond(to: prompt, image: .ciImage(red))
        #expect(cold.lowercased().contains("red"), "\(name) cold image: \(cold)")
        let followup = try await session.respond(
            to: "What color was the image? Reply with one word.")
        #expect(followup.lowercased().contains("red"), "\(name) text follow-up: \(followup)")
        let warm = try await session.respond(to: prompt, image: .ciImage(blue))
        #expect(warm.lowercased().contains("blue"), "\(name) warm image: \(warm)")
        print(
            "\(name): cold=\(cold.debugDescription) followup=\(followup.debugDescription) warm=\(warm.debugDescription)"
        )
    }

    @Test(arguments: ["LFM3-1.7B-MLX-6bit", "Ternary-Bonsai-2-2B-mlx-2bit"])
    func textGeneration(_ name: String) async throws {
        let container = try await LLMModelFactory.shared.loadContainer(
            from: checkpoint(name), using: #huggingFaceTokenizerLoader())
        let session = ChatSession(
            container, generateParameters: .init(maxTokens: 256, temperature: 0),
            additionalContext: ["enable_thinking": false])
        let answer = try await session.respond(
            to: "What is the capital of France? Answer with only the city name.")
        #expect(answer.lowercased().contains("paris"), "\(name) answer: \(answer)")
        print("\(name): \(answer.debugDescription)")
    }
}
