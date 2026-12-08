# MLX Swift LM

MLX Swift LM is a Swift package to build tools and applications with large language models (LLMs) and vision language models (VLMs) in [MLX Swift](https://github.com/ml-explore/mlx-swift).

> [!IMPORTANT]
> The `main` branch is a _new_ major version number: 3.x.  In order
> to decouple from tokenizer and downloader packages some breaking
> changes were introduced. See [upgrading documentation](https://swiftpackageindex.com/ml-explore/mlx-swift-lm/main/documentation/mlxlmcommon/upgrade) for detailed instructions on upgrading.

> [!IMPORTANT]
> We use `swift-format` to keep the code formatting consistent.  CI has this pinned to `603.0.0` right now. 

[View Current Release Planning](https://github.com/ml-explore/mlx-swift-lm/issues?q=is%3Aissue+is%3Aopen+label%3Arelease-planning) and read about [Contributing](#contributing).

Some key features include:

- Model loading with integrations for a variety of tokenizer and model downloading packages.
- Low-rank (LoRA) and full model fine-tuning with support for quantized models.
- Many model architectures for both LLMs and VLMs.

For some example applications and tools that use MLX Swift LM, check out [MLX Swift Examples](https://github.com/ml-explore/mlx-swift-examples).

## Documentation

Developers can use these examples in their own programs -- just import the swift package!

- [Porting and implementing models](https://swiftpackageindex.com/ml-explore/mlx-swift-lm/main/documentation/mlxlmcommon/porting)
- [Techniques for developing in mlx-swift-lm](https://swiftpackageindex.com/ml-explore/mlx-swift-lm/main/documentation/mlxlmcommon/developing)
- [MLXLLMCommon](https://swiftpackageindex.com/ml-explore/mlx-swift-lm/main/documentation/mlxlmcommon): Common API for LLM and VLM
- [MLXLLM](https://swiftpackageindex.com/ml-explore/mlx-swift-lm/main/documentation/mlxllm): Large language model example implementations
- [MLXVLM](https://swiftpackageindex.com/ml-explore/mlx-swift-lm/main/documentation/mlxvlm): Vision language model example implementations
- [MLXEmbedders](https://swiftpackageindex.com/ml-explore/mlx-swift-lm/main/documentation/mlxembedders): Popular encoders and embedding models example implementations
- [MLXRerankers](https://swiftpackageindex.com/ml-explore/mlx-swift-lm/main/documentation/mlxrerankers): Score and sort documents by relevance to a query with local reranker models (BGE, Qwen3, Zerank-2, ContextualAI, Jina)
- [MLXGuidedGeneration](Libraries/MLXGuidedGeneration/README.md): Grammar-constrained generation (JSON Schema or EBNF) for any MLX model.
- [MLXFoundationModels](Libraries/MLXFoundationModels/README.md): Bridge MLX models into Apple's `FoundationModels.LanguageModel` for use with `LanguageModelSession`. (Requires the macOS/iOS/visionOS 27.0 SDK.)
- [MLXScriptedLM](https://swiftpackageindex.com/ml-explore/mlx-swift-lm/main/documentation/mlxscriptedlm): Scripted tokenizers and language models -- good for tests or stubbing out behavior without weights


## Usage

This package integrates with a variety of tokenizer and downloader packages through protocol conformance. Users can pick from three ways to integrate with these packages, which offer different tradeoffs between freedom and convenience.

See documentation on [how to integrate mlx-swift-lm and downloaders/tokenizers](https://swiftpackageindex.com/ml-explore/mlx-swift-lm/main/documentation/mlxlmcommon/using).

> [!NOTE]
> If the documentation link shows a 404, view the
> [source](https://github.com/ml-explore/mlx-swift-lm/blob/main/Libraries/MLXLMCommon/Documentation.docc/using.md).

## Installation

Add the core package to your `Package.swift`:

```swift
.package(url: "https://github.com/ml-explore/mlx-swift-lm", .upToNextMinor(from: "3.32.3")),
```

Then chose an [integration package for downloaders and tokenizers](https://swiftpackageindex.com/ml-explore/mlx-swift-lm/main/documentation/mlxlmcommon/using#Integration-Packages).

> [!NOTE]
> If the documentation link shows a 404, view the
> [source](https://github.com/ml-explore/mlx-swift-lm/blob/main/Libraries/MLXLMCommon/Documentation.docc/using.md).


## Quick Start

See also [MLXLMCommon](Libraries/MLXLMCommon). The simplest way to get started is using the `MLXHuggingFace` macros, which provide a default Hugging Face downloader and tokenizer integration.

## Package.swift

```swift
dependencies: [
    .package(url: "https://github.com/ml-explore/mlx-swift-lm", .upToNextMinor(from: "3.32.3")),
    .package(url: "https://github.com/huggingface/swift-huggingface", from: "0.9.0"),
    .package(url: "https://github.com/huggingface/swift-transformers", from: "1.4.0"),
],
targets: [
    .target(
        name: "YourTargetName",
        dependencies: [
            .product(name: "MLXLLM", package: "mlx-swift-lm"),
            .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
            .product(name: "MLXHuggingFace", package: "mlx-swift-lm"),
            .product(name: "HuggingFace", package: "swift-huggingface"),
            .product(name: "Tokenizers", package: "swift-transformers"),
        ]),
]
```

## Usage

```swift
import MLXLLM
import MLXLMCommon
import MLXHuggingFace
import HuggingFace
import Tokenizers

let model = try await #huggingFaceLoadModelContainer(
    configuration: LLMRegistry.gemma3_1B_qat_4bit
)

let session = ChatSession(model)
print(try await session.respond(to: "What are two things to see in San Francisco?"))
print(try await session.respond(to: "How about a great place to eat?"))
```

For alternative integration approaches (custom downloaders, alternative tokenizer packages, local-only weights), see the [using documentation](Libraries/MLXLMCommon/Documentation.docc/using.md).

## LiquidAI LFM3

`MLXLLM` supports `LiquidAI/LFM3-1.7B` (`lfm3`), and `MLXVLM` supports
`LiquidAI/LFM3-VL-2B` (`lfm3_vl`) with text, multiple images, and video.
Use `swift-transformers` 1.4.0 or later, or a compatible `TokenizerLoader` that
honors BPE `ignore_merges` and splits regexes by Unicode code point.
Both original BF16 safetensors and the official `-MLX-4bit` checkpoints use the
same Swift implementations; no Python code is executed. Keep the VL checkpoint's
nested `processor_config.json` alongside its weights and tokenizer files.
LiquidAI d1 decision checkpoints are rejected: their shared model type does not
imply causal chat support.

```swift
let model = try await LLMModelFactory.shared.loadContainer(
    from: #hubDownloader(),
    using: #huggingFaceTokenizerLoader(),
    configuration: LLMRegistry.lfm3_1_7b_4bit
)
let session = ChatSession(model)
print(try await session.respond(to: "What is the capital of France?"))
```

For vision, import `MLXVLM`, use `VLMModelFactory.shared` with
`VLMRegistry.lfm3_vl_2b_4bit`, and pass images or videos to `ChatSession.respond`.
LFM3-VL accepts one unpadded prompt at a time. Both models use upstream's LFM3
backbone, including its attention, RoPE, and hybrid caches. The vision encoder
and projector load on the first image or video turn. Text uses token prefill;
vision uses chunked embedding prefill.

Thinking is enabled by the checkpoint template by default. Set
`additionalContext: ["enable_thinking": false]` on the session to disable it;
`preserve_thinking` can retain reasoning from earlier turns. If generation reaches
its token limit during thinking, the partial text remains reasoning in saved
history rather than becoming a final answer. No model-specific hard thinking-budget
transition or speculative-decoding support is declared.
Sampling parameters from model metadata are not applied automatically.

LFM3 image processing uses the checkpoint's pixel budget, not Qwen's default
vision-token cap. Pass `processing: .init()` to avoid `ChatSession`'s default
512-pixel best-fit resize, or set explicit `minPixels` / `maxPixels` overrides
for your memory budget. Video uses a clip-wide pixel budget; its default sampling
is 2 fps, at least 4 and at most 768 frames, limited by the source frame count.
An explicit `processing.video` frame count or FPS replaces the default request,
subject to the model's frame limit. The processor repeats the last frame as
needed to form a complete temporal patch.
The official VL quantization uses 4-bit language projections, an 8-bit tied
embedding, and BF16 vision/projector weights; it is not an all-4-bit model.
Long context and high-resolution media require additional activation and cache
memory beyond the weight size.

Opt-in real-checkpoint tests live in `LFM3IntegrationTests`. Run them with:

```sh
TEST_RUNNER_MLX_RUN_LFM3_INTEGRATION=1 xcodebuild test \
  -project IntegrationTesting/IntegrationTesting.xcodeproj \
  -scheme IntegrationTesting -destination 'platform=macOS' \
  -skipPackagePluginValidation \
  -only-testing:IntegrationTestingTests/LFM3IntegrationTests
```

## Bonsai runtime compatibility

This branch uses [`adrgrondin/mlx-swift`, branch `bionic/0.33.0-bonsai`](https://github.com/adrgrondin/mlx-swift/tree/bionic/0.33.0-bonsai),
based on upstream 0.33.0. Upstream now includes 1-bit affine quantization; the fork fixes
Metal NAX JIT compilation for split-head attention at dimensions 256 and 512.
The model-level Gemma mobile packing, Bonsai transforms, checkpoint validation, and
text-only vision exclusion remain in this package. Bonsai inherits upstream's checkpoint
component layout, so text-only loading skips the absent vision tower. Packed checkpoint
preparation still validates the language tensors without ordinary Qwen weight transforms.
Builds and tests on OS 27 do not replace runtime testing on older devices.

## Gemma 4 mobile inference

The mobile-QAT text decoder keeps cache updates and attention outside its compiled
projection segments. Affine, TurboQuant, and variance-normalized caches retain their
cache-specific attention routes, including layers that share KV with an earlier layer.

Load-time precompilation can release the original mobile weight buffers. Eager fallback
then uses the converted tensors. Registered parameters remain valid: int2/4 weights are
native-backed byte views, int8 weights are lazy reconstructions, and scales stay intact.
Parameter mapping and dtype conversion through `Module.apply` therefore see real values,
not placeholders. Explicitly evaluating an int8 weight materializes its mobile buffer again.

Parameter updates invalidate converted weights and cached decoder arguments. Native
arguments also track current module identities, including replacements made directly in
an attention or MLP subtree, and participate in `Module.invalidateCompiledTraces()`.
Eager fused QKV independently rechecks input-scale compatibility after projection or
parameter changes, even when the native compiled path is disabled.
As with other model updates, callers must hold exclusive access while changing weights
or modules. Shared Gemma QMV kernel caches synchronize first-use specialization lookup.
Aligned synthetic regressions cover these paths without a downloaded model.

## Bonsai 2 (Prism Hadamard checkpoints)

This branch registers `prism_hadamard_qwen35` in both model factories for
[`prism-ml/Ternary-Bonsai-2-27B-mlx-2bit`](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-mlx-2bit).
Use `VLMModelFactory` for text and images, or `LLMModelFactory` for text-only inference.
The text-only loader does not create a vision tower and skips its tensor data before loading
weights into memory; checkpoint headers are still read and validated, and downloads are
unchanged. Corrupt or truncated excluded tensors can therefore still fail loading.
`VLMModelFactory` retains vision support and follows upstream's component-loading policy:
the vision tower loads on first image use by default, or immediately with
`componentLoading: .immediate`.
No Python runtime is imported or executed.

The Swift loader implements the model pack's
[`runtime.py`](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-mlx-2bit/blob/main/runtime/runtime.py)
and [`vision_artifact.py`](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-mlx-2bit/blob/main/runtime/vision_artifact.py)
contracts: 2-bit affine weights with group size 128, FP32 normalized blockwise Hadamard
transforms before language projections, and inverse transforms after embedding lookup.
The vision tower remains unrotated. Ordinary quantized-projection fusion is not applied to
these transformed layers.

Keep the original `config.json`, `model.safetensors`, tokenizer/chat-template files, and
`preprocessor_config.json` for vision. The layer manifest comes from `config.json`; sign
vectors are loaded from the safetensors parameters, not `hadamard.json`. Do not rename the
model type to `qwen3_5`: that would omit required transforms. Schema-1 `mlx-lm-text` packs and
schema-2 `mlx-vlm-qwen3_5` packs with grouped GDN layout are supported. Supported transform
blocks are 512, 1024, 2048, 4096, and 8192; block 0 disables rotation. An omitted schema defaults
to 2 and an omitted GDN layout defaults to grouped, matching Prism's loader. `base_model_type`
is optional, but must be `qwen3_5` when present. Invalid metadata, packed shapes, or sign vectors
fail loading rather than falling back to ordinary Qwen.

The Qwen3.5 language paths include Prism's current L2-normalization epsilon correction and
FP32 gated-norm arithmetic. Small mixed-precision prefill/decode fixtures from
[`PrismML-Eng/mlx-lm` at `38f27dc`](https://github.com/PrismML-Eng/mlx-lm/tree/38f27dc24b535928246b64b211b66d38b7a3e17f)
check both language implementations, both schemas, and tied/untied heads without downloading the 27B
weights. See [test fixture regeneration](Tests/MLXLMTests/README.md#bonsai-2-reference-fixture).

### Generation settings

Sampling settings from `generation_config.json` are not applied automatically. Opt in to
`GenerateParameters.bonsai2Thinking()` for the [model card's thinking-mode settings](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-mlx-2bit#best-practices):
temperature 1.0, top-p 0.95, top-k 20, min-p 0.0, and no repetition or presence penalty.
This does not change other models' defaults or enable thinking in the chat template.

With a Bonsai 2 `modelContainer` loaded through either factory:

```swift
let session = ChatSession(
    modelContainer,
    instructions: "You are a helpful assistant",
    generateParameters: .bonsai2Thinking(maxTokens: 16_384),
    additionalContext: ["reasoning_effort": "medium"]
)
print(try await session.respond(to: "Explain your reasoning, then give the answer."))
```

The preset's 16,384-token output budget follows the [demo's guidance](https://github.com/PrismML-Eng/Bonsai-demo#best-practices-bonsai-2-27b).
It counts both reasoning and answer tokens; it is not a separate thinking budget. A short
limit can stop the model before its answer. Adjust `maxTokens` for your device and request.
The template defaults to `xhigh` effort; `medium` asks for shorter reasoning without imposing
a fixed thinking-token budget. `low` is not supported reliably. The demo's optional
`min_p = 0.05` tuning differs from the model-card/benchmark setting; set `parameters.minP`
explicitly if you want it.

### Validation scope

Regression tests cover FP16/FP32 transform numerics at 512/1024/2048/4096 blocks, packed
linear/embedding operations at the published 5120/17408 input widths, synthetic 1024-block
checkpoint loading, text/image inference and cached continuation, and the published 27B
tensor topology. Numerical references use independent dense Walsh matrices on CPU FP32,
so GPU TF32 does not weaken the transform accuracy checks. A sparse-file regression checks
that vision exclusion avoids materializing the excluded payload. These are Swift-side
regressions, not cross-runtime or full-checkpoint quality comparisons, and do not measure
full-model peak memory or device performance. The published pack is about 8.6 GB, with
additional runtime memory needed for activations and caches.

## `FoundationModels` integration

`MLXFoundationModels` is a bridge between MLX models and Apple's `FoundationModels` framework: build an `MLXLanguageModel`, pass it to `LanguageModelSession`, and generate through the standard `FoundationModels` API. Requires the macOS/iOS/visionOS 27.0 SDK.

```swift
import Foundation
import FoundationModels
import HuggingFace
import MLXFoundationModels
import MLXHuggingFace
import MLXLLM
import MLXLMCommon
import Tokenizers

@available(iOS 26.0, macOS 26.0, visionOS 26.0, *)
@Generable
struct Recommendation {
    let attraction: String
    let neighborhood: String
    let tip: String
}

if #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) {
    let model = #huggingFaceLanguageModel(
        configuration: LLMRegistry.gemma3_1B_qat_4bit,
        capabilities: [.guidedGeneration])
    let session = LanguageModelSession(model: model)

    let recommendation = try await session.respond(
        to: "Recommend one thing to do in Chicago.",
        generating: Recommendation.self)
    print(recommendation.content)
    // Recommendation(
    //     attraction: "Art Institute of Chicago",
    //     neighborhood: "Loop",
    //     tip: "Admire Seurat's Sunday on La Grande Jatte up close.")
}
```

Here, we combine `MLXFoundationModels` with [`MLXGuidedGeneration`](Libraries/MLXGuidedGeneration/README.md) by requesting a `@Generable` type: the response is grammar-constrained to that type's schema. `MLXGuidedGeneration` is a standalone primitive that constrains any MLX model's output to a schema.

Other capabilities include `.vision`, `.toolCalling`, and `.reasoning`. See [Libraries/MLXFoundationModels](Libraries/MLXFoundationModels/README.md) for the full capability set, custom weights and loaders, and more information about using MLXFoundationModels.

## Reranking

`MLXRerankers` loads local reranker models through one API. `RerankerModelFactory` reads the checkpoint configuration and picks the matching implementation, so BGE v2, Qwen3, Zerank-2, ContextualAI, and Jina v3/v3.5 rerankers share the same calling code. Add the `MLXRerankers` product to your target:

```swift
import HuggingFace
import MLXHuggingFace
import MLXLMCommon
import MLXRerankers
import Tokenizers

let reranker = try await RerankerModelFactory.shared.loadContainer(
    from: #hubDownloader(),
    using: #huggingFaceTokenizerLoader(),
    id: "Qwen/Qwen3-Reranker-0.6B"
)

let candidates = [
    "Swift tasks run inside a hierarchy that propagates cancellation.",
    "The Golden Gate Bridge opened in 1937.",
]
let response = try await reranker.rerank(
    query: "How does Swift structured concurrency work?",
    documents: candidates,
    topK: 1
)
for result in response.results {
    print(result.score, candidates[result.index])
}
```

Scores are model-specific, so do not reuse thresholds across models. See the [MLXRerankers documentation](https://swiftpackageindex.com/ml-explore/mlx-swift-lm/main/documentation/mlxrerankers) for custom checkpoints, document identifiers, and execution limits.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for how to build, test, and submit changes.

Smaller, focused PRs are easier and quicker to review. Sometimes larger PRs can't be helped. If you want to discuss, feel free to open an issue or ask questions in a PR. If responses are slow, feel free to @ `davidkoski` - there is a lot of activity and it probably just got past me. I will do my best to respond!
