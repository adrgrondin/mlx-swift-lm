// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXNN
import XCTest

@testable import MLXLMCommon

/// A model with a head whose weights may live outside the selected weight files.
private class TwoLayerModel: Module, BaseLanguageModel {
    @ModuleInfo(key: "layer") var layer: Linear
    @ModuleInfo(key: "projector") var projector: Linear

    override init() {
        _layer.wrappedValue = Linear(2, 2, bias: false)
        _projector.wrappedValue = Linear(2, 2, bias: false)
    }
}

/// The same model, declaring the sidecar its checkpoint ships the head in — like
/// `JinaRerankerModel` and `projector.safetensors`.
private final class SidecarDeclaringModel: TwoLayerModel, AdditionalWeightFilesProviding {
    var additionalWeightFiles: [String] { ["projector.safetensors"] }
}

private final class PreparedSidecarDeclaringModel: TwoLayerModel,
    AdditionalWeightFilesProviding, LanguageModel, KVCacheDimensionProvider
{
    var additionalWeightFiles: [String] { ["projector.safetensors"] }
    let kvHeads: [Int] = []
    var kvCacheStart: KVCacheStart { .deferred }
    private(set) var preparationCount = 0
    private(set) var projectorValuesAtPreparation: [Float] = []

    func prepare() throws {
        preparationCount += 1
        projectorValuesAtPreparation = projector.weight.asArray(Float.self)
    }

    func prepare(
        _ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters
    ) throws -> PrepareResult {
        .tokens(input.text)
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        layer(inputs)
    }
}

private final class FailingInferenceStateModel: Module, LanguageModel,
    KVCacheDimensionProvider
{
    enum ExpectedFailure: Error { case preparation }

    let kvHeads: [Int] = []
    var kvCacheStart: KVCacheStart { .deferred }

    func prepare() throws {
        throw ExpectedFailure.preparation
    }

    func prepare(
        _ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters
    ) throws -> PrepareResult {
        .tokens(input.text)
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        inputs
    }
}

/// Drops `unused` from its checkpoint and replaces its weight in `prepare()`, the way Qwen 3.5
/// fuses its input projections.
private final class ReplacingModel: Module, LanguageModel, KVCacheDimensionProvider {
    static let size = 2048
    @ModuleInfo(key: "layer") var layer = Linear(size, size, bias: false)
    let kvHeads: [Int] = []
    var kvCacheStart: KVCacheStart { .deferred }

    func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        weights.filter { $0.key != "unused" }
    }

    func prepare() throws {
        try layer.update(
            parameters: ModuleParameters.unflattened([
                "weight": MLXArray.zeros([Self.size, Self.size])
            ]), verify: .none)
    }

    func prepare(
        _ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters
    ) throws -> PrepareResult {
        .tokens(input.text)
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        layer(inputs)
    }
}

private final class FusionLoadingModel: Module, LanguageModel, KVCacheDimensionProvider {
    enum Failure { case materialization, installation, rollback, ordinaryMaterialization }
    enum InstallationError: Error { case failed }

    @ModuleInfo var projections: [Linear]
    let kvHeads: [Int] = []
    let fusion = FusedQuantizedLinearProjectionCache()
    let failure: Failure
    private(set) var preparationCount = 0
    private(set) var materializationCount = 0
    private(set) var installationCount = 0

    init(failure: Failure) {
        self.failure = failure
        _projections.wrappedValue = (0 ..< 4).map { _ in
            QuantizedLinear(64, 8, bias: false, groupSize: 32, bits: 4)
        }
        super.init()
    }

    func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        var weights = weights
        if failure == .ordinaryMaterialization, let weight = weights["projections.0.weight"] {
            weights["projections.0.weight"] = MLXEvaluationFailureFixture.array(
                shape: weight.shape, dtype: weight.dtype)
        }
        return weights
    }

    func prepare() throws {
        preparationCount += 1
        try fusion.prepare(
            enabled: true, linears: projections,
            materialize: { arrays in
                self.materializationCount += 1
                if self.failure == .materialization {
                    eval(arrays + [MLXEvaluationFailureFixture.array()])
                } else {
                    eval(arrays)
                }
            },
            installSourceModules: { modules in
                self.installationCount += 1
                // Mutate before throwing to exercise restoration after partial installation.
                try self.update(
                    modules: ModuleChildren(values: [
                        "projections": .array(modules.map { .value($0) })
                    ]), verify: [])
                if self.failure == .rollback {
                    throw InstallationError.failed
                }
                if self.failure == .installation && self.installationCount == 1 {
                    eval(MLXEvaluationFailureFixture.array())
                }
            })
    }

    func prepare(
        _ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters
    ) throws -> PrepareResult {
        .tokens(input.text)
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        projections[0](inputs)
    }
}

/// A model whose `sanitize` raises an MLX error and passes on the failed result.
private final class MLXErrorSanitizingModel: Module, BaseLanguageModel {
    @ModuleInfo(key: "layer") var layer = Linear(2, 2, bias: false)

    func sanitize(weights: [String: MLXArray], metadata: [String: String]) throws
        -> [String: MLXArray]
    {
        var weights = weights
        weights["layer.weight"] = weights["layer.weight"]?.transposed(0, 2, 1)
        return weights
    }
}

final class LoadWeightsTests: XCTestCase {

    // MARK: - MLX errors on the loader's threads

    /// Called directly, so no other error scope covers the worker.
    func testAnMLXErrorOnALoadWorkerThreadIsThrown() throws {
        let directory = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }

        // A sparse file holding one 256 GiB tensor, more than one Metal buffer
        // holds: reading it fails on a load worker thread.
        let shape = [1 << 19, 1 << 19]
        let count = shape.reduce(1, *)
        let header = try JSONSerialization.data(withJSONObject: [
            "layer.weight": ["dtype": "U8", "shape": shape, "data_offsets": [0, count]]
        ])
        let url = directory.appendingPathComponent("model.safetensors")
        var file = withUnsafeBytes(of: UInt64(header.count).littleEndian) { Data($0) }
        file.append(header)
        try file.write(to: url)
        let handle = try FileHandle(forWritingTo: url)
        try handle.truncate(atOffset: UInt64(file.count + count))
        try handle.close()

        XCTAssertThrowsError(try loadModelCheckpoint(urls: [url])) {
            XCTAssertTrue($0 is MLXError, "\($0)")
        }
    }

    /// The MLX error is thrown, not the shape mismatch its failed result causes later.
    func testAnMLXErrorInSanitizeOnTheLoadThreadIsThrown() async throws {
        let directory = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        try save(
            arrays: ["layer.weight": MLXArray.zeros([2, 2])],
            url: directory.appendingPathComponent("model.safetensors"))

        do {
            try await loadWeights(modelDirectory: directory, model: MLXErrorSanitizingModel())
            XCTFail("expected the MLX error from sanitize")
        } catch {
            XCTAssertTrue(error is MLXError, "\(error)")
        }
    }

    // MARK: - Concurrent loading

    func testContiguousLoadGroupsBalanceBytesAndPreserveOrder() {
        // one huge tensor between small ones: boundaries land after the bytes, never inside
        let groups = contiguousLoadGroups(byteCounts: [1, 1, 100, 1, 1], groupCount: 2)
        XCTAssertEqual(groups, [0 ..< 3, 3 ..< 5])

        let even = contiguousLoadGroups(byteCounts: [10, 10, 10, 10], groupCount: 2)
        XCTAssertEqual(even, [0 ..< 2, 2 ..< 4])

        // every index appears exactly once, in order
        let many = contiguousLoadGroups(byteCounts: Array(repeating: 7, count: 100), groupCount: 16)
        XCTAssertEqual(many.flatMap { Array($0) }, Array(0 ..< 100))
    }

    func testContiguousLoadGroupsDegenerateInputs() {
        XCTAssertEqual(contiguousLoadGroups(byteCounts: [], groupCount: 4), [])
        XCTAssertEqual(contiguousLoadGroups(byteCounts: [5], groupCount: 4), [0 ..< 1])
        XCTAssertEqual(contiguousLoadGroups(byteCounts: [0, 0], groupCount: 4), [0 ..< 2])
        XCTAssertEqual(contiguousLoadGroups(byteCounts: [1, 2, 3], groupCount: 1), [0 ..< 3])
    }

    func testSafetensorSpansComeBackInFileOrder() throws {
        let directory = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }

        let url = directory.appendingPathComponent("model.safetensors")
        try save(
            arrays: [
                "a": MLXArray.zeros([4, 4]),
                "b": MLXArray.zeros([2]),
                "c": MLXArray.zeros([8, 8]),
            ], url: url)

        let spans = try safetensorSpansInFileOrder(url: url)

        XCTAssertEqual(Set(spans.map(\.name)), ["a", "b", "c"])
        XCTAssertEqual(
            spans.first { $0.name == "a" }?.byteCount, 4 * 4 * 4, "float32 4x4")
        // the order is the file's own layout, whatever it is, and covers each tensor once
        XCTAssertEqual(spans.count, 3)
    }

    func testSafetensorSpansRejectsAFileThatIsNotSafetensors() throws {
        let directory = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }

        let url = directory.appendingPathComponent("weights.safetensors")
        try Data("not a safetensors file at all".utf8).write(to: url)

        XCTAssertThrowsError(try safetensorSpansInFileOrder(url: url))
    }

    func testLoadWeightArraysMatchesTheSerialLoader() throws {
        let directory = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }

        // two shards with enough tensors to split, plus a duplicate name whose
        // later-file-wins resolution must match the serial loop
        var first = [String: MLXArray]()
        for i in 0 ..< 8 {
            first["layers.\(i).weight"] = MLXArray(Float(i)) * MLXArray.ones([16, 16])
        }
        first["shared.weight"] = MLXArray.zeros([4])
        var second = [String: MLXArray]()
        for i in 8 ..< 12 {
            second["layers.\(i).weight"] = MLXArray(Float(i)) * MLXArray.ones([16, 16])
        }
        second["shared.weight"] = MLXArray.ones([4])

        let urls = [
            directory.appendingPathComponent("model-00001-of-00002.safetensors"),
            directory.appendingPathComponent("model-00002-of-00002.safetensors"),
        ]
        try save(arrays: first, url: urls[0])
        try save(arrays: second, url: urls[1])

        let (weights, _) = try loadWeightArrays(urls: urls)

        var serial = [String: MLXArray]()
        for url in urls {
            let (w, _) = try loadArraysAndMetadata(url: url)
            serial.merge(w) { _, new in new }
        }

        XCTAssertEqual(Set(weights.keys), Set(serial.keys))
        for (name, expected) in serial {
            let actual = try XCTUnwrap(weights[name])
            XCTAssertEqual(actual.shape, expected.shape, name)
            XCTAssertTrue(
                allClose(actual, expected).item(Bool.self), "\(name) differs from serial load")
        }
        // the duplicate resolves to the later file, as the serial loop does
        XCTAssertEqual(weights["shared.weight"]?.asArray(Float.self), [1, 1, 1, 1])
    }

    func testLoadWeightArraysSkipsExcludedDataBeforeEvaluation() throws {
        let directory = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let url = directory.appendingPathComponent("model.safetensors")
        let visionBytes = 64 * 1024 * 1024
        let header: [String: Any] = [
            "__metadata__": ["format": "mlx"],
            "language_model.weight": [
                "dtype": "F32", "shape": [1], "data_offsets": [0, 4],
            ],
            "vision_tower_extra.weight": [
                "dtype": "F32", "shape": [1], "data_offsets": [4, 8],
            ],
            "vision_tower.weight": [
                "dtype": "F32", "shape": [visionBytes / 4], "data_offsets": [8, 8 + visionBytes],
            ],
        ]
        let json = try JSONSerialization.data(withJSONObject: header)
        var length = UInt64(json.count).littleEndian
        var data = withUnsafeBytes(of: &length) { Data($0) }
        data.append(json)
        data.append([Float(1), Float(2)].withUnsafeBytes { Data($0) })
        try data.write(to: url)
        let handle = try FileHandle(forUpdating: url)
        // A sparse file satisfies header validation without allocating the vision payload.
        try handle.truncate(atOffset: UInt64(data.count + visionBytes))
        try handle.close()

        Memory.peakMemory = 0
        let baseline = Memory.activeMemory
        let checkpoint = try loadModelCheckpoint(
            urls: [url], excludedNamespaces: ["vision_tower"])
        let (weights, metadata) = (checkpoint.weights, checkpoint.metadata)
        XCTAssertEqual(Set(weights.keys), ["language_model.weight", "vision_tower_extra.weight"])
        XCTAssertEqual(weights["language_model.weight"]?.asArray(Float.self), [1])
        XCTAssertEqual(weights["vision_tower_extra.weight"]?.asArray(Float.self), [2])
        XCTAssertEqual(metadata, ["format": "mlx"])
        XCTAssertLessThan(Memory.peakMemory - baseline, visionBytes / 2)

        // Positive control: the same loader must materialize the payload without filtering.
        Memory.peakMemory = 0
        let unfilteredBaseline = Memory.activeMemory
        let (all, _) = try loadWeightArrays(urls: [url])
        XCTAssertEqual(all["vision_tower.weight"]?.size, visionBytes / 4)
        XCTAssertGreaterThanOrEqual(Memory.peakMemory - unfilteredBaseline, visionBytes)
    }

    func testLoadWeightArraysRejectsMalformedExcludedTensors() throws {
        let directory = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }

        let url = directory.appendingPathComponent("model.safetensors")
        // Cover both truncated data and invalid offsets on the whole-file fallback.
        for visionEnd in [24, 0] {
            let header: [String: Any] = [
                "__metadata__": ["format": "mlx"],
                "language_model.weight": [
                    "dtype": "F32", "shape": [1], "data_offsets": [0, 4],
                ],
                "vision_tower_extra.weight": [
                    "dtype": "F32", "shape": [1], "data_offsets": [4, 8],
                ],
                "vision_tower.weight": [
                    "dtype": "F32", "shape": [4], "data_offsets": [8, visionEnd],
                ],
            ]
            let json = try JSONSerialization.data(withJSONObject: header)
            var length = UInt64(json.count).littleEndian
            var data = withUnsafeBytes(of: &length) { Data($0) }
            data.append(json)
            data.append([Float(1), Float(2)].withUnsafeBytes { Data($0) })
            try data.write(to: url)

            XCTAssertThrowsError(
                try loadModelCheckpoint(urls: [url], excludedNamespaces: ["vision_tower"]))
        }
    }

    func testLoadWeightArraysPreservesMetadataWhenAllTensorsAreExcluded() throws {
        let directory = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }

        let visionURL = directory.appendingPathComponent("model-vision.safetensors")
        let textURL = directory.appendingPathComponent("model-text.safetensors")
        try save(
            arrays: ["vision_tower.weight": MLXArray.ones([4])],
            metadata: ["format": "mlx"], url: visionURL)
        try save(
            arrays: ["language_model.weight": MLXArray.zeros([4])],
            metadata: ["format": "pt"], url: textURL)

        let emptyCheckpoint = try loadModelCheckpoint(
            urls: [visionURL], excludedNamespaces: ["vision_tower"])
        let (empty, metadata) = (emptyCheckpoint.weights, emptyCheckpoint.metadata)
        XCTAssertTrue(empty.isEmpty)
        XCTAssertEqual(metadata, ["format": "mlx"])

        let checkpoint = try loadModelCheckpoint(
            urls: [visionURL, textURL], excludedNamespaces: ["vision_tower"])
        let (weights, firstMetadata) = (checkpoint.weights, checkpoint.metadata)
        XCTAssertEqual(Set(weights.keys), ["language_model.weight"])
        XCTAssertEqual(firstMetadata, ["format": "mlx"])
    }

    func testLoadWeightArraysSurfacesAMissingFile() {
        let missing = FileManager.default.temporaryDirectory
            .appendingPathComponent("LoadWeightsTests-missing-\(UUID().uuidString).safetensors")
        XCTAssertThrowsError(try loadWeightArrays(urls: [missing]))
    }

    func testWeightLoadConcurrencyIsClamped() {
        XCTAssertEqual(weightLoadConcurrency(processorCount: 2), 4)
        XCTAssertEqual(weightLoadConcurrency(processorCount: 8), 8)
        XCTAssertEqual(weightLoadConcurrency(processorCount: 14), 14)
        XCTAssertEqual(weightLoadConcurrency(processorCount: 32), 16)
    }

    func testInferencePreparationFailureIsReportedWithoutEscaping() {
        let report = prepareInferenceState(in: FailingInferenceStateModel())

        XCTAssertFalse(report.succeeded)
        XCTAssertEqual(report.failures.count, 1)
        XCTAssertTrue(report.failures[0].modelType.contains("FailingInferenceStateModel"))
        XCTAssertTrue(
            report.failures[0].error is FailingInferenceStateModel.ExpectedFailure)
    }

    func testEvaluationFailureFixtureIsLazyAndRecoverable() throws {
        let array = try withError { MLXEvaluationFailureFixture.array() }
        XCTAssertEqual(array.shape, [1])
        XCTAssertThrowsError(try withError { eval(array) }) {
            MLXEvaluationFailureFixture.assertExpectedError($0)
        }
        XCTAssertEqual(MLXArray.ones([1]).item(Float.self), 1)
    }

    func testAsyncLoadingRecoversOptionalFusionFailuresOnItsWorker() async throws {
        for failure in [FusionLoadingModel.Failure.materialization, .installation] {
            let directory = try makeTemporaryDirectory()
            defer { try? FileManager.default.removeItem(at: directory) }
            let model = FusionLoadingModel(failure: failure)
            try save(
                arrays: Dictionary(uniqueKeysWithValues: model.parameters().flattened()),
                url: directory.appendingPathComponent("model.safetensors"))
            let originals = model.projections
            let input = MLXArray.ones([1, 64])
            let expected = model(input, cache: nil).asArray(Float.self)

            // Deliberately no outer withError: the handler must live on the load worker.
            try await loadWeights(modelDirectory: directory, model: model)

            XCTAssertEqual(model.preparationCount, 1)
            XCTAssertEqual(model.materializationCount, 1)
            XCTAssertEqual(model.installationCount, failure == .installation ? 2 : 0)
            XCTAssertFalse(model.fusion.isPrepared)
            XCTAssertNil(model.fusion.fused)
            XCTAssertEqual(
                model.projections.map(ObjectIdentifier.init), originals.map(ObjectIdentifier.init))
            XCTAssertEqual(model(input, cache: nil).asArray(Float.self), expected)
            try model.prepare()
            XCTAssertEqual(model.materializationCount, 1)
        }
    }

    func testAsyncLoadingRejectsOrdinaryMaterializationAndRollbackFailures() async throws {
        for failure in [FusionLoadingModel.Failure.ordinaryMaterialization, .rollback] {
            let directory = try makeTemporaryDirectory()
            defer { try? FileManager.default.removeItem(at: directory) }
            let model = FusionLoadingModel(failure: failure)
            try save(
                arrays: Dictionary(uniqueKeysWithValues: model.parameters().flattened()),
                url: directory.appendingPathComponent("model.safetensors"))

            do {
                try await loadWeights(modelDirectory: directory, model: model)
                XCTFail("invalid model must not be published")
            } catch {
                if failure == .ordinaryMaterialization {
                    MLXEvaluationFailureFixture.assertExpectedError(error)
                    XCTAssertEqual(model.preparationCount, 0)
                } else {
                    XCTAssertNotNil((error as? FusedQuantizedLinearPreparationError)?.rollbackError)
                    XCTAssertThrowsError(try materializeModelForInference(model))
                    XCTAssertEqual(model.installationCount, 2)
                }
            }
            XCTAssertNil(model.fusion.fused)
        }
    }

    func testAsyncLoadingRejectsUnrecognizedPreparationFailure() async throws {
        let directory = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        do {
            try await loadWeights(modelDirectory: directory, model: FailingInferenceStateModel())
            XCTFail("an arbitrary preparation error is not proof of a usable fallback")
        } catch {
            XCTAssertTrue(error is FailingInferenceStateModel.ExpectedFailure)
        }
    }

    func testAsyncLoadingRejectsMalformedCheckpoint() async throws {
        let directory = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        try Data("invalid safetensors".utf8).write(
            to: directory.appendingPathComponent("model.safetensors"))
        do {
            try await loadWeights(modelDirectory: directory, model: TwoLayerModel())
            XCTFail("malformed weights must not load")
        } catch {
            // Header parsing and the whole-file fallback must still report an error.
        }
    }

    // MARK: - Index

    func testIndexSelectsOnlyTheFilesItNames() throws {
        let directory = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }

        try writeEmptyFile("model.safetensors", in: directory)
        try writeEmptyFile("model-extra.safetensors", in: directory)
        try writeIndex(["model.norm.weight": "model.safetensors"], in: directory)

        let names = try safetensorWeightURLs(in: directory).map(\.lastPathComponent)

        XCTAssertEqual(names, ["model.safetensors"])
    }

    func testIndexMayNameFilesInSubdirectories() throws {
        let directory = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }

        // An index naming a nested file is a deliberate statement about where this model's
        // weights live, unlike a nested file nobody claims.
        try writeEmptyFile("shards/model-00001-of-00001.safetensors", in: directory)
        try writeIndex(
            ["model.norm.weight": "shards/model-00001-of-00001.safetensors"], in: directory)

        let names = try safetensorWeightURLs(in: directory).map(\.lastPathComponent)

        XCTAssertEqual(names, ["model-00001-of-00001.safetensors"])
    }

    // MARK: - Convention fallback

    func testStaleIndexFallsBackToTheConventionalNames() throws {
        let directory = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }

        // mlx-community/Qwen3-VL-4B-Instruct-4bit: one `model.safetensors`, but an index
        // carried over from the unquantized source repo that names two shards it never shipped.
        try writeEmptyFile("model.safetensors", in: directory)
        try writeEmptyFile("head.safetensors", in: directory)
        try writeIndex(
            [
                "model.norm.weight": "model-00001-of-00002.safetensors",
                "model.embed_tokens.weight": "model-00002-of-00002.safetensors",
            ], in: directory)

        let names = try safetensorWeightURLs(in: directory).map(\.lastPathComponent)

        // the convention picks the weights back up without dragging in an unrelated file
        XCTAssertEqual(names, ["model.safetensors"])
    }

    func testPartiallyStaleIndexFallsBackToTheConventionalNames() throws {
        let directory = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }

        try writeEmptyFile("model-00001-of-00002.safetensors", in: directory)
        try writeIndex(
            [
                "model.norm.weight": "model-00001-of-00002.safetensors",
                "model.embed_tokens.weight": "model-00002-of-00002.safetensors",
            ], in: directory)

        let names = try safetensorWeightURLs(in: directory).map(\.lastPathComponent)

        XCTAssertEqual(names, ["model-00001-of-00002.safetensors"])
    }

    func testNoIndexUsesTheConventionalNames() throws {
        let directory = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }

        try writeEmptyFile("model-00001-of-00002.safetensors", in: directory)
        try writeEmptyFile("model-00002-of-00002.safetensors", in: directory)
        try writeEmptyFile("mtp.safetensors", in: directory)

        let names = try safetensorWeightURLs(in: directory).map(\.lastPathComponent)

        XCTAssertEqual(
            names, ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"])
    }

    func testSymlinkedDirectoryLoadsUnindexedWeights() throws {
        let directory = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let checkpoint = directory.appendingPathComponent("snapshot", isDirectory: true)
        try FileManager.default.createDirectory(at: checkpoint, withIntermediateDirectories: true)
        try save(
            arrays: [
                "layer.weight": MLXArray.zeros([2, 2]),
                "projector.weight": MLXArray(converting: [1.0, 2.0, 3.0, 4.0]).reshaped(2, 2),
            ], url: directory.appendingPathComponent("blob.safetensors"))
        try FileManager.default.createSymbolicLink(
            at: checkpoint.appendingPathComponent("model.safetensors"),
            withDestinationURL: directory.appendingPathComponent("blob.safetensors"))
        let link = directory.appendingPathComponent("link", isDirectory: true)
        try FileManager.default.createSymbolicLink(at: link, withDestinationURL: checkpoint)

        XCTAssertEqual(
            try safetensorWeightURLs(in: link, additionalFiles: ["model.safetensors"]).count, 1)
        for selection in [WeightFileSelection.automatic, .allFilesPresent] {
            let model = TwoLayerModel()
            try loadWeights(modelDirectory: link, model: model, weightFileSelection: selection)
            XCTAssertEqual(model.projector.weight.asArray(Float.self), [1, 2, 3, 4])
        }
        try writeIndex(["layer.weight": "model.safetensors"], in: checkpoint)
        let indexedModel = TwoLayerModel()
        try loadWeights(modelDirectory: link, model: indexedModel)
        XCTAssertEqual(indexedModel.projector.weight.asArray(Float.self), [1, 2, 3, 4])
    }

    func testMissingWeightDirectoryReportsListingError() throws {
        let directory = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let missing = directory.appendingPathComponent("missing", isDirectory: true)

        XCTAssertThrowsError(try safetensorWeightURLs(in: missing)) { error in
            XCTAssertEqual((error as NSError).domain, NSCocoaErrorDomain)
            XCTAssertEqual((error as NSError).code, NSFileReadNoSuchFileError)
        }
    }

    func testFallsBackToWeightNamesThenToEverythingPresent() throws {
        let weightPrefixed = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: weightPrefixed) }
        try writeEmptyFile("weights.safetensors", in: weightPrefixed)
        try writeEmptyFile("prerotated_cache.safetensors", in: weightPrefixed)

        XCTAssertEqual(
            try safetensorWeightURLs(in: weightPrefixed).map(\.lastPathComponent),
            ["weights.safetensors"])

        let unconventional = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: unconventional) }
        try writeEmptyFile("adapters.safetensors", in: unconventional)

        // nothing conventional to go on: load what is there rather than nothing at all
        XCTAssertEqual(
            try safetensorWeightURLs(in: unconventional).map(\.lastPathComponent),
            ["adapters.safetensors"])
    }

    // MARK: - Subdirectories

    func testNestedWeightFilesAreNeverSelectedOnTheirOwn() throws {
        let directory = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }

        // mlx-community/Qwen3.5-4B-OptiQ-4bit ships its auxiliary weights under `optiq/`.
        // Loading those into the model corrupts generation silently (#408), so they must stay
        // out however the weight files are chosen -- including a nested HF snapshot cache under
        // a local checkpoint directory.
        try writeEmptyFile("model.safetensors", in: directory)
        try writeEmptyFile("optiq/mtp.safetensors", in: directory)
        try writeEmptyFile("optiq/optiq_vision.safetensors", in: directory)

        for selection in [WeightFileSelection.automatic, .allFilesPresent] {
            XCTAssertEqual(
                try safetensorWeightURLs(in: directory, selection: selection)
                    .map(\.lastPathComponent),
                ["model.safetensors"],
                "\(selection) must not descend into subdirectories")
        }

        // ... and the same with an index that no longer matches the shipped files
        try writeIndex(
            ["model.norm.weight": "model-00001-of-00002.safetensors"], in: directory)
        XCTAssertEqual(
            try safetensorWeightURLs(in: directory).map(\.lastPathComponent),
            ["model.safetensors"])
    }

    // MARK: - Additional files

    func testAdditionalFilesAreAppendedAndDeduplicated() throws {
        let directory = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }

        try writeEmptyFile("model.safetensors", in: directory)
        try writeEmptyFile("projector.safetensors", in: directory)
        try writeIndex(["model.norm.weight": "model.safetensors"], in: directory)

        // the selected file comes first so its metadata wins
        XCTAssertEqual(
            try safetensorWeightURLs(
                in: directory,
                additionalFiles: ["projector.safetensors", "missing.safetensors"]
            ).map(\.lastPathComponent),
            ["model.safetensors", "projector.safetensors"])

        // an already-selected file is not loaded twice
        XCTAssertEqual(
            try safetensorWeightURLs(
                in: directory, additionalFiles: ["model.safetensors"]
            ).map(\.lastPathComponent),
            ["model.safetensors"])
    }

    // MARK: - Caller policy

    func testAllFilesPresentOverridesTheIndex() throws {
        let directory = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }

        try writeEmptyFile("model.safetensors", in: directory)
        try writeEmptyFile("head.safetensors", in: directory)
        try writeIndex(["model.norm.weight": "model.safetensors"], in: directory)

        XCTAssertEqual(
            try safetensorWeightURLs(in: directory, selection: .allFilesPresent)
                .map(\.lastPathComponent),
            ["head.safetensors", "model.safetensors"])
    }

    // MARK: - loadWeights end to end

    func testLoadWeightsReadsSidecarWeightsDeclaredByTheModel() throws {
        let directory = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }

        try writeSidecarCheckpoint(in: directory)

        let model = SidecarDeclaringModel()
        try loadWeights(modelDirectory: directory, model: model)

        XCTAssertEqual(model.projector.weight.asArray(Float.self), [1, 2, 3, 4])
    }

    func testLoadWeightsPreparesInferenceStateAfterInstallingParameters() throws {
        let directory = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }

        try writeSidecarCheckpoint(in: directory)

        let model = PreparedSidecarDeclaringModel()
        try loadWeights(modelDirectory: directory, model: model)

        XCTAssertEqual(model.preparationCount, 1)
        XCTAssertEqual(model.projectorValuesAtPreparation, [1, 2, 3, 4])
    }

    func testLoadWeightsFailsWhenTheSidecarIsNotDeclared() throws {
        let directory = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }

        try writeSidecarCheckpoint(in: directory)

        // Neither the index nor the `model*` convention covers `projector.safetensors`, so the
        // head is never loaded -- `verify: [.all]` is what turns that into the keyNotFound
        // error from #560 instead of a silently untrained head.
        let model = TwoLayerModel()
        XCTAssertThrowsError(try loadWeights(modelDirectory: directory, model: model))
    }

    func testLoadWeightsHonorsTheCallerSelectionPolicy() throws {
        let directory = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }

        try writeSidecarCheckpoint(in: directory)

        // The escape hatch for a checkpoint no model in the registry knows about.
        let model = TwoLayerModel()
        try loadWeights(
            modelDirectory: directory, model: model, weightFileSelection: .allFilesPresent)

        XCTAssertEqual(model.projector.weight.asArray(Float.self), [1, 2, 3, 4])
    }

    func testAsyncLoadWeightsMatchesTheSynchronousOverload() async throws {
        let directory = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }

        try writeSidecarCheckpoint(in: directory)

        // In an async context this resolves to the async overload, which suspends the caller
        // and runs the load on a global queue instead of blocking a cooperative thread.
        let model = SidecarDeclaringModel()
        try await loadWeights(modelDirectory: directory, model: model)

        XCTAssertEqual(model.projector.weight.asArray(Float.self), [1, 2, 3, 4])
    }

    func testAsyncLoadWeightsPropagatesErrors() async throws {
        let directory = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }

        try writeSidecarCheckpoint(in: directory)

        // same undeclared-sidecar failure as the synchronous overload
        let model = TwoLayerModel()
        do {
            try await loadWeights(modelDirectory: directory, model: model)
            XCTFail("expected the keyNotFound error the synchronous overload throws")
        } catch {
            // expected
        }
    }

    // Tensors the model drops or replaces must not stay in the buffer cache after the load.
    func testLoadWeightsReleasesTheTensorsTheModelDoesNotKeep() throws {
        let directory = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }

        let size = ReplacingModel.size
        try save(
            arrays: [
                "layer.weight": MLXArray.ones([size, size]),
                "unused": MLXArray.ones([size, size]),
            ],
            url: directory.appendingPathComponent("model.safetensors"))

        let model = ReplacingModel()
        try loadWeights(modelDirectory: directory, model: model)

        XCTAssertLessThan(Memory.cacheMemory, size * size * 4 / 2)
        XCTAssertEqual(model.layer.weight.sum().item(Float.self), 0)
    }

    /// Writes a checkpoint whose index names only `model.safetensors` while the head lives in
    /// `projector.safetensors`, the `jinaai/jina-reranker-v3-mlx` layout.
    private func writeSidecarCheckpoint(in directory: URL) throws {
        try save(
            arrays: ["layer.weight": MLXArray.zeros([2, 2])],
            url: directory.appendingPathComponent("model.safetensors"))
        try save(
            arrays: [
                "projector.weight": MLXArray(converting: [1.0, 2.0, 3.0, 4.0]).reshaped(2, 2)
            ],
            url: directory.appendingPathComponent("projector.safetensors"))
        try writeIndex(["layer.weight": "model.safetensors"], in: directory)
    }

    private func makeTemporaryDirectory() throws -> URL {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("LoadWeightsTests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    private func writeEmptyFile(_ name: String, in directory: URL) throws {
        let url = directory.appendingPathComponent(name)
        try FileManager.default.createDirectory(
            at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try Data().write(to: url)
    }

    private func writeIndex(_ weightMap: [String: String], in directory: URL) throws {
        let index: [String: Any] = [
            "metadata": ["total_size": 1],
            "weight_map": weightMap,
        ]
        let data = try JSONSerialization.data(withJSONObject: index)
        try data.write(to: directory.appendingPathComponent("model.safetensors.index.json"))
    }
}
