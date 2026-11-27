// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXNN
import XCTest

@testable import MLXLMCommon
@testable import MLXVLM

final class Gemma4MobileVLMProjectionTests: XCTestCase {
    private func configuration() throws -> MLXVLM.Gemma4TextConfiguration {
        let data = Data(
            """
            {"model_type":"gemma4_text","hidden_size":512,"num_hidden_layers":1,
             "intermediate_size":128,"num_attention_heads":1,"num_key_value_heads":1,
             "head_dim":128,"global_head_dim":128,"vocab_size":32,
             "layer_types":["sliding_attention"],"sliding_window":32,
             "attention_k_eq_v":false,"num_kv_shared_layers":0}
            """.utf8)
        return try JSONDecoder().decode(MLXVLM.Gemma4TextConfiguration.self, from: data)
    }

    private func projection(inputScale: Float = 0, packedByte: UInt8 = 0x99) -> GemmaQuantizedLinear
    {
        let result = GemmaQuantizedLinear(inputDims: 512, outputDims: 128, numBits: 4)
        result.update(
            parameters: ModuleParameters.unflattened([
                ("weight", MLXArray([UInt8](repeating: packedByte, count: 128 * 256), [128, 256])),
                ("input_activation_scale", MLXArray(inputScale)),
            ]))
        return result
    }

    func testFusedQKVRevalidatesAfterProjectionUpdates() throws {
        let config = try configuration()
        for update in ["replacement", "parameters", "leafParameters"] {
            let attention = MLXVLM.Gemma4TextAttention(config: config, layerIdx: 0)
            try attention.update(
                modules: ModuleChildren.unflattened([
                    ("q_proj", projection() as Module),
                    ("k_proj", projection() as Module),
                    ("v_proj", projection() as Module),
                ]), verify: .all)

            func expectKeys(_ expected: Float) throws {
                let (_, state, _) = attention(MLXArray.ones([1, 1, 512]))
                guard case .regular(let keys, _)? = state else {
                    return XCTFail("Expected regular KV state")
                }
                XCTAssertLessThan(
                    abs(keys - expected).max().item(Float.self), 1e-5, update)
            }

            try expectKeys(1)
            for scale: Float in [100, 0, 100] {
                switch update {
                case "replacement":
                    try attention.update(
                        modules: ModuleChildren.unflattened([
                            ("k_proj", projection(inputScale: scale) as Module)
                        ]), verify: .all)
                case "parameters":
                    try attention.update(
                        parameters: ModuleParameters.unflattened([
                            ("k_proj.input_activation_scale", MLXArray(scale))
                        ]), verify: [.noUnusedKeys, .shapeMismatch])
                default:
                    let key = try XCTUnwrap(attention.kProj as? GemmaQuantizedLinear)
                    try key.update(
                        parameters: ModuleParameters.unflattened([
                            ("input_activation_scale", MLXArray(scale))
                        ]), verify: [.noUnusedKeys, .shapeMismatch])
                }
                // A scale of 100 rounds K's input to zero; Q/V remain uncalibrated.
                try expectKeys(scale == 0 ? 1 : 0)
            }
        }
    }

    func testFusedQKVUsesPerRowRoPEAndSharesPreUpdateOffsets() throws {
        try Device.withDefaultDevice(.gpu) {
            let attention = MLXVLM.Gemma4TextAttention(config: try configuration(), layerIdx: 0)
            let q = projection()
            let k = projection(packedByte: 0x77)
            let v = projection()
            try attention.update(
                modules: ModuleChildren.unflattened([
                    ("q_proj", q as Module), ("k_proj", k as Module), ("v_proj", v as Module),
                ]), verify: .all)
            XCTAssertTrue([q, k, v].allSatisfy { $0.canUseQMV(batchSize: 2) })
            XCTAssertTrue(gemmaQKVInputScalesMatch(q, k, v))

            // Two different cached values make attention output sensitive to the query position.
            let head = MLXArray.ones([1, 1, 1, 128])
            let historyKeys = broadcast(
                concatenated([attention.rope(head, offset: 5) * 0.05, zeros(like: head)], axis: 2),
                to: [2, 1, 2, 128])
            let historyValues = broadcast(
                concatenated([head, zeros(like: head)], axis: 2), to: [2, 1, 2, 128])
            let shifts = [0, 9]
            let cache = OffsetCache(shifts: shifts)
            _ = cache.update(keys: historyKeys, values: historyValues)
            let input = MLXArray.ones([2, 1, 512])
            let (output, state, savedOffset) = attention(input, cache: cache)
            guard case .batch(let offsets) = savedOffset,
                case .regular(let keys, let values)? = state
            else { return XCTFail("Expected batch offsets and regular KV state") }
            XCTAssertEqual(offsets.asArray(Int.self), [2, 11])
            XCTAssertEqual(cache.offset, 3)
            let (sharedOutput, _, _) = attention(input, sharedKV: state, offset: savedOffset)

            XCTAssertGreaterThan(
                abs(sharedOutput[0 ..< 1] - sharedOutput[1 ..< 2]).max().item(Float.self), 1e-3)

            for (row, shift) in shifts.enumerated() {
                // Keep the same batch shape so the reference uses the same matmul kernels.
                let scalarCache = OffsetCache(shifts: [shift])
                _ = scalarCache.update(keys: historyKeys, values: historyValues)
                let (expected, scalarState, _) = attention(input, cache: scalarCache)
                guard case .regular(let scalarKeys, let scalarValues)? = scalarState else {
                    return XCTFail("Expected regular KV state")
                }
                let (expectedShared, _, _) = attention(
                    input, sharedKV: scalarState, offset: .scalar(2 + shift))
                let range = row ..< row + 1
                for (name, actual, reference) in [
                    ("keys", keys, scalarKeys), ("values", values, scalarValues),
                    ("owning output", output, expected),
                    ("shared output", sharedOutput, expectedShared),
                ] {
                    let error = abs(actual[range] - reference[range]).max().item(Float.self)
                    XCTAssertLessThan(error, 1e-4, "\(name), row \(row)")
                }
            }
        }
    }

    private final class OffsetCache: KVCacheSimple {
        private let shifts: [Int]

        init(shifts: [Int]) {
            self.shifts = shifts
            super.init()
        }

        override var ropeOffset: RoPEOffset {
            if shifts.count == 1 {
                return .scalar(offset + shifts[0])
            }
            return .batch(MLXArray(shifts.map { Int32(offset + $0) }))
        }
    }
}
