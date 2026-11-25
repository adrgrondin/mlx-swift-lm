// Copyright © 2026 Apple Inc.
// Decoder architecture adapted from ml-explore/mlx-lm#2086 (Apache-2.0).

import Foundation
import MLX
import MLXLMCommon
import MLXNN

func inkling2RMS(_ x: MLXArray, eps: Float = 1e-6) -> MLXArray {
    MLXFast.rmsNorm(x.asType(.float32), weight: .ones([x.dim(-1)]), eps: eps)
}

private func depthAttention(_ states: [MLXArray], query: MLXArray) -> MLXArray {
    let dims = query.dim(-1)
    let values = stacked(states, axis: -2)
    let scores = matmul(values, query.reshaped(-1, dims).T) / sqrt(Float(dims))
    return matmul(softmax(scores, axis: -2).swappedAxes(-1, -2), values)
}

final class Inkling2DepthAttention: Module {
    let query: MLXArray

    init(dimensions: Int, queries: Int = 1) {
        query = .zeros(queries == 1 ? [dimensions] : [queries, dimensions])
    }

    func callAsFunction(_ blocks: [MLXArray], _ partial: MLXArray) -> MLXArray {
        depthAttention(blocks + [partial], query: query)
    }
}

final class Inkling2MessageInput: Module {
    let query: MLXArray

    init(dimensions: Int, layers: Int) {
        query = .zeros([layers, 4, dimensions])
    }

    func callAsFunction(_ bank: [MLXArray], layer: Int) -> MLXArray {
        depthAttention(bank, query: query[layer])
    }
}

final class Inkling2MessageGate: Module {
    @ModuleInfo(key: "down_proj") var down: Linear
    @ModuleInfo(key: "forget_gate_proj") var forget: Linear
    @ModuleInfo(key: "message_gate_proj") var message: Linear

    init(_ dims: Int, rank: Int) {
        _down.wrappedValue = Linear(2 * dims, rank, bias: false)
        _forget.wrappedValue = Linear(rank, dims, bias: false)
        _message.wrappedValue = Linear(rank, dims, bias: false)
    }

    func callAsFunction(_ x: MLXArray, _ msg: MLXArray) -> MLXArray {
        let reduced = down(
            concatenated([inkling2RMS(x), inkling2RMS(msg)], axis: -1).asType(down.weight.dtype)
        )
        .asType(.float32)
        return (1 - tanh(forget(reduced))) * x + tanh(message(reduced)) * msg
    }
}

final class Inkling2ShortConvolution: Module {
    @ModuleInfo var conv1d: Conv1d
    let size: Int

    init(_ dims: Int, size: Int) {
        self.size = size
        _conv1d.wrappedValue = Conv1d(
            inputChannels: dims, outputChannels: dims, kernelSize: size, groups: dims, bias: false)
    }

    func callAsFunction(_ x: MLXArray, cache: ArraysCache?, index: Int) -> MLXArray {
        if !training, let cache, size == 4,
            let (output, history) = inkling2FusedShortConvolution(
                x, weight: conv1d.weight, history: cache[index])
        {
            cache[index] = history
            return output
        }
        let window = inkling2ConvolutionWindow(x, size: size, cache: cache, index: index)
        let out = conv1d(window.asType(conv1d.weight.dtype)).asType(.float32)
        return ((out + x.asType(.float32)) / sqrt(Float(size + 1))).asType(x.dtype)
    }
}

// Adapted from Neywa-Labs/mlx-vlm#2796. Portions copyright © 2025 Prince Canuma (MIT; see LICENSE).
private let inkling2ShortConvolutionKernel = MLXFast.metalKernel(
    name: "inkling2_short_convolution",
    inputNames: ["x", "weight", "history"], outputNames: ["out", "next_history"],
    source: """
        uint i = thread_position_in_grid.x;
        int length = x_shape[1], channels = x_shape[2];
        if (i >= x_shape[0] * length * channels) return;
        int c = i % channels, t = (i / channels) % length, b = i / (channels * length);
        int x_base = b * x_strides[0] + c * x_strides[2];
        int h_base = b * history_strides[0] + c * history_strides[2];
        int w_base = c * weight_strides[0];
        float sum = 0;
        for (int j = 0; j < 4; ++j) {
            int p = t + j - 3;
            T sample = p < 0 ? T(history[h_base + (p + 3) * history_strides[1]])
                : T(x[x_base + p * x_strides[1]]);
            sum = fma(float(sample), float(weight[w_base + j * weight_strides[1]]), sum);
        }
        // Conv1d rounds to the weight dtype before the residual addition.
        out[i] = U((float(T(sum)) + float(x[x_base + t * x_strides[1]])) / 2.23606797749979f);
        if (t == 0) {
            for (int j = 0; j < 3; ++j) {
                int p = length + j - 3;
                next_history[(b * 3 + j) * channels + c] = p < 0
                    ? float(history[h_base + (p + 3) * history_strides[1]])
                    : float(x[x_base + p * x_strides[1]]);
            }
        }
        """,
    ensureRowContiguous: false)

private func inkling2FusedShortConvolution(_ x: MLXArray, weight: MLXArray, history: MLXArray?)
    -> (MLXArray, MLXArray)?
{
    guard Device.defaultDevice().deviceType == .gpu,
        weight.dtype == .bfloat16, x.dtype == .bfloat16 || x.dtype == .float32,
        (1 ... 4).contains(x.dim(0)), (1 ... 8).contains(x.dim(1)),
        x.dim(2) > 0, x.dim(2).isMultiple(of: 128)
    else { return nil }
    let historyShape = [x.dim(0), 3, x.dim(2)]
    if let history, history.dtype != .float32 || history.shape != historyShape { return nil }
    let history = history ?? MLXArray.zeros(historyShape)
    let result = inkling2ShortConvolutionKernel(
        [x, weight, history], template: [("T", weight.dtype), ("U", x.dtype)],
        grid: (x.size, 1, 1), threadGroup: (256, 1, 1),
        outputShapes: [x.shape, historyShape], outputDTypes: [x.dtype, .float32])
    return (result[0], result[1])
}

private func inkling2ConvolutionWindow(_ x: MLXArray, size: Int, cache: ArraysCache?, index: Int)
    -> MLXArray
{
    let history = cache?[index] ?? MLXArray.zeros([x.dim(0), size - 1, x.dim(2)])
    let window = concatenated([history, x.asType(.float32)], axis: 1)
    if let cache {
        // Gather a copy so a short state does not retain the whole prefill buffer.
        cache[index] = take(window, MLXArray(x.dim(1) ..< window.dim(1)), axis: 1)
    }
    return window
}

final class Inkling2DynamicConvolution: Module {
    @ParameterInfo(key: "static_weight") var staticWeight: MLXArray
    @ModuleInfo(key: "weight_proj") var weightProjection: Linear
    let heads: Int
    let size: Int

    init(_ dims: Int, inputSize: Int, heads: Int, size: Int) {
        self.heads = heads
        self.size = size
        _staticWeight.wrappedValue = .zeros([size, dims])
        _weightProjection.wrappedValue = Linear(inputSize, heads * size, bias: false)
    }

    func callAsFunction(_ x: MLXArray, input: MLXArray, cache: ArraysCache?, index: Int) -> MLXArray
    {
        let (b, length, channels) = (x.dim(0), x.dim(1), x.dim(2))
        let dynamic = weightProjection(input).asType(.float32).reshaped(b, length, heads, 1, size)
        let fixed = staticWeight.asType(.float32).T.reshaped(heads, channels / heads, size)
        let window = inkling2ConvolutionWindow(x, size: size, cache: cache, index: index)
        let taps = (0 ..< size).map { lag in
            let start = size - 1 - lag
            return window[0..., start ..< (start + length), 0...]
        }
        let values = stacked(taps, axis: -1).reshaped(b, length, heads, channels / heads, size)
        let filtered = (values * (fixed + dynamic)).sum(axis: -1).reshaped(x.shape)
        return ((filtered + x.asType(.float32)) / sqrt(Float(2 * size + 1))).asType(x.dtype)
    }
}

final class Inkling2Clip: Module {
    let scale: MLXArray
    let threshold: Float

    init(_ heads: Int, _ dims: Int, threshold: Float) {
        self.scale = .ones([heads, dims])
        self.threshold = threshold
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        Self.clip(x, scale: scale, threshold: threshold)
    }

    static func clip(_ x: MLXArray, scale: MLXArray? = nil, threshold: Float) -> MLXArray {
        let values = x.asType(.float32)
        let scaled = scale.map { values * $0 } ?? values
        let norm = sqrt(square(scaled).sum(axis: -1, keepDims: true))
        return (scaled * minimum(threshold / (norm + 1e-6), 1)).asType(x.dtype)
    }
}

// Adapted from Neywa-Labs/mlx-vlm#2797. Portions copyright © 2025 Prince Canuma (MIT; see LICENSE).
// Copyright © 2026 Neywa Labs Inc, Abdur Rahim
private let inkling2PrepareAttentionHeads = MLXFast.metalKernel(
    name: "inkling2_prepare_attention_heads",
    inputNames: ["q", "k", "v", "r", "q_scale", "r_scale", "params"],
    outputNames: ["qo", "ko", "vo", "ro"],
    source: """
        // One SIMD group per head and token. MLX makes the inputs row-contiguous.
        const uint lane = thread_index_in_simdgroup;
        const uint heads = q_shape[2], kv_heads = k_shape[2];
        const uint slot = threadgroup_position_in_grid.y;
        const uint row = threadgroup_position_in_grid.z;
        if (slot >= heads + 2 * kv_heads) {
            if (lane >= 16) return;
            const uint head = slot - heads - 2 * kv_heads;
            const uint base = (row * heads + head) * 16;
            // Match MLX's sequential reduction for a 16-element head.
            float sum = 0, own = 0;
            for (uint i = 0; i < 16; ++i) {
                float x = float(r[base + i]) * float(r_scale[head * 16 + i]);
                const float square = x * x;
                sum += square;
                if (i == lane) own = x;
            }
            float ratio = params[1] / (metal::precise::sqrt(sum) + 1e-6f);
            ro[base + lane] = bfloat16_t(own * (ratio > 1.0f ? 1.0f : ratio));
            return;
        }
        const bool query = slot < heads;
        const bool value = slot >= heads + kv_heads;
        const uint head = query ? slot : slot - heads - (value ? kv_heads : 0);
        const uint offset = head * 128 + lane * 4;
        const uint base = row * (query ? heads : kv_heads) * 128 + offset;
        auto input = query ? q : (value ? v : k);
        auto output = query ? qo : (value ? vo : ko);
        // Match MLX's 128-element reduction and round each square to FP32.
        float xs[4], sum = 0;
        for (uint i = 0; i < 4; ++i) {
            xs[i] = float(input[base + i]);
            if (query) xs[i] *= float(q_scale[offset + i]);
            const float square = xs[i] * xs[i];
            sum += square;
        }
        sum = simd_sum(sum);
        float factor;
        if (value) {
            factor = metal::precise::rsqrt(sum / 128.0f + params[2]);
        } else {
            float ratio = params[0] / (metal::precise::sqrt(sum) + 1e-6f);
            // Unlike fmin, this propagates a NaN norm like MLX minimum.
            factor = ratio > 1.0f ? 1.0f : ratio;
        }
        for (uint i = 0; i < 4; ++i) output[base + i] = bfloat16_t(xs[i] * factor);
        """)

final class Inkling2RelativeLogits: Module {
    let proj: MLXArray

    init(_ dims: Int, extent: Int) { proj = .zeros([dims, extent]) }

    func callAsFunction(_ x: MLXArray) -> MLXArray { matmul(x, proj.asType(x.dtype)) }
}

final class Inkling2Attention: Module {
    @ModuleInfo(key: "q_proj") var q: Linear
    @ModuleInfo(key: "k_proj") var k: Linear
    @ModuleInfo(key: "v_proj") var v: Linear
    @ModuleInfo(key: "r_proj") var r: Linear
    @ModuleInfo(key: "o_proj") var o: Linear
    @ModuleInfo(key: "gate_proj") var gate: Linear
    @ModuleInfo(key: "sink_proj") var sink: Linear
    @ModuleInfo(key: "k_sconv") var kConv: Module
    @ModuleInfo(key: "v_sconv") var vConv: Module
    @ModuleInfo(key: "q_l2_clip") var qClip: Inkling2Clip
    @ModuleInfo(key: "rel_l2_clip") var rClip: Inkling2Clip
    @ModuleInfo(key: "rel_logits_proj") var relative: Inkling2RelativeLogits

    let c: Inkling2Configuration.Text
    let heads: Int
    let kvHeads: Int
    let headDim: Int
    let window: Int
    let extent: Int

    // These constants are not checkpoint parameters.
    private struct HeadParameters { let array: MLXArray }
    private let headParameters: HeadParameters

    init(_ c: Inkling2Configuration.Text, sliding: Bool) {
        self.c = c
        headParameters = HeadParameters(array: MLXArray([c.qkClip, c.relativeClip, c.normEps]))
        heads = sliding ? c.slidingHeads : c.numHeads
        kvHeads = sliding ? c.slidingKVHeads : c.kvHeads
        headDim = sliding ? c.slidingHeadDim : c.headDim
        window = sliding ? c.slidingWindow : 0
        extent = sliding ? c.slidingWindow : c.relativeExtent
        let hidden = c.hiddenSize
        let qSize = heads * headDim
        let kvSize = kvHeads * headDim
        _q.wrappedValue = Linear(hidden, qSize, bias: false)
        _k.wrappedValue = Linear(hidden, kvSize, bias: false)
        _v.wrappedValue = Linear(hidden, kvSize, bias: false)
        _r.wrappedValue = Linear(hidden, heads * c.relativeDim, bias: false)
        _o.wrappedValue = Linear(qSize, hidden, bias: false)
        _gate.wrappedValue = Linear(hidden, qSize, bias: false)
        _sink.wrappedValue = Linear(hidden, heads, bias: false)
        if sliding {
            _kConv.wrappedValue = Inkling2ShortConvolution(kvSize, size: c.convSize)
            _vConv.wrappedValue = Inkling2ShortConvolution(kvSize, size: c.convSize)
        } else {
            _kConv.wrappedValue = Inkling2DynamicConvolution(
                kvSize, inputSize: hidden, heads: kvHeads, size: c.convSize)
            _vConv.wrappedValue = Inkling2DynamicConvolution(
                kvSize, inputSize: hidden, heads: kvHeads, size: c.convSize)
        }
        _qClip.wrappedValue = Inkling2Clip(heads, headDim, threshold: c.qkClip)
        _rClip.wrappedValue = Inkling2Clip(heads, c.relativeDim, threshold: c.relativeClip)
        _relative.wrappedValue = Inkling2RelativeLogits(c.relativeDim, extent: extent)
    }

    func prepareHeads(
        _ q: MLXArray, _ k: MLXArray, _ v: MLXArray, _ r: MLXArray, cached: Bool
    ) -> (queries: MLXArray, keys: MLXArray, values: MLXArray, relative: MLXArray) {
        if !training, cached, q.dim(0) == 1, (1 ... 8).contains(q.dim(1)),
            headDim == 128, c.relativeDim == 16,
            Device.defaultDevice().deviceType == .gpu,
            [q, k, v, r, qClip.scale, rClip.scale].allSatisfy({ $0.dtype == .bfloat16 })
        {
            let result = inkling2PrepareAttentionHeads(
                [q, k, v, r, qClip.scale, rClip.scale, headParameters.array],
                grid: (32, 2 * (heads + kvHeads), q.dim(1)), threadGroup: (32, 1, 1),
                outputShapes: [q.shape, k.shape, v.shape, r.shape],
                outputDTypes: [.bfloat16, .bfloat16, .bfloat16, .bfloat16])
            return (result[0], result[1], result[2], result[3])
        }
        return (
            qClip(q), Inkling2Clip.clip(k, threshold: c.qkClip),
            inkling2RMS(v, eps: c.normEps).asType(v.dtype), rClip(r)
        )
    }

    func callAsFunction(
        _ qInput: MLXArray, _ kInput: MLXArray, _ vInput: MLXArray, cache: CacheList?
    ) -> MLXArray {
        let kv = cache?[0]
        let conv = cache?[1] as? ArraysCache
        let (b, length) = (qInput.dim(0), qInput.dim(1))
        let offset = kv?.offset ?? 0
        let queryProjection = q(qInput).reshaped(b, length, heads, headDim)
        let relativeProjection = r(qInput).reshaped(b, length, heads, c.relativeDim)
        var keys = k(kInput)
        var values = v(vInput)
        if window > 0 {
            keys = (kConv as! Inkling2ShortConvolution)(keys, cache: conv, index: 0)
            values = (vConv as! Inkling2ShortConvolution)(values, cache: conv, index: 1)
        } else {
            keys = (kConv as! Inkling2DynamicConvolution)(
                keys, input: kInput, cache: conv, index: 0)
            values = (vConv as! Inkling2DynamicConvolution)(
                values, input: vInput, cache: conv, index: 1)
        }
        var prepared = prepareHeads(
            queryProjection, keys.reshaped(b, length, kvHeads, headDim),
            values.reshaped(b, length, kvHeads, headDim), relativeProjection, cached: kv != nil)
        if window <= 0 {
            let positions = MLXArray((offset + 1) ... (offset + length)).asType(.float32)
            let tau = (1 + c.logScalingAlpha * log(maximum(positions / c.logScalingFloor, 1)))
                .reshaped(length, 1, 1)
            prepared.queries = (prepared.queries.asType(.float32) * tau).asType(
                prepared.queries.dtype)
            prepared.relative =
                (prepared.relative.asType(.float32) * tau).asType(prepared.relative.dtype)
        }
        let queries = prepared.queries.transposed(0, 2, 1, 3)
        keys = prepared.keys.transposed(0, 2, 1, 3)
        values = prepared.values.transposed(0, 2, 1, 3)
        let cacheState = AttentionKVState.update(keys: keys, values: values, cache: kv)
        let rotating = kv as? RotatingKVCache
        switch cacheState {
        case .regular(let cachedKeys, let cachedValues):
            let ordered = length == 1 ? rotating?.currentKeyValues() : nil
            (keys, values) = ordered ?? (cachedKeys, cachedValues)
        case .quantized(let packedKeys, let packedValues, let groupSize, let bits, let mode):
            // The compressed attention kernels do not take per-query sinks.
            keys = dequantized(
                packedKeys.0, scales: packedKeys.1, biases: packedKeys.2,
                groupSize: groupSize, bits: bits, mode: mode, dtype: keys.dtype)
            values = dequantized(
                packedValues.0, scales: packedValues.1, biases: packedValues.2,
                groupSize: groupSize, bits: bits, mode: mode, dtype: values.dtype)
        case .native(let cache, _):
            (keys, values) = cache.currentKeyValues()!
        }
        let bias = relative(prepared.relative).transposed(0, 2, 1, 3)
        let out = attend(
            queries, keys, values, bias: bias, sinks: sink(qInput), offset: offset,
            capacity: rotating?.maxSize, keep: rotating?.keepCount ?? 0)
        let gates = gate(qInput)
        let gated =
            out.transposed(0, 2, 1, 3).reshaped(gates.shape).asType(.float32)
            * sigmoid(gates.asType(.float32))
        return o(gated.asType(gates.dtype))
    }

    private func attend(
        _ q: MLXArray, _ k: MLXArray, _ v: MLXArray, bias: MLXArray, sinks: MLXArray,
        offset: Int, capacity: Int?, keep: Int
    ) -> MLXArray {
        let (b, length, keys) = (q.dim(0), q.dim(2), k.dim(2))
        let end = offset + length
        let keyIndices = MLXArray(0 ..< keys)
        let pinned = keyIndices .< keep
        // Pinned keys keep their original positions even when the recent tail has wrapped.
        let keyPositions =
            keep == 0
            ? keyIndices + (end - keys) : which(pinned, keyIndices, keyIndices + (end - keys))
        let distance = MLXArray(offset ..< end).expandedDimensions(axis: -1) - keyPositions
        var visible = distance .>= 0
        let recentWindow = capacity.map { $0 - keep } ?? window
        if recentWindow > 0 { visible = visible .&& (pinned .|| (distance .< recentWindow)) }
        let index = broadcast(
            clip(distance, min: 0, max: extent - 1), to: [b, heads, length, keys])
        let relativeBias = takeAlong(bias, index, axis: -1)
        let mask = which(visible, which(distance .< extent, relativeBias, 0), -Float.infinity)
        let scale = 1 / sqrt(Float(headDim))
        if b == 1 && length == 1 {
            return MLXFast.scaledDotProductAttention(
                queries: q, keys: k, values: v, scale: scale, mask: mask.asType(q.dtype),
                sinks: sinks.reshaped(heads).asType(q.dtype))
        }
        let group = heads / kvHeads
        let queries = q.asType(.float32).reshaped(b, kvHeads, group, length, headDim)
        let keysT = k.asType(.float32).swappedAxes(-1, -2).expandedDimensions(axis: 2)
        let scores =
            matmul(queries, keysT) * scale
            + mask.asType(.float32).reshaped(b, kvHeads, group, length, keys)
        let sinkScores = sinks.asType(.float32).transposed(0, 2, 1).reshaped(
            b, kvHeads, group, length, 1)
        let probs = softmax(concatenated([scores, sinkScores], axis: -1), axis: -1)[
            .ellipsis, ..<keys]
        return matmul(probs.asType(v.dtype), v.expandedDimensions(axis: 2)).reshaped(
            b, heads, length, headDim)
    }
}

final class Inkling2DecoderLayer: Module {
    @ModuleInfo(key: "attention_input") var attentionInput: Inkling2DepthAttention?
    @ModuleInfo(key: "mlp_input") var mlpInput: Inkling2DepthAttention
    @ModuleInfo(key: "self_attn") var attention: Inkling2Attention
    @ModuleInfo(key: "input_layernorm") var inputNorm: RMSNorm?
    @ModuleInfo(key: "q_input_layernorm") var qNorm: RMSNorm?
    @ModuleInfo(key: "k_input_layernorm") var kNorm: RMSNorm?
    @ModuleInfo(key: "v_input_layernorm") var vNorm: RMSNorm?
    @ModuleInfo(key: "post_attention_layernorm") var postNorm: RMSNorm
    @ModuleInfo(key: "post_attention_convolution") var postAttentionConv: Inkling2ShortConvolution
    @ModuleInfo(key: "post_mlp_convolution") var postMLPConv: Inkling2ShortConvolution
    @ModuleInfo(key: "q_message_gate") var qMessage: Inkling2MessageGate?
    @ModuleInfo(key: "k_message_gate") var kMessage: Inkling2MessageGate?
    @ModuleInfo(key: "v_message_gate") var vMessage: Inkling2MessageGate?
    @ModuleInfo(key: "mlp_message_gate") var mlpMessage: Inkling2MessageGate?
    @ModuleInfo var mlp: Inkling2MoE

    let boundary: Bool
    let sliding: Bool

    init(_ c: Inkling2Configuration.Text, index: Int) {
        boundary = index.isMultiple(of: c.blockSize)
        sliding = c.localLayerIDs.contains(index)
        let dims = c.hiddenSize
        if index > 0 {
            _attentionInput.wrappedValue = Inkling2DepthAttention(
                dimensions: dims, queries: sliding ? 1 : 3)
        }
        _mlpInput.wrappedValue = Inkling2DepthAttention(dimensions: dims)
        _attention.wrappedValue = Inkling2Attention(c, sliding: sliding)
        if sliding {
            _inputNorm.wrappedValue = RMSNorm(dimensions: dims, eps: c.normEps)
        } else {
            _qNorm.wrappedValue = RMSNorm(dimensions: dims, eps: c.normEps)
            _kNorm.wrappedValue = RMSNorm(dimensions: dims, eps: c.normEps)
            _vNorm.wrappedValue = RMSNorm(dimensions: dims, eps: c.normEps)
        }
        _postNorm.wrappedValue = RMSNorm(dimensions: dims, eps: c.normEps)
        _postAttentionConv.wrappedValue = Inkling2ShortConvolution(dims, size: c.convSize)
        _postMLPConv.wrappedValue = Inkling2ShortConvolution(dims, size: c.convSize)
        _mlp.wrappedValue = Inkling2MoE(c)
        if c.core.contains(index) {
            let rank = c.loop.gateRank
            _qMessage.wrappedValue = Inkling2MessageGate(dims, rank: rank)
            _kMessage.wrappedValue = Inkling2MessageGate(dims, rank: rank)
            _vMessage.wrappedValue = Inkling2MessageGate(dims, rank: rank)
            _mlpMessage.wrappedValue = Inkling2MessageGate(dims, rank: rank)
        }
    }

    func callAsFunction(
        _ x: MLXArray, blocks: inout [MLXArray], cache: CacheList?, messages: MLXArray?
    ) -> MLXArray {
        let normed = inkling2RMS(x)
        let inputs = attentionInput?(blocks, normed)
        var q = inputs?[.ellipsis, 0, 0...] ?? x
        var k = sliding ? q : (inputs?[.ellipsis, 1, 0...] ?? x)
        var v = sliding ? q : (inputs?[.ellipsis, 2, 0...] ?? x)
        if let messages, let qMessage, let kMessage, let vMessage {
            q = qMessage(q, messages[.ellipsis, 0, 0...])
            k = kMessage(k, messages[.ellipsis, 1, 0...])
            v = vMessage(v, messages[.ellipsis, 2, 0...])
        }
        q = (inputNorm ?? qNorm!)(q).asType(x.dtype)
        if sliding && messages == nil {
            k = q
            v = q
        } else {
            k = (inputNorm ?? kNorm!)(k).asType(x.dtype)
            v = (inputNorm ?? vNorm!)(v).asType(x.dtype)
        }
        let conv = cache?[1] as? ArraysCache
        let attended = attention(q, k, v, cache: cache)
        var residual = postAttentionConv(attended, cache: conv, index: 2).asType(.float32)
        if boundary {
            blocks.append(normed)
        } else {
            residual = residual + x.asType(.float32)
        }
        var mlpStates = mlpInput(blocks, inkling2RMS(residual))[.ellipsis, 0, 0...]
        if let messages, let mlpMessage {
            mlpStates = mlpMessage(mlpStates, messages[.ellipsis, 3, 0...])
        }
        let out = postMLPConv(mlp(postNorm(mlpStates).asType(x.dtype)), cache: conv, index: 3)
        return (residual + out.asType(.float32)).asType(x.dtype)
    }
}

final class Inkling2ExpertLinear: Module {
    let weight: MLXArray
    @ParameterInfo var scales: MLXArray?
    @ParameterInfo(key: "global_scale") var globalScale: MLXArray?
    let mode: QuantizationMode?

    init(
        weight: MLXArray, scales: MLXArray? = nil, globalScale: MLXArray? = nil,
        mode: QuantizationMode? = nil
    ) {
        self.weight = weight
        self.mode = mode
        self._scales.wrappedValue = scales
        self._globalScale.wrappedValue = globalScale
    }

    func callAsFunction(_ x: MLXArray, _ indices: MLXArray, sorted: Bool) -> MLXArray {
        if let scales, let mode {
            return gatherQuantizedMM(
                x, weight, scales: scales, rhsIndices: indices, mode: mode,
                globalScale: globalScale, sortedIndices: sorted)
        }
        return gatherMM(x, weight.swappedAxes(-1, -2), rhsIndices: indices, sortedIndices: sorted)
    }
}

final class Inkling2Experts: Module {
    @ModuleInfo(key: "gate_up_proj") var gateUp: Inkling2ExpertLinear
    @ModuleInfo(key: "down_proj") var down: Inkling2ExpertLinear
    let c: Inkling2Configuration.Text

    init(_ c: Inkling2Configuration.Text) {
        self.c = c
        _gateUp.wrappedValue = Inkling2ExpertLinear(
            weight: .zeros([c.experts, 2 * c.intermediateSize, c.hiddenSize]))
        _down.wrappedValue = Inkling2ExpertLinear(
            weight: .zeros([c.experts, c.hiddenSize, c.intermediateSize]))
    }

    func prepare(_ weights: [String: MLXArray], prefix: String) throws {
        var replacements = [(String, Module)]()
        for (name, input, output) in [
            ("gate_up_proj", c.hiddenSize, 2 * c.intermediateSize),
            ("down_proj", c.intermediateSize, c.hiddenSize),
        ] {
            let path = "\(prefix).\(name)"
            guard let scales = weights["\(path).scales"] else { continue }
            let experts = c.experts
            guard let weight = weights["\(path).weight"], weight.dtype == .uint32,
                scales.dtype == .uint8
            else {
                throw ModelFactoryError.invalidConfiguration(
                    "Invalid Inkling 2 expert weights at \(path)")
            }
            let globalScale = weights["\(path).global_scale"]
            let mode: QuantizationMode
            if weight.shape == [experts, output, input / 8],
                scales.shape == [experts, output, input / 16]
            {
                mode = .nvfp4
            } else if weight.shape == [experts, output, input / 4],
                scales.shape == [experts, output, input / 32]
            {
                mode = .mxfp8
            } else {
                throw ModelFactoryError.invalidConfiguration(
                    "Unsupported Inkling 2 expert layout at \(path)")
            }
            guard mode == .nvfp4 ? globalScale?.shape == [experts] : globalScale == nil else {
                throw ModelFactoryError.invalidConfiguration(
                    "Invalid Inkling 2 global scale at \(path)")
            }
            replacements.append(
                (
                    name,
                    Inkling2ExpertLinear(
                        weight: weight, scales: scales, globalScale: globalScale, mode: mode)
                ))
        }
        try update(modules: ModuleChildren.unflattened(replacements), verify: [.noUnusedKeys])
    }

    func callAsFunction(_ x: MLXArray, _ indices: MLXArray) -> MLXArray {
        var inputs = x.expandedDimensions(axes: [-2, -3])
        var selected = indices
        var inverse: MLXArray?
        if indices.size >= 64 {
            (inputs, selected, inverse) = gatherSort(x: inputs, indices: indices)
        }
        let pair = gateUp(inputs, selected, sorted: inverse != nil)
        let gate = pair[.ellipsis, .stride(by: 2)].asType(.float32)
        let up = pair[.ellipsis, .stride(from: 1, by: 2)].asType(.float32)
        let cappedGate = tanh(gate / c.gateCap) * c.gateCap
        let cappedUp = tanh(up / c.upCap) * c.upCap
        let active = cappedGate * sigmoid(gate) * cappedUp
        var out = down(active.asType(pair.dtype), selected, sorted: inverse != nil)
        if let inverse { out = scatterUnsort(x: out, invOrder: inverse, shape: indices.shape) }
        return out.squeezed(axis: -2)
    }
}

final class Inkling2Router: Module {
    let weight: MLXArray
    @ParameterInfo(key: "e_score_correction_bias") var correction: MLXArray

    init(_ c: Inkling2Configuration.Text) {
        weight = .zeros([c.experts, c.hiddenSize])
        _correction.wrappedValue = .zeros([c.experts])
    }
}

final class Inkling2MoE: Module {
    @ModuleInfo var gate: Inkling2Router
    @ModuleInfo var experts: Inkling2Experts
    let c: Inkling2Configuration.Text

    init(_ c: Inkling2Configuration.Text) {
        self.c = c
        _gate.wrappedValue = Inkling2Router(c)
        _experts.wrappedValue = Inkling2Experts(c)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let scores = sigmoid(matmul(x.asType(.float32), gate.weight.T))
        let k = c.expertsPerToken
        let indices = argPartition(-(scores + gate.correction), kth: k - 1, axis: -1)[
            .ellipsis, ..<k]
        let selected = takeAlong(scores, indices, axis: -1)
        let routing = selected / (selected.sum(axis: -1, keepDims: true) + 1e-20) * c.routeScale
        return (experts(x, indices).asType(.float32) * routing.expandedDimensions(axis: -1))
            .sum(axis: -2).asType(x.dtype)
    }
}
