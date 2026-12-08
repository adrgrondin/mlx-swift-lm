// Copyright © 2026 Apple Inc.

import AVFoundation
import CoreImage
import MLX
import MLXLMCommon

extension MediaProcessing {
    struct IndexedVideoFrames {
        let frames: [MLXArray]
        let seconds: [Double]
    }

    /// Selects source-frame indices and processes each selected image before decoding the next.
    static func indexedVideoFrames(
        _ video: UserInput.Video,
        indices: (Int, Double) throws -> [Int],
        processFrame: (CIImage, Int) throws -> MLXArray
    ) async throws -> IndexedVideoFrames {
        switch video.source {
        case .frames(let frames):
            guard let first = frames.first, let last = frames.last else {
                throw VLMError.processing("Video contains no frames")
            }
            let times = frames.map { $0.timeStamp.seconds }
            guard times.allSatisfy(\.isFinite),
                zip(times, times.dropFirst()).allSatisfy({ $0 < $1 })
            else {
                throw VLMError.processing("Video timestamps must be finite and increasing")
            }
            let duration = CMTimeSubtract(last.timeStamp, first.timeStamp).seconds
            let fps = frames.count > 1 ? Double(frames.count - 1) / duration : 24
            let selected = try indices(frames.count, fps)
            let processed = try selected.map { index in
                try Task.checkCancellation()
                return try processFrame(frames[index].image.asCIImage(), selected.count)
            }
            return IndexedVideoFrames(frames: processed, seconds: selected.map { times[$0] })
        case .url(let url):
            return try await indexedAssetFrames(
                AVURLAsset(url: url), indices: indices, processFrame: processFrame)
        case .avAsset(let asset):
            return try await indexedAssetFrames(asset, indices: indices, processFrame: processFrame)
        }
    }

    private static func indexedAssetFrames(
        _ asset: AVAsset,
        indices: (Int, Double) throws -> [Int],
        processFrame: (CIImage, Int) throws -> MLXArray
    ) async throws -> IndexedVideoFrames {
        guard let track = try await asset.loadTracks(withMediaType: .video).first else {
            throw VLMError.noVideoTrackFound
        }
        let nominalFPS = try await track.load(.nominalFrameRate)
        let duration = try await asset.load(.duration)
        let reader = try AVAssetReader(asset: asset)
        let output = AVAssetReaderTrackOutput(track: track, outputSettings: nil)
        output.alwaysCopiesSampleData = false
        guard reader.canAdd(output) else { throw VLMError.videoNotDecodable }
        reader.add(output)
        guard reader.startReading() else { throw reader.error ?? VLMError.videoNotDecodable }
        var times: [CMTime] = []
        while let sample = output.copyNextSampleBuffer() {
            try Task.checkCancellation()
            // Output times include edit-list offsets; zero-sample buffers are timeline markers.
            let time = CMSampleBufferGetOutputPresentationTimeStamp(sample)
            if CMSampleBufferGetNumSamples(sample) > 0, time.isNumeric { times.append(time) }
        }
        guard reader.status == .completed else { throw reader.error ?? VLMError.videoNotDecodable }
        times.sort { CMTimeCompare($0, $1) < 0 }
        guard !times.isEmpty else { throw VLMError.processing("Video contains no frames") }
        let sourceFPS = nominalFPS > 0 ? Double(nominalFPS) : Double(times.count) / duration.seconds
        // Match the released processor's normalization of container FPS metadata.
        let fps = (sourceFPS * 1e6).rounded(.toNearestOrEven) / 1e6
        let selected = try indices(times.count, fps)
        let generator = AVAssetImageGenerator(asset: asset)
        generator.appliesPreferredTrackTransform = true
        generator.requestedTimeToleranceBefore = .zero
        generator.requestedTimeToleranceAfter = .zero
        var frames: [MLXArray] = []
        for index in selected {
            try Task.checkCancellation()
            let result = try await generator.image(at: times[index])
            let image = CIImage(
                cgImage: result.image,
                options: [.colorSpace: CGColorSpace(name: CGColorSpace.sRGB)!])
            frames.append(try processFrame(image, selected.count))
        }
        return IndexedVideoFrames(frames: frames, seconds: selected.map { Double($0) / fps })
    }
}
