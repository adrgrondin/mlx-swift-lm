// Copyright © 2026 Apple Inc.

/// LFM3 chat history, including reasoning supplied by the generation prompt.
public struct LFM3MessageGenerator: MessageGenerator {
    private let multimodal: Bool
    public init(multimodal: Bool = false) { self.multimodal = multimodal }

    public func generate(message: Chat.Message) -> Message {
        var message = message
        var reasoning = message.reasoning
        if message.role == .assistant, reasoning == nil {
            let start = "<think>"
            let content: Substring?
            if message.prefilledReasoningStartDelimiter == start {
                content = message.content[...]
            } else if message.content.hasPrefix(start) {
                content = message.content.dropFirst(start.count)
            } else {
                content = nil
            }
            if let content {
                if let end = content.range(of: "</think>") {
                    reasoning = String(content[..<end.lowerBound])
                    message.content = String(content[end.upperBound...])
                } else {
                    reasoning = String(content)
                    message.content = ""
                }
            }
        }
        var result: Message = ["role": message.role.rawValue]
        if multimodal {
            result["content"] = contentParts(for: message, layout: .imagesThenVideosThenText)
        } else {
            result["content"] = message.content
        }
        if let reasoning { result["reasoning_content"] = reasoning }
        addToolMetadata(to: &result, for: message)
        return result
    }
}
