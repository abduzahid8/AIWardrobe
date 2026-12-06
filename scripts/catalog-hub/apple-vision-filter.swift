import Foundation
import Vision
import ImageIO
import CoreGraphics

struct VisionResult: Encodable {
    let path: String
    let width: Int
    let height: Int
    let faceCount: Int
    let maxFaceConfidence: Double
    let humanCount: Int
    let maxHumanConfidence: Double
    let poseCount: Int
    let poseKeypointsCount: Int
    let error: String?
}

func inspectImage(at filePath: String) -> VisionResult {
    let url = URL(fileURLWithPath: filePath)
    guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
          let cgImage = CGImageSourceCreateImageAtIndex(src, 0, nil) else {
        return VisionResult(
            path: filePath,
            width: 0,
            height: 0,
            faceCount: 0,
            maxFaceConfidence: 0.0,
            humanCount: 0,
            maxHumanConfidence: 0.0,
            poseCount: 0,
            poseKeypointsCount: 0,
            error: "Failed to decode image"
        )
    }

    let width = cgImage.width
    let height = cgImage.height

    let faceReq = VNDetectFaceRectanglesRequest()
    let humanFullReq = VNDetectHumanRectanglesRequest()
    humanFullReq.upperBodyOnly = false
    let humanUpperReq = VNDetectHumanRectanglesRequest()
    humanUpperReq.upperBodyOnly = true
    let poseReq = VNDetectHumanBodyPoseRequest()

    let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])
    var errorMessages: [String] = []

    do {
        try handler.perform([faceReq, humanFullReq, humanUpperReq, poseReq])
    } catch {
        // Fallback: run each request individually so one unsupported/failed request does not zero out others
        for req in [faceReq, humanFullReq, humanUpperReq, poseReq] as [VNRequest] {
            do {
                try handler.perform([req])
            } catch let reqErr {
                errorMessages.append(reqErr.localizedDescription)
            }
        }
    }

    let faces = faceReq.results ?? []
    let faceCount = faces.count
    let maxFaceConfidence = faces.map { Double($0.confidence) }.max() ?? 0.0

    let fullHumans = humanFullReq.results ?? []
    let upperHumans = humanUpperReq.results ?? []
    let humanCount = max(fullHumans.count, upperHumans.count)
    let maxHumanConfidence = max(
        fullHumans.map { Double($0.confidence) }.max() ?? 0.0,
        upperHumans.map { Double($0.confidence) }.max() ?? 0.0
    )

    let poses = poseReq.results ?? []
    let poseCount = poses.count
    var poseKeypointsCount = 0
    for obs in poses {
        if let points = try? obs.recognizedPoints(.all) {
            for (_, pt) in points {
                if pt.confidence >= 0.2 {
                    poseKeypointsCount += 1
                }
            }
        }
    }

    return VisionResult(
        path: filePath,
        width: width,
        height: height,
        faceCount: faceCount,
        maxFaceConfidence: (maxFaceConfidence * 10000).rounded() / 10000,
        humanCount: humanCount,
        maxHumanConfidence: (maxHumanConfidence * 10000).rounded() / 10000,
        poseCount: poseCount,
        poseKeypointsCount: poseKeypointsCount,
        error: errorMessages.isEmpty ? nil : errorMessages.joined(separator: "; ")
    )
}

func emitJsonLine(_ result: VisionResult) {
    let encoder = JSONEncoder()
    encoder.outputFormatting = []
    if let data = try? encoder.encode(result), let str = String(data: data, encoding: .utf8) {
        print(str)
        fflush(stdout)
    }
}

func parseInputPath(from line: String) -> String? {
    let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
    if trimmed.isEmpty { return nil }
    if trimmed.hasPrefix("{"), let data = trimmed.data(using: .utf8),
       let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
       let p = obj["path"] as? String {
        return p
    }
    return trimmed
}

let args = Array(CommandLine.arguments.dropFirst())
if args.contains("--jsonl-stdin") {
    while let line = readLine(strippingNewline: true) {
        if let imgPath = parseInputPath(from: line) {
            emitJsonLine(inspectImage(at: imgPath))
        }
    }
} else if args.isEmpty {
    fputs("Usage: apple-vision-filter [--jsonl-stdin | <imagePath>...]\n", stderr)
    exit(1)
} else {
    for arg in args {
        emitJsonLine(inspectImage(at: arg))
    }
}
