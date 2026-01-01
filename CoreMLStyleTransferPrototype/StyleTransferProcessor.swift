import CoreML
import CoreImage
import AppKit
import Combine

@MainActor
class StyleTransferProcessor: ObservableObject {
    private var model: MLModel?
    private let ciContext = CIContext()

    @Published var isLoading = true
    @Published var error: String?
    @Published var styledImage: CGImage?

    init() {
        loadModel()
    }

    private func loadModel() {
        Task {
            do {
                let config = MLModelConfiguration()
                config.computeUnits = .all  // Use Neural Engine when available

                // Load the compiled model
                let modelURL = Bundle.main.url(forResource: "candy", withExtension: "mlmodelc")
                    ?? Bundle.main.url(forResource: "candy", withExtension: "mlpackage")

                guard let url = modelURL else {
                    error = "Model file not found in bundle"
                    isLoading = false
                    return
                }

                model = try await MLModel.load(contentsOf: url, configuration: config)
                isLoading = false
            } catch {
                self.error = "Failed to load model: \(error.localizedDescription)"
                isLoading = false
            }
        }
    }

    func processImage(_ inputImage: NSImage) {
        guard let model = model else {
            error = "Model not loaded"
            return
        }

        Task {
            do {
                // Convert NSImage to CVPixelBuffer
                guard let pixelBuffer = createPixelBuffer(from: inputImage, size: CGSize(width: 512, height: 512)) else {
                    error = "Failed to create pixel buffer from image"
                    return
                }

                // Create input feature provider
                let inputFeature = try MLDictionaryFeatureProvider(dictionary: [
                    "inputImage": MLFeatureValue(pixelBuffer: pixelBuffer)
                ])

                // Run inference
                let output = try await model.prediction(from: inputFeature)

                // Get output tensor and convert to image
                guard let outputValue = output.featureValue(for: "outputImage"),
                      let multiArray = outputValue.multiArrayValue else {
                    error = "Failed to get output from model"
                    return
                }

                // Convert MLMultiArray to CGImage
                guard let outputImage = createImage(from: multiArray) else {
                    error = "Failed to convert output to image"
                    return
                }

                styledImage = outputImage
            } catch {
                self.error = "Inference failed: \(error.localizedDescription)"
            }
        }
    }

    private func createPixelBuffer(from image: NSImage, size: CGSize) -> CVPixelBuffer? {
        // Create a pixel buffer
        var pixelBuffer: CVPixelBuffer?
        let attrs: [String: Any] = [
            kCVPixelBufferCGImageCompatibilityKey as String: true,
            kCVPixelBufferCGBitmapContextCompatibilityKey as String: true
        ]

        let status = CVPixelBufferCreate(
            kCFAllocatorDefault,
            Int(size.width),
            Int(size.height),
            kCVPixelFormatType_32ARGB,
            attrs as CFDictionary,
            &pixelBuffer
        )

        guard status == kCVReturnSuccess, let buffer = pixelBuffer else {
            return nil
        }

        CVPixelBufferLockBaseAddress(buffer, [])
        defer { CVPixelBufferUnlockBaseAddress(buffer, []) }

        guard let context = CGContext(
            data: CVPixelBufferGetBaseAddress(buffer),
            width: Int(size.width),
            height: Int(size.height),
            bitsPerComponent: 8,
            bytesPerRow: CVPixelBufferGetBytesPerRow(buffer),
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGImageAlphaInfo.noneSkipFirst.rawValue
        ) else {
            return nil
        }

        // Draw the image into the context
        guard let cgImage = image.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
            return nil
        }

        context.draw(cgImage, in: CGRect(origin: .zero, size: size))

        return buffer
    }

    private func createImage(from multiArray: MLMultiArray) -> CGImage? {
        // Output shape is [1, 3, 512, 512] - (batch, channels, height, width)
        let height = multiArray.shape[2].intValue
        let width = multiArray.shape[3].intValue

        // Create bitmap data
        var pixelData = [UInt8](repeating: 0, count: width * height * 4)

        let ptr = multiArray.dataPointer.bindMemory(to: Float.self, capacity: multiArray.count)

        for y in 0..<height {
            for x in 0..<width {
                let rIndex = 0 * height * width + y * width + x
                let gIndex = 1 * height * width + y * width + x
                let bIndex = 2 * height * width + y * width + x

                // Clamp values to [0, 255]
                let r = UInt8(max(0, min(255, ptr[rIndex])))
                let g = UInt8(max(0, min(255, ptr[gIndex])))
                let b = UInt8(max(0, min(255, ptr[bIndex])))

                let pixelIndex = (y * width + x) * 4
                pixelData[pixelIndex] = r
                pixelData[pixelIndex + 1] = g
                pixelData[pixelIndex + 2] = b
                pixelData[pixelIndex + 3] = 255  // Alpha
            }
        }

        let colorSpace = CGColorSpaceCreateDeviceRGB()
        guard let context = CGContext(
            data: &pixelData,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: width * 4,
            space: colorSpace,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ) else {
            return nil
        }

        return context.makeImage()
    }
}
