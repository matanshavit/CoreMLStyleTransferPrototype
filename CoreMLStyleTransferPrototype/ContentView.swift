import SwiftUI
import UniformTypeIdentifiers

struct ContentView: View {
    @StateObject private var processor = StyleTransferProcessor()
    @State private var inputImage: NSImage?
    @State private var isDragging = false

    var body: some View {
        VStack(spacing: 20) {
            Text("CoreML Style Transfer")
                .font(.title)

            if processor.isLoading {
                ProgressView("Loading model...")
            } else if let error = processor.error {
                Text(error)
                    .foregroundColor(.red)
            } else {
                HStack(spacing: 20) {
                    // Input image
                    imagePanel(
                        title: "Original",
                        image: inputImage.flatMap { $0.cgImage(forProposedRect: nil, context: nil, hints: nil) },
                        placeholder: "Drop an image here"
                    )
                    .onDrop(of: [.image, .fileURL], isTargeted: $isDragging) { providers in
                        handleDrop(providers: providers)
                    }
                    .overlay(
                        RoundedRectangle(cornerRadius: 8)
                            .stroke(isDragging ? Color.accentColor : Color.clear, lineWidth: 2)
                    )

                    // Output image
                    imagePanel(
                        title: "Styled (Candy)",
                        image: processor.styledImage,
                        placeholder: "Styled output will appear here"
                    )
                }

                HStack {
                    Button("Load Image...") {
                        loadImage()
                    }

                    Button("Apply Style") {
                        if let image = inputImage {
                            processor.processImage(image)
                        }
                    }
                    .disabled(inputImage == nil)
                }
            }
        }
        .padding()
        .frame(minWidth: 800, minHeight: 600)
    }

    private func imagePanel(title: String, image: CGImage?, placeholder: String) -> some View {
        VStack {
            Text(title)
                .font(.headline)

            ZStack {
                RoundedRectangle(cornerRadius: 8)
                    .fill(Color.gray.opacity(0.1))

                if let cgImage = image {
                    Image(decorative: cgImage, scale: 1.0)
                        .resizable()
                        .scaledToFit()
                        .padding(4)
                } else {
                    Text(placeholder)
                        .foregroundColor(.secondary)
                }
            }
            .frame(width: 350, height: 350)
        }
    }

    private func loadImage() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.image]
        panel.allowsMultipleSelection = false

        if panel.runModal() == .OK, let url = panel.url {
            inputImage = NSImage(contentsOf: url)
        }
    }

    private func handleDrop(providers: [NSItemProvider]) -> Bool {
        guard let provider = providers.first else { return false }

        if provider.hasItemConformingToTypeIdentifier(UTType.image.identifier) {
            provider.loadDataRepresentation(forTypeIdentifier: UTType.image.identifier) { data, _ in
                if let data = data, let image = NSImage(data: data) {
                    DispatchQueue.main.async {
                        inputImage = image
                    }
                }
            }
            return true
        }

        if provider.hasItemConformingToTypeIdentifier(UTType.fileURL.identifier) {
            provider.loadItem(forTypeIdentifier: UTType.fileURL.identifier, options: nil) { item, _ in
                if let data = item as? Data,
                   let url = URL(dataRepresentation: data, relativeTo: nil),
                   let image = NSImage(contentsOf: url) {
                    DispatchQueue.main.async {
                        inputImage = image
                    }
                }
            }
            return true
        }

        return false
    }
}

#Preview {
    ContentView()
}
