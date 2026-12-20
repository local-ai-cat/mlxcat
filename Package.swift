// swift-tools-version: 6.1

import Foundation
import PackageDescription

// Prototype iteration only (MTP probe, 2026-09-23): MLXCAT_MLX_SWIFT_LM_PATH points the graph at
// a local mlx-swift-lm checkout whose directory is named `mlx-swift-lm` (SwiftPM derives the
// package identity from it). Unset — every release and CI build — resolves the pinned revision.
let localMLXSwiftLM = ProcessInfo.processInfo.environment["MLXCAT_MLX_SWIFT_LM_PATH"]

let package = Package(
    name: "mlxcat",
    platforms: [
        .macOS(.v14),
        .iOS(.v17)
    ],
    products: [
        .library(
            name: "MLXCat",
            targets: ["MLXCat"]
        ),
        .library(
            name: "MLXCatHTTP",
            targets: ["MLXCatHTTP"]
        ),
        // The native MLX chat engine wired as an OpenAI-compatible backend,
        // linkable in-process (e.g. by the iOS app) without the server executable
        // or WhisperKit. This is what makes "embed the real engine" possible.
        .library(
            name: "MLXCatNative",
            targets: ["MLXCatNative"]
        ),
        .library(
            name: "MLXCatSpeech",
            targets: ["MLXCatSpeech"]
        ),
        .library(
            name: "MLXCatSpeechWhisperKit",
            targets: ["MLXCatSpeechWhisperKit"]
        ),
        .executable(
            name: "mlxcat-bench",
            targets: ["MLXCatBench"]
        ),
        .executable(
            name: "mlxcat-inkling-parity",
            targets: ["InklingReferenceProbe"]
        ),
        .executable(
            name: "mlxcat-baseline",
            targets: ["MLXCatBaseline"]
        ),
        // Library form of the baseline producer, for the on-device iOS
        // benchmark host (pkg 113 ios-row-producer).
        .library(
            name: "MLXCatBaselineKit",
            targets: ["MLXCatBaselineKit"]
        ),
        .executable(
            name: "mlxcat-http",
            targets: ["MLXCatHTTPServer"]
        )
    ],
    dependencies: [
        // Pinned by revision, not tag: 3.31.4 is the newest upstream TAG but it
        // predates the Gemma 4 loader fixes (#384/#390 build the KV-shared tail
        // without k_proj/v_proj; #408 loads shards by index). Verified 2026-07-21
        // that gemma-4-12B/E2B/E4B QAT all load and generate at this revision and
        // fail to load before it. Repin to a tag once upstream cuts one that
        // contains fd0f13b.
        .package(
            // atlas-open-sources/mlx-swift-lm = upstream 37688d2 plus the focused
            // Gemma4 per-row RoPE fix and its synthetic regression test. Its
            // deployment-only commit resolves mlx-swift to the SAME
            // atlas-open-sources URL the rest of this graph pins.
            //
            // Second of two stacked defects; the first was MLX's own RoPE
            // dispatch grid, carried in atlas-open-sources/mlx. `GemmaRoPEOffsetProbeTests`
            // gates both. Return to upstream if it takes the change.
            // f06888f = d28ad59 plus only the mlx-swift move below.
            url: "https://github.com/atlas-open-sources/mlx-swift-lm.git",
            revision: "f06888f43dde1b6c5fc5352ff1b25022c13accfc"
        ),
        // Upstream mlx-swift 0.33.1 with the vendored core at MLX 0.32.5, keeping
        // strict Metal 3 attention compilation in the source, generated and JIT
        // forms (tools/test-metal3-attention.py) and the precise macOS metallib.
        .package(
            url: "https://github.com/atlas-open-sources/mlx-swift",
            revision: "dffebaa4723f1e897492f347e4c80770f73203e8"
        ),
        // Same URL+version as the Local AI Chat app pins — one URL per package
        // identity across the combined graph (SwiftPM escalates the mismatch to
        // an error in future versions). Moved off the atlas-open-sources fork to
        // upstream 3.31.4 (2026-07-19): upstream now ships gemma4_unified natively.
        .package(url: "https://github.com/atlas-open-sources/swift-transformers", revision: "089cb3f02a1718b2943c7e7c4553876cd51a75d1"),
        .package(url: "https://github.com/huggingface/swift-jinja.git", from: "2.0.0"),
        // v1.2.0 (2026-12-18) is the first tag after the old main pin (dcf3a00) that we
        // can take: tagged releases ≤0.17 pinned swift-transformers <1.2, and 1.x has no
        // swift-transformers dependency at all. Pinned exact, like the revision before
        // it, so the Cat's app pin can match it one-for-one.
        .package(
            url: "https://github.com/argmaxinc/WhisperKit",
            exact: "1.2.0"
        ),
    ],
    targets: [
        .target(
            name: "MLXCat",
            dependencies: [
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
                .product(name: "MLXLLM", package: "mlx-swift-lm"),
            ]
        ),
        .executableTarget(
            name: "MLXCatMTPProbe",
            dependencies: [
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXHuggingFace", package: "mlx-swift-lm"),
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
                .product(name: "MLXLLM", package: "mlx-swift-lm"),
                .product(name: "Tokenizers", package: "swift-transformers"),
            ]
        ),
        .executableTarget(
            name: "MLXCatBench",
            dependencies: [
                "MLXCat",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXHuggingFace", package: "mlx-swift-lm"),
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
                .product(name: "MLXLLM", package: "mlx-swift-lm"),
                .product(name: "Tokenizers", package: "swift-transformers"),
            ]
        ),
        // The measurement core as a library, so an on-device XCTest can produce
        // iOS leaderboard rows through the same arms/corpus/metric as the CLI
        // (pkg 113 ios-row-producer).
        .target(
            name: "MLXCatBaselineKit",
            dependencies: [
                "MLXCat",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXHuggingFace", package: "mlx-swift-lm"),
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
                .product(name: "MLXLLM", package: "mlx-swift-lm"),
                .product(name: "MLXVLM", package: "mlx-swift-lm"),
                .product(name: "Tokenizers", package: "swift-transformers"),
            ]
        ),
        .executableTarget(
            name: "MLXCatBaseline",
            dependencies: ["MLXCatBaselineKit"]
        ),
        .target(
            name: "MLXCatHTTP",
            dependencies: []
        ),
        .target(
            name: "MLXCatNative",
            dependencies: [
                "MLXCat",
                "MLXCatHTTP",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXHuggingFace", package: "mlx-swift-lm"),
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
                .product(name: "MLXLLM", package: "mlx-swift-lm"),
                .product(name: "MLXVLM", package: "mlx-swift-lm"),
                .product(name: "Hub", package: "swift-transformers"),
                .product(name: "Tokenizers", package: "swift-transformers"),
                .product(name: "Jinja", package: "swift-jinja"),
            ]
        ),
        .target(
            name: "MLXCatSpeech",
            dependencies: []
        ),
        .target(
            name: "MLXCatSpeechWhisperKit",
            dependencies: [
                "MLXCatSpeech",
                .product(name: "WhisperKit", package: "WhisperKit"),
            ]
        ),
        .executableTarget(
            name: "MLXCatHTTPServer",
            dependencies: [
                "MLXCat",
                "MLXCatHTTP",
                "MLXCatNative",
                "MLXCatSpeech",
                "MLXCatSpeechWhisperKit",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXEmbedders", package: "mlx-swift-lm"),
                .product(name: "MLXHuggingFace", package: "mlx-swift-lm"),
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
                .product(name: "MLXLLM", package: "mlx-swift-lm"),
                .product(name: "MLXVLM", package: "mlx-swift-lm"),
                .product(name: "Tokenizers", package: "swift-transformers"),
            ]
        ),
        .executableTarget(
            name: "InklingReferenceProbe",
            dependencies: [
                "MLXCatNative",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXHuggingFace", package: "mlx-swift-lm"),
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
                .product(name: "Tokenizers", package: "swift-transformers"),
            ],
            path: "Tests/InklingReferenceProbe"
        ),
        .testTarget(
            name: "MLXCatTests",
            dependencies: [
                "MLXCat",
                "MLXCatHTTP",
                "MLXCatNative",
                "MLXCatHTTPServer",
                "MLXCatSpeech",
                "MLXCatSpeechWhisperKit",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXHuggingFace", package: "mlx-swift-lm"),
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
                .product(name: "MLXLLM", package: "mlx-swift-lm"),
                .product(name: "MLXVLM", package: "mlx-swift-lm"),
                .product(name: "Tokenizers", package: "swift-transformers"),
                .product(name: "Jinja", package: "swift-jinja"),
            ],
            resources: [
                .process("Fixtures")
            ]
        ),
    ]
)

if let localMLXSwiftLM {
    package.dependencies = package.dependencies.map { dependency in
        dependency.isMLXSwiftLM ? .package(path: localMLXSwiftLM) : dependency
    }
}

extension Package.Dependency {
    fileprivate var isMLXSwiftLM: Bool {
        if case .sourceControl(_, let location, _) = kind {
            return "\(location)".contains("mlx-swift-lm")
        }
        return false
    }
}
