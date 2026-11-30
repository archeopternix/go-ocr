# Offline Pure-Go OCR
## Functional and technical specification for Codex

Version 1.1 — 27 November 2026

Changes: added pure-Go ONNX inference, configurable multilingual OCR profiles, model qualification and a staged migration from the embedded hspdf engine.

## 1. Objective

Implement a reusable, CPU-only OCR package for Go applications, particularly `md_docparser`. Convert local raster images and scanned PDF pages into recognized Unicode text with line geometry and confidence scores. Retain the existing hspdf OCR implementation as a baseline and add a configurable ONNX-based OCR pipeline using an existing pure-Go inference backend. Do not develop a general neural inference engine from scratch.

The package is a recognition component, not a complete Docling replacement. PDF layout understanding, paragraph classification, tables, semantic enrichment and Markdown serialization belong to the consuming document parser.

## 2. Mandatory constraints

- Pure Go, with `CGO_ENABLED=0`; no native shared libraries, Python, Tesseract, Microsoft ONNX Runtime (including CGO-free native bindings), subprocesses, cloud APIs or network access at runtime.
- Embedded baseline pretrained model; ONNX models and dictionaries may be embedded by the consuming application or supplied as local files. No model download or installation on first launch.
- Windows, Linux and macOS on amd64 and arm64; CPU-only operation.
- Standard Go `image.Image` as the primary input boundary.
- Use the repository's configured Go toolchain; follow idiomatic Go, concrete structs, minimal dependencies and straightforward error handling. No global mutable application state, DI framework or speculative plugin architecture.
- Preserve source data, never silently replace uncertain characters, and never invent text.
- Do not change unrelated code. Automated test files are only to be added when explicitly authorized; acceptance checks below define validation requirements, not blanket authorization to add a test suite.

## 3. Selected dependency and feasibility gate

Use `github.com/huzpsb/hspdf/pkg/ocr` for the baseline profile. Add the ONNX profile only after the feasibility gate in section 16 passes. The documented v1.1.1 package (9 November 2026) exposes a PP-OCRv6 Tiny detection and recognition pipeline, implemented in Go with embedded weights, scalar FP32 computation and goroutine parallelism. The upstream module reports an embedded model size of approximately 6 MB. Pin an inspected version in go.mod; v1.1.1 is the documented reference, not a claim that it is the latest release.

Before implementation, inspect the pinned source, transitive dependencies, Go version, model licensing and redistribution terms. Verify offline recognition and a CGO-disabled build on the intended targets. Check concurrency safety, memory allocation and model initialization behavior. Do not assume that the module's Apache-2.0 license alone establishes all model-weight redistribution rights.

Documented upstream API:

```go
func Recognize(img image.Image) ([]Line, error)
func RecognizeRGB(rgb []uint8, w, h int) ([]Line, error)
func DetectRGB(rgb []uint8, w, h int) ([]Line, error)
func RecognizeLinesRGB(rgb []uint8, w, h int, lines []Line)
func ImageToRGB(img image.Image) []uint8

type Line struct {
    Box      [8]float64
    Text     string
    DetScore float64
    RecScore float64
}
```

The box is a quadrilateral in original image pixels, ordered top-left, top-right, bottom-right, bottom-left. The split detection/recognition API is optional; the simple combined API is the default. The upstream converter used to produce its embedded model representation is not distributed with the package. Do not promise arbitrary model loading or multilingual model replacement.

## 4. Functional requirements

| ID | Requirement | Priority |
|---|---|---|
| OCR-01 | Recognize printed text in a Go image | Required |
| OCR-02 | Decode PNG, JPEG, GIF (first frame), and optionally TIFF/BMP through explicitly registered pure-Go decoders | Required for PNG/JPEG; others optional |
| OCR-03 | Return text, quadrilateral, detection and recognition scores per line | Required |
| OCR-04 | Preserve Unicode and original line geometry | Required |
| OCR-05 | Recognize a selected image region and translate geometry back to the original image | Required |
| OCR-06 | Return empty success for a valid image with no detected text | Required |
| OCR-07 | Reject invalid images, excessive input sizes and invalid regions | Required |
| OCR-08 | Preserve low-confidence results and allow caller-side filtering | Required |
| OCR-09 | Offer context cancellation before and after inference, without claiming interruptibility inside upstream calls | Required |
| OCR-10 | Process scanned and mixed PDF pages via an integration adapter | Required for md_docparser integration |
| OCR-11 | Support optional explicit 90/180/270-degree rotation with inverse coordinate mapping | Optional |
| OCR-12 | Produce JSON-serializable results and plain-text convenience output | Required |

### Language support

The embedded upstream model is primarily trained for Chinese and English. German, Polish, Spanish and Slovenian text are important evaluation targets for business documents, but language coverage and diacritics must be measured before claiming support. Language selection is implemented through explicit recognition model profiles, not an unsupported language flag. See section 17. Handwriting, historical scripts and mathematical notation are outside V1 guarantees.

## 5. Public package contract

The following is the proposed local API, not an existing upstream API. Keep it small. Preserve the existing package functions as baseline convenience entry points; add an explicit Engine instance for configured ONNX inference (section 18).

```go
package ocr

import (
    "context"
    "image"
    "io"
)

type Point struct {
    X float64 `json:"x"`
    Y float64 `json:"y"`
}

type Line struct {
    Text                 string   `json:"text"`
    Quad                 [4]Point `json:"quad"`
    DetectionConfidence  float64  `json:"detection_confidence"`
    RecognitionConfidence float64 `json:"recognition_confidence"`
}

type Options struct {
    // Empty means the complete image. Coordinates use original image bounds.
    Region image.Rectangle
    // Zero uses the documented default.
    MaxPixels int64
    MaxInputBytes int64
}

type Result struct {
    Width   int    `json:"width"`
    Height  int    `json:"height"`
    Lines   []Line `json:"lines"`
}

func Recognize(ctx context.Context, img image.Image, opts Options) (Result, error)
func RecognizeReader(ctx context.Context, r io.Reader, opts Options) (Result, error)
func (r Result) Text() string
```

### Contract semantics

- Coordinates are normalized to the full source image's top-left origin, including when an image has a non-zero Bounds().Min. Region is expressed in the input image's native bounds; returned geometry is zero-origin full-image geometry.
- The quadrilateral retains corner order; do not discard rotation by reducing it to an axis-aligned rectangle. Coordinates use pixels, not normalized fractions or PDF points.
- Width and Height describe the original image, even for a region. Empty region means full image; a nonempty region outside the image is an error rather than silently clipped.
- Preserve backend scores individually; verify their valid domain in the pinned source. Do not treat them as calibrated probabilities or multiply them into an invented confidence metric.
- Preserve backend line ordering in V1. `Text()` joins recognized lines with newline separators; it is not a document-level reading-order algorithm. Empty lines may remain in structured output; do not discard low-confidence detections.
- Return an empty result with a wrapped error on failure or cancellation; no ambiguous partially successful image result in V1.
- A nil context is invalid by standard Go convention. A nil image or reader is an error; handle supported malformed input without panics.
- No caller-owned image mutation. No retained references to caller-owned pixels after completion.

## 6. Processing pipeline

```text
Local image / reader
  -> bounded decode and dimension validation
  -> normalize crop / alpha / coordinate origin
  -> upstream detection and recognition
  -> map quadrilateral back to source coordinates
  -> validate output and preserve Unicode / scores
  -> structured result / plain text
```

1. For reader input, bound compressed input bytes and inspect dimensions using `image.DecodeConfig` before decoding. Use overflow-safe dimension arithmetic; validate dimensions again after decoding. Reject unsupported or malformed encodings. Do not read unbounded streams into memory.
2. For image input, validate bounds and pixel count. Proposed defaults: 40 million pixels and 64 MiB encoded input, configurable by caller. These are initial engineering limits, not measured performance guarantees.
3. Composite transparency on white for document images. Normalize to an origin-zero image for inference; avoid unnecessary copies when the input already meets the required conditions. Record crop offsets and any explicit transforms.
4. Call the selected engine: upstream combined recognition for the baseline, or the ONNX detection and recognition pipeline specified in section 19. Do not add redundant resizing, normalization, thresholding or deskewing without evidence of benefit; upstream performs its own model preprocessing.
5. Convert returned corners to source coordinates. Reject non-finite coordinates/scores or invalid backend output with a clear error; do not silently corrupt geometry. Preserve all valid detections.
6. Check context again after the synchronous upstream call. Do not spawn an unbounded goroutine to simulate cancellation; the upstream API shown has no context parameter.

### Image quality and orientation

Recommended scan resolution is 200–300 DPI, initially 200 DPI for PDF rendering and 300 DPI when small print requires it. Do not upscale images automatically unless a benchmark demonstrates a benefit. EXIF orientation, automatic deskew, arbitrary rotation, dewarping and handwriting recognition are not guaranteed in V1. If explicit rotation is implemented, transform every output corner back to the original coordinate system and restore canonical corner ordering.

## 7. PDF integration in md_docparser

Keep PDF handling outside the OCR package. Use hspdf PDF APIs or the existing PDF backend to extract native text and rasterize selected pages. Do not invoke its CLI.

For each page:

1. Extract native text with geometry where available; check whether it is usable rather than merely nonempty. Consider missing mappings, replacement characters, control characters and substantial image-only areas. Use conservative fallback criteria and record the decision.
2. For a fully scanned page, render locally at configurable DPI and invoke OCR once.
3. For a mixed page, prefer usable native text and OCR relevant image-only regions when reliable region geometry is available. If only full-page OCR is available, deduplicate overlapping native/OCR lines using geometry plus text similarity; prefer trustworthy native text. If reliable deduplication is impossible, report the limitation rather than blindly concatenate.
4. Map raster geometry to PDF page coordinates using the actual rendering transform (crop box, rotation, scale, origin). Do not assume a simple DPI conversion handles all PDF pages.
5. Emit page number (one-based), source type (native/OCR), geometry, text and confidence where applicable into the existing document representation. Keep coordinate-system conventions explicit.
6. Release page raster memory before moving to the next page. Record per-page failures and continue only when the caller explicitly allows partial document conversion.

Suggested modes in the PDF adapter: `auto` (default), `always` (OCR every page, using OCR as the selected source unless explicit merge is requested), `never` (native only). In `auto`, do not re-OCR pages with a reliable existing text layer unless substantial image-only content requires it. Never alter the original PDF. Searchable PDF generation is optional and is not needed for Markdown ingestion.

The documented hspdf module provides structured text extraction, rasterization and searchable PDF functionality. Verify actual in-memory rendering API signatures against the pinned source; the documented file-based API is not a requirement to introduce temporary files. If the only usable renderer API is file-based, use a private temporary directory with cleanup and document that limitation.

## 8. Resource usage and concurrency

Default to sequential page processing and a single active inference per integration instance until upstream concurrency safety and peak memory are measured. If source inspection shows shared mutable state, synchronize access to that state in the narrowest possible integration boundary. Do not create a second worker pool merely because the upstream already parallelizes internally.

Use caller-controlled bounded concurrency only after measuring throughput and memory. No background model download, telemetry, persistent cache or application-level goroutines. Log timings, page counts and failure categories through the consuming application, without logging recognized confidential text by default.

Report model identity, profile, weight hashes and pinned module versions in parser metadata. Use explicit immutable model configuration; no remote or mutable runtime model registry is necessary. Treat all loaded model weights as immutable. Document that first-call initialization and CPU performance may differ from subsequent calls.

## 9. Error handling and security

Return contextual wrapped errors for decode, limits, invalid region, inference and malformed backend results. Preserve context cancellation/deadline errors for `errors.Is`. Avoid a custom error hierarchy unless the caller needs machine-readable categories. Never silently convert failures into empty successful OCR.

Treat images and PDFs as untrusted inputs. Bound encoded size, decoded dimensions, selected page count and render resolution. The OCR wrapper alone cannot guarantee hard process-memory or execution-time limits; applications processing hostile documents may require OS-level isolation, outside the in-process V1 contract. Runtime network access must not be necessary, and no document content may be sent to external services.

## 10. Suggested repository structure

```text
ocr/
  ocr.go          # API, result conversion and orchestration
  image.go        # bounded decoding, crop and normalization
  engine.go       # configured engine and lifecycle
  onnx.go         # OCR-specific inference orchestration
  detect.go       # detection preprocessing and decoding
  recognize.go    # crop normalization and recognition decoding
  inference/      # minimal shared ONNX execution boundary
  README.md       # usage, dependency, limits and language caveats
```

Place PDF integration in the existing `md_docparser` PDF package, not in the reusable OCR package. Use a separate Go module only if independently distributing the OCR component; otherwise use an internal or public package according to the current repository conventions. Do not create separate packages for tiny helpers. No CLI is required in V1.

## 11. Usage example (proposed API)

```go
f, err := os.Open("scan.png")
if err != nil {
    return err
}
defer f.Close()

result, err := ocr.RecognizeReader(ctx, f, ocr.Options{})
if err != nil {
    return fmt.Errorf("recognize scan: %w", err)
}
fmt.Println(result.Text())
```

## 12. Acceptance and quality evaluation

Run functional checks on representative local fixtures with known ground truth. Use existing test infrastructure if present; creation of new automated tests requires explicit approval under the project coding rules.

| Scenario | Expected result |
|---|---|
| Clear English printed page | Recognized text, valid quads and scores |
| German invoice with umlauts, ß, currency and decimal commas | Measure errors; no silent substitutions |
| Polish, Spanish and Slovenian samples | Quantify diacritic coverage before claiming language support |
| Blank page | Empty successful result |
| Transparent PNG | Correct white-background normalization |
| Nonzero image origin and crop | Correct original-image coordinates |
| Oversized or corrupt image | Explicit error, bounded decode |
| Cancelled context before inference | No inference started |
| Cancellation during inference | Return cancellation after upstream completes; no leaked goroutine |
| Native, scanned and mixed PDF | Correct source selection, provenance and no duplicate text |
| Rotated/cropped PDF | Geometry matches visual page locations |
| Network disabled, CGO disabled | Recognition succeeds without runtime dependencies |
| Repeated pages | No unbounded retained memory |

Measure character error rate (CER), word error rate (WER), line detection precision/recall, geometry overlap, latency per page, cold/warm latency, peak memory and output binary size. Report results separately by language and scan quality. Suggested release gate for clean printed English: CER <= 3% on an agreed representative corpus; this is a proposed target, not a demonstrated capability. Agree German and other language targets after baseline evaluation. No performance SLA is claimed without actual benchmarks.

Build validation: gofmt changed files; build with `CGO_ENABLED=0`; cross-build supported OS/architecture combinations where toolchain permits; perform real offline execution on available target platforms. Cross-compilation does not prove runtime correctness. Inspect dependencies for CGO-only files or external runtime loading. Record actual commands and results.

## 13. Implementation plan for Codex

1. **Dependency spike:** inspect pinned hspdf source and licensing; build a minimal offline recognition example; measure English and German sample quality. Stop and report if dependency or quality constraints fail.
2. **Core wrapper:** implement the proposed public types, direct upstream call, score/geometry conversion and context semantics. Keep upstream types out of the public API.
3. **Input handling:** add bounded reader decoding, image validation, transparency normalization and crop mapping. Validate malformed and oversized input manually or using approved existing checks.
4. **PDF integration:** inspect existing parser interfaces and add page-level OCR fallback, provenance and duplicate handling without restructuring unrelated parsers.
5. **Quality and delivery:** execute acceptance checks, compare language results, document limitations, confirm CGO-disabled builds and offline execution. Optimize only measured bottlenecks.

Provisional effort: 3–6 engineering days for dependency verification and image wrapper, plus 3–7 days for PDF integration and validation, assuming usable existing PDF APIs and no model-porting work. Mixed-page geometry or poor multilingual recognition may materially increase the effort. A custom general inference engine or model conversion tool remains excluded. The ONNX extension has its own implementation plan in section 22.

## 14. Out of scope and future decisions

- Document layout classification, column-aware reading order, semantic paragraphs, tables and heading hierarchy.
- Word-level or character-level geometry; upstream exposes line quadrilaterals, so do not fabricate finer-grained confidence or boxes.
- Implementing a new general-purpose ONNX runtime, training, arbitrary unqualified model replacement, GPU acceleration and handwriting guarantees. Qualified ONNX model profiles and explicit language-model selection are in scope.
- Markdown generation inside the OCR package; the consumer owns document serialization.

German/European language quality is an explicit objective of the ONNX extension. Do not silently introduce native runtime dependencies to improve accuracy.

## 15. References and verification status

- Upstream repository: https://github.com/huzpsb/hspdf
- OCR API, documented v1.1.1: https://pkg.go.dev/github.com/huzpsb/hspdf@v1.1.1/pkg/ocr
- Module documentation and PDF capabilities: https://pkg.go.dev/github.com/huzpsb/hspdf

The dependency API and architectural claims were checked against published documentation on 27 November 2026. This specification has not been implemented, compiled or benchmarked. Local API names, resource defaults, evaluation targets and the implementation schedule are proposed design decisions, subject to validation during the dependency spike.


## 16. Pure-Go ONNX inference: technology selection and feasibility gate

### 16.1 Architecture decision

Preferred candidate: `github.com/gomlx/onnx-gomlx` with GoMLX's pure-Go CPU backend. ONNX is the model interchange format; the importer translates the model graph to GoMLX operations. It does not require Microsoft's ONNX Runtime if a compatible pure-Go backend and dependency configuration are used.

| Candidate | Role | Decision |
|---|---|---|
| GoMLX + onnx-gomlx | Shared graph execution | Preferred, subject to qualification |
| onnx-purego-interpreter | Lightweight interpreter | Evaluate if GoMLX fails a material requirement |
| gonnx | Alternative Go interpreter | Evaluate only if needed |
| hspdf OCR | Existing fixed-model engine | Retain as baseline and explicit alternative |
| Native ONNX Runtime bindings (including purego FFI) | Native runtime execution | Excluded from mandatory pure-Go distribution |

Do not implement several runtimes simultaneously. Select one after the spike. Do not import an aggregate backend package that implicitly selects native backends. Verify actual import paths and APIs against pinned source rather than inventing upstream signatures.

### 16.2 Required spike

1. Pin the runtime, importer and exact model artifacts; inspect licenses, transitive dependencies, Go version and backend registration.
2. Load and execute a small ONNX graph with CGO disabled, offline and with no native inference libraries installed. A successful build alone is insufficient.
3. Inspect each selected graph recursively (including subgraphs): operator domain/opset, data types, attributes, static/dynamic dimensions, external weights and unsupported operators. Record a per-model compatibility matrix. An operator coverage percentage does not establish model compatibility.
4. Execute detection and recognition models separately with representative shapes, then together. Compare intermediate and final outputs against trusted reference tensors from the same model revision. Use precomputed fixtures or a separately controlled development reference; no reference runtime is shipped or invoked in production.
5. Exercise multiple image widths, batch sizes if used, repeated execution and concurrent calls only if intended. Measure peak memory, cold and warm latency, graph compilation/cache behavior and binary size.
6. Confirm actual offline execution on available target systems, and cross-build Windows/Linux/macOS amd64/arm64 where supported. Record any unsupported targets; do not claim cross-platform parity from compilation alone.

**Go/no-go:** both mandatory OCR models must load and execute correctly with pure-Go dependencies, acceptable reference parity and agreed quality/resource budgets. If the gate fails, document exact missing operators or other blockers and evaluate one alternative. Do not silently fall back to native inference, drop unsupported nodes, or claim successful ONNX support. Keep the hspdf-only profile operational.

## 17. Model profiles and distribution

Initial model candidates (exact weights, tensor names, dictionaries, opsets and preprocessing must be qualified together):

| Profile | Detection | Recognition | Status |
|---|---|---|---|
| `baseline` | hspdf embedded | hspdf embedded PP-OCRv6 Tiny | Existing baseline design |
| `latin` | PP-OCR mobile detection, e.g. v3/v5 | PP-OCRv5 Latin mobile | Mandatory ONNX candidate |
| `general` | Compatible PP-OCRv6 mobile detection | Compatible v6 recognition | Optional after qualification |

The Latin profile targets English, German, Spanish, Polish and Slovenian printed text. Verify the exact dictionary and each target language; do not assume a family name guarantees coverage. The detector and recognizer may originate from different releases if their image/crop contracts are compatible and end-to-end results are validated.

Use a typed immutable profile descriptor with model ID/revision, local artifact location or embedded bytes, SHA-256, license reference, tensor names, shapes, layout, dtype, resize policy, channel order, scale/mean/std, decoder type, dictionary and blank-token convention. Detection thresholds and recognition limits are profile-specific. Keep descriptors in Go or a small versioned JSON manifest; no generic configuration DSL.

Model preparation is a separate release-time activity. Obtain models from trusted sources, validate redistribution rights, record origin and checksum, and bundle any required dictionary/external weights. Reject missing or mismatched files; never fetch artifacts implicitly. Support embedded models via `go:embed` in the application and explicit local model directories via `fs.FS`. No remote paths, runtime conversion, training or arbitrary untrusted model execution in V1.1.

## 18. Public API extension

The following is a proposed local API, supplementing (not replacing) section 5. Existing package-level functions continue to select the baseline. Use explicit instances for configurable models and resource ownership; do not introduce global mutable session caches.

```go
// In package ocr; proposed API, not an upstream library signature.
type Profile string

const (
    Baseline Profile = "baseline"
    Latin    Profile = "latin"
)

type Config struct {
    Profile Profile // zero means Baseline
    Models  fs.FS   // required for Latin unless supplied by the application
    MaxConcurrent int // zero means one
}

func New(ctx context.Context, cfg Config) (*Engine, error)
func (e *Engine) Recognize(ctx context.Context, img image.Image, opts Options) (Result, error)
func (e *Engine) RecognizeReader(ctx context.Context, r io.Reader, opts Options) (Result, error)
func (e *Engine) Close() error
```

Add `ModelInfo` to `Result` containing the selected profile and model identifiers/revisions (and weight checksums where accessible). `New` validates configuration and loads/compiles models as required by the selected runtime; no implicit fallback when initialization or inference fails. `Close` releases owned resources, is idempotent, and coordinates with active calls; subsequent calls fail clearly. Only implement lifecycle features actually required by the selected backend. Concurrency is bounded, and cancellation while waiting for a slot must be respected. Synchronous inference may only observe cancellation at its supported boundaries.

The shared `inference` package should expose only the functionality used by qualified models: load an immutable graph, supply named typed tensors, execute, return named tensors and release resources. Start with concrete structs and the actual supported dtypes; avoid a public generic tensor framework or multiple-backend plugin system. Add an interface only if needed at a real integration boundary. Keep GoMLX types private to this package. Do not prescribe unverified upstream API signatures.

## 19. ONNX OCR processing pipeline

```text
image -> bounded decode / crop / alpha normalization
      -> detector-specific resize and normalization
      -> ONNX detector -> probability map
      -> text-region decoding -> source-space quadrilaterals
      -> perspective-corrected line crops
      -> recognizer-specific resize / padding / normalization
      -> ONNX recognizer -> sequence scores
      -> dictionary decoding -> Unicode text + confidence
      -> original source geometry + model provenance
```

### 19.1 Detection

- Match the exact model input contract: RGB/BGR, tensor layout, dtype, mean/std, resize constraints, padding and stride alignment. Track actual resize factors and padding offsets.
- For DB-style detectors, threshold the probability map, find connected regions/contours, compute region scores and expand polygons according to the qualified model's reference algorithm. Derive ordered quadrilaterals, reject degenerate regions and map back into input coordinates. Implement in Go without OpenCV.
- Do not apply DB decoding to models with a different output contract. Cap detected regions and crop pixel budgets to avoid runaway work. Exceeding a limit is an explicit error unless an explicitly documented partial-result mode exists.

### 19.2 Recognition

- Perspective-warp each quad into a line image; use bounded output dimensions, bilinear interpolation and model-specific rotation rules. Preserve the original source quad, not the warped crop geometry.
- Resize to the model's expected height and compatible width, preserving aspect ratio. Pad or bucket widths only as supported by the model. Do not silently truncate long lines; use a qualified split-and-merge strategy or return a clear error.
- Start with batch size one. Add batching only after dynamic/static shape handling, padding semantics and memory consumption are measured.
- For a CTC model, decode by argmax, collapse consecutive identical token IDs before removing blank tokens, and map IDs using the exact dictionary. Handle logits versus probabilities explicitly; compute a documented aggregate of emitted-token scores. Do not claim calibrated probabilities. If a model uses another decoder, qualify and implement that decoder separately rather than applying CTC incorrectly.
- Preserve whitespace, case, accents and punctuation as emitted. No automatic spelling correction or language-model rewriting. Keep empty/low-confidence lines according to section 5.

### 19.3 Geometry and ordering

Compose inverse transforms for detector resize/padding, crop offsets and orientation. Validate finite coordinates and canonical corner order. Preserve deterministic line ordering for the ONNX profile (stable geometric order is sufficient; document it). Document-level reading order remains the consumer's responsibility. Confidence values are model-specific and must not be compared directly across profiles without calibration.

## 20. Shared ONNX capabilities beyond OCR

The inference boundary may be reused by `md_docparser` later, but V1.1 does not implement full Docling recognition.

| Candidate model | Future purpose | Additional work |
|---|---|---|
| PP-LCNet orientation | Page or line rotation | Classifier preprocessing, labels, rotation transforms |
| PP-DocLayout-S | Layout region recognition | Detection decoding, label mapping, reading order |
| SLANet_plus | Table structure | Sequence/geometry decoding, cell assignment, spans |
| UVDoc | Dewarping | Dense geometry mapping and OCR coordinate recovery |
| Qualified embedding model | md_knowledge semantic search | Tokenizer, pooling, normalization and vector storage |

Each model requires a separate operator audit, preprocessing/postprocessing implementation, license review, reference parity and performance qualification. Do not add these model dependencies to the OCR package merely for future use. Implement the shared layer within the current repository first; extract a separate reusable module only when a second actual consumer exists.

## 21. Additional acceptance gates

| ID | Check | Expected outcome |
|---|---|---|
| ONNX-01 | Load exact pinned local/embedded artifacts | No runtime download; stable model identity |
| ONNX-02 | Missing/corrupt model or dictionary | Clear initialization error |
| ONNX-03 | Unsupported graph operator or shape | Explicit compatibility failure |
| ONNX-04 | Reference tensor comparison | Agreed model-specific numerical tolerance; report maximum/mean errors |
| ONNX-05 | Detection and recognition end to end | Valid Unicode, geometry and scores |
| ONNX-06 | Latin language corpus | CER/WER reported per language, including diacritics |
| ONNX-07 | Wide and rotated text, padded detector input | No silent truncation; correct source coordinates |
| ONNX-08 | CGO disabled, network unavailable, no native inference libraries | Real inference succeeds |
| ONNX-09 | Baseline regression | Existing API and behavior preserved |
| ONNX-10 | Repeated inference and close/cancel | No unbounded memory growth or leaked sessions |
| ONNX-11 | Runtime failure | Explicit error, no undisclosed fallback |
| ONNX-12 | Resource limits | Bounded shapes, crop count, input sizes and concurrent inference |

Use the same representative image/PDF corpus for both profiles. Record CPU, RAM, OS, Go/runtime versions, model hashes, render DPI, image dimensions, throughput, latency percentiles, peak RSS and artifact size. Compare text and geometry as well as runtime. Proposed initial targets: clean printed Latin CER <= 3% per supported language on an agreed corpus; no release claim until measured. Establish realistic latency and memory budgets after the spike, with the target deployment hardware. Do not add new automated test files without explicit authorization; use existing checks and manually executed qualification fixtures.

## 22. Incremental implementation plan for Codex

| Phase | Deliverable | Indicative effort |
|---|---|---:|
| A | Pure-Go runtime and model compatibility spike (section 16) | 3–6 days |
| B | Minimal inference boundary, profile loading and resource lifecycle | 2–4 days |
| C | Detection preprocessing, DB decoding and geometry | 3–5 days |
| D | Line crop warping, Latin recognition and CTC decoding | 3–5 days |
| E | Engine integration, API compatibility, PDF adapter integration | 2–4 days |
| F | Offline qualification, quality evaluation and documentation | 2–4 days |
| | Total ONNX extension, excluding major runtime/operator development | 15–28 days |

These are provisional engineering estimates, not benchmarked commitments. The original baseline effort (6–13 days) remains separate if not already implemented; combined effort is approximately 21–41 days, with possible overlap. Unsupported operators, numerical discrepancies or platform limitations may substantially increase the effort. Future layout/table models are excluded.

Execute phases in order. After each phase, format changed Go files, build with CGO disabled, exercise the relevant example flow, record findings and commit the scoped change if working in a repository. Stop after a failed feasibility gate and report blockers before expanding scope. Prefer straightforward idiomatic Go, use existing packages where appropriate, and do not refactor unrelated code or add speculative abstractions. No new tests unless ordered.

## 23. Additional references and verification status

- GoMLX: https://github.com/gomlx/gomlx
- ONNX importer: https://github.com/gomlx/onnx-gomlx
- Pure-Go interpreter candidate: https://github.com/Kazuhito00/onnx-purego-interpreter
- gonnx: https://github.com/AdvancedClimateSystems/gonnx
- PaddleOCR upstream: https://github.com/PaddlePaddle/PaddleOCR
- ONNX format/operator documentation: https://onnx.ai/onnx/

V1.1 is a proposed implementation specification extending the prior design, not a validated implementation. Runtime versions, model revisions, actual backend import paths and supported operators must be established during the spike. No ONNX OCR model has been executed or benchmarked for this revision. The selection of GoMLX, the Latin-first profile, retained hspdf baseline, local/embedded artifact policy and estimates are design decisions made for this extension. They are subject to qualification, not guarantees of compatibility.
