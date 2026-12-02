# Pure Rust OCR (`OCR-v05` / `pure_rust_ocr`)

![Rust](https://img.shields.io/badge/Rust-Edition_2024_(std_only)-000000?style=flat-square&logo=rust)
![PyTorch](https://img.shields.io/badge/PyTorch-CRNN_%2B_BiGRU_%2B_CTC-EE4C2C?style=flat-square&logo=pytorch)
![Dependencies](https://img.shields.io/badge/Rust_Crates-0_External_Dependencies-238636?style=flat-square)
![Accuracy](https://img.shields.io/badge/Val_CER-3.57%25_(96.43%25_Acc)-1f6feb?style=flat-square)
![Model Size](https://img.shields.io/badge/Weights-6.58_MB_(f32_fused)-8957e5?style=flat-square)

A from-scratch, end-to-end Optical Character Recognition (OCR) engine built to recognize **handwritten and printed alphanumeric text, punctuation, and linear mathematical expressions** (`0-9`, `a-z`, `A-Z`, `+-*/=^_()[]{}.,:;!?<>%√πθΣ∫`).

Unlike `OCR-v04` (which segmented and classified isolated MNIST digits), `OCR-v05` performs **segmentation-free sequence recognition** using a custom **Convolutional Recurrent Neural Network (CRNN)** with **Connectionist Temporal Classification (CTC)** loss—trained from scratch in PyTorch and compiled into a **zero-dependency Rust binary (`std` library only)** with an embedded multi-threaded HTTP web scanner.

---

## Key Features

- **Zero External Rust Crates (`edition = "2024"`):** Every neural network layer (`Conv2D + ReLU`, asymmetric `MaxPool2D`, 2-layer `BiGRU`, frame-wise `Linear`, and greedy `CTC` decoder), image preprocessor, binary weight parser, and `std::net::TcpListener` HTTP/1.1 server is implemented purely in Rust's standard library.
- **91-Token Alphanumeric & Math Vocabulary:** Recognizes digits, upper/lowercase Latin characters, programming/math operators, and calculus/algebra symbols (`√`, `π`, `θ`, `Σ`, `∫`, `^`, `_`, `/`, `=`).
- **BatchNorm-Folded Binary Export (`6.58 MB`):** Fuses all 6 `Conv2d + BatchNorm2d` blocks at export time into `1,726,523` little-endian `float32` parameters, achieving **`1.14e-05` max absolute difference** against PyTorch.
- **Cache-Optimized CPU Inference:** Loop-reordered row-major `Conv2D` execution cuts single-image CPU inference latency from `1,917 ms` down to **`~279 ms`** (`~6.3–13.8 ms` weight load time) without SIMD intrinsics or external BLAS libraries.
- **Built-in Web Canvas & Mobile Camera UI:** Serves a dark-mode interactive HTML5 drawing pad and mobile camera upload interface directly from the compiled binary.

---

## Model Architecture & Tensor Pipeline

Input grayscale images are dynamically cropped around ink pixels using an Otsu-style midpoint threshold, scaled proportionally to height **`H = 64`** via bilinear interpolation, padded to a width multiple of `4`, and normalized so background `≈ 0.0` and ink `≈ 1.0`.

| Stage | Layer Configuration | Input Shape | Output Shape |
| :--- | :--- | :--- | :--- |
| **Block 1** | `Conv2d(1 → 32, 3×3, pad=1)` + `BN` + `ReLU` + `MaxPool(2×2)` | `(1, 64, W)` | `(32, 32, W/2)` |
| **Block 2** | `Conv2d(32 → 64, 3×3, pad=1)` + `BN` + `ReLU` + `MaxPool(2×2)` | `(32, 32, W/2)` | `(64, 16, W/4)` |
| **Block 3** | `Conv2d(64 → 128, 3×3, pad=1)` + `BN` + `ReLU` + `MaxPool(2×1)` | `(64, 16, W/4)` | `(128, 8, W/4)` |
| **Block 4** | `Conv2d(128 → 256, 3×3, pad=1)` + `BN` + `ReLU` + `MaxPool(2×1)` | `(128, 8, W/4)` | `(256, 4, W/4)` |
| **Block 5** | `Conv2d(256 → 256, 3×3, pad=1)` + `BN` + `ReLU` + `MaxPool(2×1)` | `(256, 4, W/4)` | `(256, 2, W/4)` |
| **Block 6** | `Conv2d(256 → 256, 2×1, pad=0)` + `BN` + `ReLU` | `(256, 2, W/4)` | `(256, 1, W/4)` |
| **Map-to-Seq** | Squeeze height dimension (`H = 1`) → `T = W/4` time steps | `(256, 1, T)` | `(T, 256)` |
| **Sequence** | 2-Layer Bidirectional GRU (`input=256`, `hidden=128` per dir) | `(T, 256)` | `(T, 256)` |
| **Classifier** | Frame-wise `Linear(256 → 91)` + Greedy CTC Collapse | `(T, 256)` | String (`≤ T` chars) |

---

## Training & Benchmark Results

- **Dataset:** Hybrid stream blending **697,932 real handwritten characters** from **EMNIST ByClass** (stitched into multi-character variable-spacing words/codes) with multi-font synthetic algebraic, calculus, and code strings (`64,000` training sequences + `4,000` validation sequences per epoch).
- **Training Setup:** 25 epochs on NVIDIA T4 GPU with AdamW, cosine annealing LR, and mixed-precision training.
- **Validation Performance:** **3.57% Character Error Rate (96.43% character-level accuracy)** at Epoch 23 (`Val CTC Loss: 0.1208`).

| Sample Ground Truth (`GT`) | PyTorch Prediction | Pure Rust (`std`) Prediction |
| :--- | :--- | :--- |
| `Σ (n=0 to 9) 2i` | `Σ (n=0 to 9) 2i` | `Σ (n=0 to 9) 2i` |
| `∫ 5π^2 dx` | `∫ 5π^2 dx` | `∫ 5π^2 dx` |
| `cos(b) - 12 = -3.61` | `cos(b) - 12 = -3.61` | `cos(b) - 12 = -3.61` |
| `Fast Ocrtext zero.` | `Fast Ocrtext zero.` | `Fast Ocrtext zero.` |

---

## Repository Structure

```text
OCR-v05/
├── python/
│   ├── vocab.py            # 91-token CTC vocabulary & greedy decoder
│   ├── dataset.py          # Hybrid EMNIST ByClass + synthetic equation/text generator
│   ├── model.py            # From-scratch PyTorch CRNN (Conv2d + BatchNorm + BiGRU)
│   ├── train.py            # Training loop with CER evaluation & checkpointing
│   ├── export_weights.py   # Fuses Conv2d+BatchNorm2d and exports little-endian f32 binary
│   ├── verify_bin.py       # Pure-NumPy forward-pass parity check against PyTorch
│   └── predict.py          # Single-image CLI inference with Otsu ink cropping
├── rust/
│   ├── Cargo.toml          # Zero external dependencies (edition = "2024", LTO enabled)
│   └── src/
│       ├── main.rs         # CLI runner & multi-threaded std::net::TcpListener web UI
│       ├── weights.rs      # Byte-cursor binary tensor loader & size validator
│       ├── layers.rs       # Cache-optimized Conv2D+ReLU, MaxPool2D, BiGRU, CTC decoder
│       └── image.rs        # Dynamic ink-box cropping, bilinear scaling (H=64), PGM parser
└── weights/
    ├── model_weights.bin   # Exported BatchNorm-fused float32 weights (6.58 MB)
    ├── model_meta.json     # Tensor shapes, byte offsets & vocabulary manifest
    └── vocab.json          # Index-to-character mapping
```

---

## Quick Start

### 1. Build & Run the Zero-Dependency Rust Engine

```bash
git clone https://github.com/Srijan142003/OCR-v05.git
cd OCR-v05/rust
cargo build --release

# Start the web scanner on http://0.0.0.0:8000 (configurable via PORT and WEIGHTS_PATH)
./target/release/pure_rust_ocr

# Or run direct CLI inference on a grayscale P5/P2 PGM image
./target/release/pure_rust_ocr ../data/samples/sample_0.pgm
```

### 2. Python Training & Weight Export (Optional)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Train CRNN from scratch
python python/train.py --epochs 25 --batch-size 64 --train-samples 64000 --val-samples 4000

# Export BatchNorm-fused binary weights & verify numerical parity
python python/export_weights.py
python python/verify_bin.py
```

---

## HTTP API Reference

The embedded Rust server exposes two endpoints with zero external web frameworks:

- **`GET /`** — Serves the self-contained HTML5 Canvas drawing pad and mobile camera upload interface.
- **`POST /ocr?w=<width>&h=<height>`** — Accepts a raw 8-bit grayscale byte buffer (`Content-Type: application/octet-stream`, `w * h` bytes where `0 = black ink`, `255 = white background`) and returns JSON:

```json
{
  "text": "Σ (n=0 to 9) 2i",
  "ms": 279
}
```

---

## License

Built by [Srijan Kundu](https://github.com/Srijan142003). Released under the MIT License.
