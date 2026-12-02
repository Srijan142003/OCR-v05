import argparse
import json
import struct
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from model import CRNN
from vocab import CHARS, VOCAB_SIZE


def fuse_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> tuple[np.ndarray, np.ndarray]:
    """Fold BatchNorm2d parameters directly into Conv2d weights and bias."""
    w = conv.weight.detach().cpu().numpy()  # (out_c, in_c, kH, kW)
    mean = bn.running_mean.detach().cpu().numpy()
    var = bn.running_var.detach().cpu().numpy()
    gamma = bn.weight.detach().cpu().numpy()
    beta = bn.bias.detach().cpu().numpy()
    eps = bn.eps

    scale = gamma / np.sqrt(var + eps)
    w_fused = w * scale.reshape(-1, 1, 1, 1)
    b_fused = beta - mean * scale
    return w_fused.astype(np.float32), b_fused.astype(np.float32)


def export_model(ckpt_path: str, bin_out: str, meta_out: str) -> None:
    model = CRNN()
    if Path(ckpt_path).exists():
        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        print(f"Loaded trained weights from {ckpt_path}")
    else:
        print(f"[WARNING] {ckpt_path} not found—exporting random weights for Rust pipeline testing.")

    model.eval()
    tensors: list[tuple[str, np.ndarray]] = []

    # 1. Export the 6 fused Conv2d layers
    conv_idx = 0
    layers = list(model.cnn.children())
    for i, layer in enumerate(layers):
        if isinstance(layer, nn.Conv2d):
            bn = layers[i + 1]
            assert isinstance(bn, nn.BatchNorm2d), f"Expected BatchNorm2d after Conv2d at index {i}"
            w_f, b_f = fuse_conv_bn(layer, bn)
            tensors.append((f"conv{conv_idx}.weight", w_f))
            tensors.append((f"conv{conv_idx}.bias", b_f))
            conv_idx += 1

    # 2. Export 2-layer Bidirectional GRU weights
    for layer_idx in range(2):
        for suffix in ["", "_reverse"]:
            tag = f"gru.l{layer_idx}{suffix}"
            for param_name in ["weight_ih", "weight_hh", "bias_ih", "bias_hh"]:
                key = f"{param_name}_l{layer_idx}{suffix}"
                arr = getattr(model.rnn, key).detach().cpu().numpy().astype(np.float32)
                tensors.append((f"{tag}.{param_name}", arr))

    # 3. Export final Linear classifier
    tensors.append(("fc.weight", model.fc.weight.detach().cpu().numpy().astype(np.float32)))
    tensors.append(("fc.bias", model.fc.bias.detach().cpu().numpy().astype(np.float32)))

    # Write flat little-endian float32 binary
    Path(bin_out).parent.mkdir(parents=True, exist_ok=True)
    manifest = []
    offset_bytes = 0

    with open(bin_out, "wb") as f:
        for name, arr in tensors:
            raw = arr.astype("<f4").tobytes()
            f.write(raw)
            manifest.append({
                "name": name,
                "shape": list(arr.shape),
                "numel": int(arr.size),
                "offset_bytes": offset_bytes,
                "byte_len": len(raw),
            })
            offset_bytes += len(raw)

    meta = {
        "format": "float32_le",
        "total_bytes": offset_bytes,
        "vocab_size": VOCAB_SIZE,
        "chars": list(CHARS),
        "tensors": manifest,
    }
    with open(meta_out, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"Exported {len(tensors)} tensors ({offset_bytes / (1024 * 1024):.2f} MB) -> {bin_out}")
    print(f"Saved tensor manifest -> {meta_out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default="best_model.pt")
    parser.add_argument("--bin", type=str, default="weights/model_weights.bin")
    parser.add_argument("--meta", type=str, default="weights/model_meta.json")
    args = parser.parse_args()
    export_model(args.ckpt, args.bin, args.meta)
