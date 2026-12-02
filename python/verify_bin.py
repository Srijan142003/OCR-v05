import json
import numpy as np
import torch

from dataset import SyntheticOCRDataset
from model import CRNN
from vocab import decode_ctc_greedy


def load_bin_weights(bin_path: str, meta_path: str) -> dict[str, np.ndarray]:
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    with open(bin_path, "rb") as f:
        raw = f.read()

    weights = {}
    for entry in meta["tensors"]:
        start = entry["offset_bytes"]
        end = start + entry["byte_len"]
        arr = np.frombuffer(raw[start:end], dtype="<f4").reshape(entry["shape"])
        weights[entry["name"]] = arr
    return weights


def conv2d_relu_np(x: np.ndarray, w: np.ndarray, b: np.ndarray, pad: tuple[int, int]) -> np.ndarray:
    """Naive reference Conv2d + Bias + ReLU (N=1, C, H, W) matching Rust loop layout."""
    _, in_c, h, width = x.shape
    out_c, _, kh, kw = w.shape
    ph, pw = pad

    x_pad = np.pad(x, ((0, 0), (0, 0), (ph, ph), (pw, pw)), mode="constant")
    out_h = h + 2 * ph - kh + 1
    out_w = width + 2 * pw - kw + 1
    out = np.zeros((1, out_c, out_h, out_w), dtype=np.float32)

    for oc in range(out_c):
        for oh in range(out_h):
            for ow in range(out_w):
                patch = x_pad[0, :, oh : oh + kh, ow : ow + kw]
                val = np.sum(patch * w[oc]) + b[oc]
                out[0, oc, oh, ow] = val if val > 0.0 else 0.0
    return out


def maxpool2d_np(x: np.ndarray, kh: int, kw: int) -> np.ndarray:
    _, c, h, w = x.shape
    out_h, out_w = h // kh, w // kw
    return x.reshape(1, c, out_h, kh, out_w, kw).max(axis=(3, 5))


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def gru_layer_np(seq: np.ndarray, w_ih: np.ndarray, w_hh: np.ndarray, b_ih: np.ndarray, b_hh: np.ndarray, reverse: bool = False) -> np.ndarray:
    """PyTorch-compatible GRU cell rollout over time T: seq is (T, D)."""
    T, _ = seq.shape
    H = w_hh.shape[1]
    h = np.zeros(H, dtype=np.float32)
    outputs = np.zeros((T, H), dtype=np.float32)

    indices = range(T - 1, -1, -1) if reverse else range(T)
    for t in indices:
        x_t = seq[t]
        gi = x_t @ w_ih.T + b_ih  # (3H,) -> [r, z, n]
        gh = h @ w_hh.T + b_hh    # (3H,) -> [r, z, n]

        r = sigmoid(gi[:H] + gh[:H])
        z = sigmoid(gi[H : 2 * H] + gh[H : 2 * H])
        n = np.tanh(gi[2 * H :] + r * gh[2 * H :])
        h = (1.0 - z) * n + z * h
        outputs[t] = h
    return outputs


def numpy_forward(img: np.ndarray, weights: dict[str, np.ndarray]) -> np.ndarray:
    # CNN blocks
    x = conv2d_relu_np(img, weights["conv0.weight"], weights["conv0.bias"], pad=(1, 1))
    x = maxpool2d_np(x, 2, 2)

    x = conv2d_relu_np(x, weights["conv1.weight"], weights["conv1.bias"], pad=(1, 1))
    x = maxpool2d_np(x, 2, 1)

    x = conv2d_relu_np(x, weights["conv2.weight"], weights["conv2.bias"], pad=(1, 1))
    x = maxpool2d_np(x, 2, 1)

    x = conv2d_relu_np(x, weights["conv3.weight"], weights["conv3.bias"], pad=(1, 1))
    x = maxpool2d_np(x, 2, 1)

    x = conv2d_relu_np(x, weights["conv4.weight"], weights["conv4.bias"], pad=(1, 1))
    x = maxpool2d_np(x, 2, 1)

    x = conv2d_relu_np(x, weights["conv5.weight"], weights["conv5.bias"], pad=(0, 0))
    # x is (1, 256, 1, T) -> (T, 256)
    seq = x[0, :, 0, :].T

    # 2-Layer BiGRU
    for layer_idx in range(2):
        fwd = gru_layer_np(
            seq,
            weights[f"gru.l{layer_idx}.weight_ih"],
            weights[f"gru.l{layer_idx}.weight_hh"],
            weights[f"gru.l{layer_idx}.bias_ih"],
            weights[f"gru.l{layer_idx}.bias_hh"],
            reverse=False,
        )
        bwd = gru_layer_np(
            seq,
            weights[f"gru.l{layer_idx}_reverse.weight_ih"],
            weights[f"gru.l{layer_idx}_reverse.weight_hh"],
            weights[f"gru.l{layer_idx}_reverse.bias_ih"],
            weights[f"gru.l{layer_idx}_reverse.bias_hh"],
            reverse=True,
        )
        seq = np.concatenate([fwd, bwd], axis=-1)

    logits = seq @ weights["fc.weight"].T + weights["fc.bias"]
    return logits


if __name__ == "__main__":
    ds = SyntheticOCRDataset(num_samples=1)
    img_t, _, label = ds[0]
    img_batch = img_t.unsqueeze(0)  # (1, 1, 64, W)

    # PyTorch reference
    pt_model = CRNN()
    if torch.cuda.is_available() or True:
        try:
            pt_model.load_state_dict(torch.load("best_model.pt", map_location="cpu", weights_only=True))
        except FileNotFoundError:
            pass
    pt_model.eval()
    with torch.no_grad():
        pt_log_probs = pt_model(img_batch).squeeze(1).numpy()

    # Pure-NumPy binary verification
    weights = load_bin_weights("weights/model_weights.bin", "weights/model_meta.json")
    np_logits = numpy_forward(img_batch.numpy(), weights)
    np_log_probs = np_logits - np.log(np.sum(np.exp(np_logits), axis=-1, keepdims=True))

    max_diff = float(np.max(np.abs(pt_log_probs - np_log_probs)))
    pred_text = decode_ctc_greedy(np.argmax(np_log_probs, axis=-1).tolist())

    print(f"Ground truth: '{label}' | Predicted: '{pred_text}'")
    print(f"Max abs diff between PyTorch and pure-NumPy binary inference: {max_diff:.2e}")
    assert max_diff < 1e-4, "Mismatch between PyTorch and exported binary!"
    print("[PASS] BatchNorm-fused binary weights match PyTorch exactly.")
