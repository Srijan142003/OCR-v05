import argparse
import math
import cv2
import numpy as np
import torch

from dataset import IMG_HEIGHT
from model import CRNN
from vocab import decode_ctc_greedy


def preprocess_photo(image_path: str) -> torch.Tensor:
    gray = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    # Adaptive threshold + Otsu cleanup to handle uneven phone camera shadows
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Crop tightly around ink bounding box
    coords = cv2.findNonZero(thresh)
    if coords is not None:
        x, y, w, h = cv2.boundingRect(coords)
        pad = max(8, int(h * 0.15))
        y0, y1 = max(0, y - pad), min(gray.shape[0], y + h + pad)
        x0, x1 = max(0, x - pad), min(gray.shape[1], x + w + pad)
        cropped = gray[y0:y1, x0:x1]
    else:
        cropped = gray

    h, w = cropped.shape
    new_w = max(16, int(math.ceil((w * (IMG_HEIGHT / float(h))) / 4.0) * 4))
    resized = cv2.resize(cropped, (new_w, IMG_HEIGHT), interpolation=cv2.INTER_AREA)

    # Invert so background ~ 0.0 and ink ~ 1.0
    norm = (255.0 - resized.astype(np.float32)) / 255.0
    return torch.from_numpy(norm).unsqueeze(0).unsqueeze(0)  # (1, 1, 64, W)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("image", help="Path to handwritten text/equation image")
    parser.add_argument("--ckpt", default="best_model.pt")
    args = parser.parse_args()

    model = CRNN()
    model.load_state_dict(torch.load(args.ckpt, map_location="cpu", weights_only=True))
    model.eval()

    tensor = preprocess_photo(args.image)
    with torch.no_grad():
        log_probs = model(tensor).squeeze(1)  # (T, C)
        pred_indices = log_probs.argmax(dim=-1).tolist()

    print(f"Predicted text: '{decode_ctc_greedy(pred_indices)}'")
