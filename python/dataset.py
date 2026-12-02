import glob
import math
import random

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import Dataset
from torchvision import datasets

from vocab import CHARS, encode_text

IMG_HEIGHT = 64
EMNIST_BYCLASS_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"


def find_system_fonts() -> list[str]:
    font_paths = glob.glob("/usr/share/fonts/**/*.ttf", recursive=True)
    valid = [
        p for p in font_paths
        if not any(bad in p.lower() for bad in ["emoji", "noto-color", "opensymbol", "dingbats"])
    ]
    return valid if valid else ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]


def generate_random_expression() -> str:
    mode = random.choices(["math", "alnum_code", "words", "hard_twins"], weights=[0.42, 0.22, 0.24, 0.12])[0]

    if mode == "math":
        vars_pool = ["x", "y", "z", "a", "b", "c", "n", "t", "θ", "π"]
        funcs = ["sin", "cos", "tan", "log", "ln", "√"]
        templates = [
            lambda: f"{random.randint(1, 99)}{random.choice(vars_pool)}^{random.randint(2, 5)} {random.choice(['+', '-'])} {random.randint(1, 50)}{random.choice(vars_pool)} = {random.randint(-20, 100)}",
            lambda: f"{random.choice(funcs)}({random.choice(vars_pool)}) {random.choice(['+', '-'])} {random.randint(1, 20)} = {round(random.uniform(-9.9, 9.9), 2)}",
            lambda: f"({random.choice(vars_pool)} {random.choice(['+', '-'])} {random.randint(1, 15)}) / ({random.choice(vars_pool)} {random.choice(['+', '-'])} {random.randint(1, 15)})",
            lambda: f"∫ {random.randint(2, 9)}{random.choice(vars_pool)}^{random.randint(2, 4)} d{random.choice(['x', 't'])}",
            lambda: f"Σ ({random.choice(['i', 'n'])}={random.randint(0, 1)} to {random.randint(5, 20)}) {random.randint(1, 9)}{random.choice(['i', 'n'])}",
            lambda: f"{random.randint(10, 999)} {random.choice(['+', '-', '*', '/'])} {random.randint(1, 99)} = {random.randint(1, 999)}",
        ]
        return random.choice(templates)()

    elif mode == "hard_twins":
        twins = ["0O0o", "1lI1i", "5S5s", "2Z2z", "8B8", "6G6", "9g9", "uvUV", "rn m"]
        chunks = [random.choice(twins) for _ in range(random.randint(2, 3))]
        return " ".join(chunks)

    elif mode == "alnum_code":
        length = random.randint(5, 14)
        pool = "".join(c for c in "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz-_:/.#" if c in CHARS)
        return "".join(random.choices(pool, k=length))

    else:
        syllables = [
            "pro", "gram", "rust", "code", "data", "net", "work", "sys", "tem",
            "math", "calc", "line", "fast", "ocr", "scan", "test", "node", "file",
            "true", "zero", "byte", "char", "word", "text", "read", "sync", "loop",
        ]
        words = []
        for _ in range(random.randint(1, 4)):
            w = "".join(random.choices(syllables, k=random.randint(1, 3)))
            if random.random() < 0.35:
                w = w.capitalize()
            elif random.random() < 0.15:
                w = w.upper()
            words.append(w)
        sentence = " ".join(words)
        if random.random() < 0.4:
            sentence += random.choice([".", "!", "?", ":", ";"])
        return sentence


class HybridOCRDataset(Dataset):
    """Combines synthetic font-rendered math/text lines with stitched real EMNIST handwritten sequences."""

    def __init__(self, num_samples: int = 10000, img_height: int = IMG_HEIGHT, use_emnist: bool = True, data_dir: str = "data"):
        self.num_samples = num_samples
        self.img_height = img_height
        self.fonts = find_system_fonts()
        self.emnist_imgs = None
        self.emnist_labels = None

        if use_emnist:
            try:
                ds = datasets.EMNIST(root=data_dir, split="byclass", train=True, download=True)
                self.emnist_imgs = ds.data.numpy().transpose(0, 2, 1)
                self.emnist_labels = ds.targets.numpy()
                print(f"Loaded {len(self.emnist_imgs):,} real EMNIST handwritten character samples.")
            except Exception as e:
                print(f"[INFO] EMNIST unavailable ({e}); using 100% synthetic font generator.")

    def __len__(self) -> int:
        return self.num_samples

    def _render_emnist_sequence(self) -> tuple[np.ndarray, str]:
        seq_len = random.randint(4, 15)
        indices = np.random.randint(0, len(self.emnist_imgs), size=seq_len)
        strips = []
        chars = []

        for idx in indices:
            if chars and chars[-1] != " " and random.random() < 0.16:
                strips.append(np.zeros((28, random.randint(10, 18)), dtype=np.uint8))
                chars.append(" ")

            ch_img = self.emnist_imgs[idx]
            ch_char = EMNIST_BYCLASS_CHARS[int(self.emnist_labels[idx])]

            cols = np.where(ch_img.max(axis=0) > 20)[0]
            if len(cols) > 0:
                ch_img = ch_img[:, max(0, cols[0] - 1) : min(28, cols[-1] + 2)]

            shift_y = random.randint(-2, 2)
            M = np.float32([[1, 0, 0], [0, 1, shift_y]])
            ch_img = cv2.warpAffine(ch_img, M, (ch_img.shape[1], 28), borderValue=0)

            strips.append(ch_img)
            strips.append(np.zeros((28, random.randint(0, 4)), dtype=np.uint8))
            chars.append(ch_char)

        line = np.concatenate(strips, axis=1)
        line = np.pad(line, ((6, 6), (8, 8)), mode="constant", constant_values=0)

        if random.random() < 0.45:
            k = random.choice([2, 3])
            kernel = np.ones((k, k), np.uint8)
            line = cv2.dilate(line, kernel, iterations=1) if random.random() < 0.6 else cv2.erode(line, kernel, iterations=1)

        if random.random() < 0.35:
            line = cv2.GaussianBlur(line, (3, 3), 0)

        h, w = line.shape
        new_w = max(16, int(math.ceil((w * (self.img_height / float(h))) / 4.0) * 4))
        resized = cv2.resize(line, (new_w, self.img_height), interpolation=cv2.INTER_AREA)
        return resized.astype(np.float32) / 255.0, "".join(chars).strip()

    def _render_text_image(self, text: str) -> np.ndarray:
        font_path = random.choice(self.fonts)
        font_size = random.randint(32, 46)
        try:
            font = ImageFont.truetype(font_path, font_size)
        except Exception:
            font = ImageFont.load_default()

        dummy = Image.new("L", (1, 1), 255)
        draw = ImageDraw.Draw(dummy)
        bbox = draw.textbbox((0, 0), text, font=font)
        text_w = max(16, bbox[2] - bbox[0])
        text_h = max(16, bbox[3] - bbox[1])

        pad_x = random.randint(10, 24)
        pad_y = random.randint(8, 18)
        canvas_w = text_w + 2 * pad_x
        canvas_h = text_h + 2 * pad_y

        bg_val = random.randint(215, 255)
        fg_val = random.randint(0, 75)

        img = Image.new("L", (canvas_w, canvas_h), bg_val)
        draw = ImageDraw.Draw(img)
        draw.text((pad_x - bbox[0], pad_y - bbox[1]), text, fill=fg_val, font=font)
        arr = np.array(img, dtype=np.uint8)

        if random.random() < 0.65:
            shear = random.uniform(-0.22, 0.22)
            M = np.float32([[1, shear, -shear * canvas_h / 2], [0, 1, 0]])
            arr = cv2.warpAffine(arr, M, (canvas_w, canvas_h), borderValue=bg_val)

        if random.random() < 0.5:
            k = random.choice([2, 3])
            kernel = np.ones((k, k), np.uint8)
            arr = cv2.erode(arr, kernel, iterations=1) if random.random() < 0.5 else cv2.dilate(arr, kernel, iterations=1)

        if random.random() < 0.4:
            arr = cv2.GaussianBlur(arr, (3, 3), 0)
        if random.random() < 0.5:
            noise = np.random.normal(0, random.uniform(3, 12), arr.shape)
            arr = np.clip(arr.astype(np.float32) + noise, 0, 255).astype(np.uint8)

        h, w = arr.shape
        new_w = max(16, int(math.ceil((w * (self.img_height / float(h))) / 4.0) * 4))
        arr = cv2.resize(arr, (new_w, self.img_height), interpolation=cv2.INTER_AREA)
        return (255.0 - arr.astype(np.float32)) / 255.0

    def __getitem__(self, idx: int):
        if self.emnist_imgs is not None and random.random() < 0.65:
            img, text = self._render_emnist_sequence()
        else:
            text = generate_random_expression()
            img = self._render_text_image(text)

        target = torch.tensor(encode_text(text), dtype=torch.long)
        img_tensor = torch.from_numpy(img).unsqueeze(0)
        return img_tensor, target, text


SyntheticOCRDataset = HybridOCRDataset


def ctc_collate_fn(batch):
    imgs, targets, texts = zip(*batch)
    max_w = max(img.shape[2] for img in imgs)
    batch_size = len(imgs)

    padded_imgs = torch.zeros((batch_size, 1, IMG_HEIGHT, max_w), dtype=torch.float32)
    input_widths = []
    for i, img in enumerate(imgs):
        w = img.shape[2]
        padded_imgs[i, :, :, :w] = img
        input_widths.append(w)

    target_lengths = torch.tensor([len(t) for t in targets], dtype=torch.long)
    concatenated_targets = torch.cat(targets)

    return padded_imgs, concatenated_targets, torch.tensor(input_widths, dtype=torch.long), target_lengths, texts
