import json
from pathlib import Path

# Index 0 is reserved for CTC <blank>
CHARS = (
    "0123456789"
    "abcdefghijklmnopqrstuvwxyz"
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    " +-*/=^_()[]{}.,:;!?<>%√πθΣ∫"
)

BLANK_IDX = 0
CHAR_TO_IDX = {ch: i + 1 for i, ch in enumerate(CHARS)}
IDX_TO_CHAR = {i + 1: ch for i, ch in enumerate(CHARS)}
VOCAB_SIZE = len(CHARS) + 1  # +1 for <blank> at index 0


def encode_text(text: str) -> list[int]:
    return [CHAR_TO_IDX[ch] for ch in text if ch in CHAR_TO_IDX]


def decode_ctc_greedy(indices: list[int]) -> str:
    """Collapse consecutive duplicates and strip <blank> (0)."""
    result = []
    prev = BLANK_IDX
    for idx in indices:
        if idx != BLANK_IDX and idx != prev:
            result.append(IDX_TO_CHAR.get(idx, ""))
        prev = idx
    return "".join(result)


def save_vocab_json(out_path: str = "weights/vocab.json") -> None:
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "blank_idx": BLANK_IDX,
        "vocab_size": VOCAB_SIZE,
        "chars": list(CHARS),
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    save_vocab_json()
    sample = "3x^2 + 4y = 19"
    encoded = encode_text(sample)
    print(f"Vocab size (incl. blank): {VOCAB_SIZE}")
    print(f"Sample: '{sample}' -> {encoded}")
    print("Saved weights/vocab.json")
