import torch
import torch.nn as nn

from vocab import VOCAB_SIZE


class CRNN(nn.Module):
    """
    Convolutional Recurrent Neural Network for 1D Sequence OCR (Text + Math).
    Input:  (B, 1, 64, W)  where W is a multiple of 4
    Output: (T, B, VOCAB_SIZE) log-probabilities for nn.CTCLoss, where T = W // 4
    """

    def __init__(self, vocab_size: int = VOCAB_SIZE, hidden_size: int = 128):
        super().__init__()
        self.hidden_size = hidden_size

        # CNN Backbone: collapses H from 64 -> 1 while downsampling W by 4x
        self.cnn = nn.Sequential(
            # Block 1: (B, 1, 64, W) -> (B, 32, 32, W/2)
            nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Block 2: (B, 32, 32, W/2) -> (B, 64, 16, W/4)
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Block 3: (B, 64, 16, W/4) -> (B, 128, 8, W/4)
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),

            # Block 4: (B, 128, 8, W/4) -> (B, 256, 4, W/4)
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),

            # Block 5: (B, 256, 4, W/4) -> (B, 256, 2, W/4)
            nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),

            # Block 6: Collapse remaining height 2 -> 1 -> (B, 256, 1, W/4)
            nn.Conv2d(256, 256, kernel_size=(2, 1), stride=(1, 1), padding=0, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )

        # Recurrent Sequence Encoder: 2-layer Bidirectional GRU
        self.rnn = nn.GRU(
            input_size=256,
            hidden_size=hidden_size,
            num_layers=2,
            bidirectional=True,
            batch_first=False,
        )

        # Frame-level Character Classifier
        self.fc = nn.Linear(hidden_size * 2, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, 64, W)
        features = self.cnn(x)               # (B, 256, 1, W/4)
        features = features.squeeze(2)       # (B, 256, T) where T = W/4
        features = features.permute(2, 0, 1) # (T, B, 256) for PyTorch GRU & CTCLoss

        rnn_out, _ = self.rnn(features)      # (T, B, hidden_size * 2)
        logits = self.fc(rnn_out)            # (T, B, vocab_size)
        return nn.functional.log_softmax(logits, dim=-1)


if __name__ == "__main__":
    from torch.utils.data import DataLoader
    from dataset import SyntheticOCRDataset, ctc_collate_fn

    model = CRNN()
    total_params = sum(p.numel() for p in model.parameters())
    print(f"CRNN initialized from scratch | Total parameters: {total_params:,}")

    ds = SyntheticOCRDataset(num_samples=4)
    loader = DataLoader(ds, batch_size=4, collate_fn=ctc_collate_fn)
    imgs, targets, input_widths, target_lengths, texts = next(iter(loader))

    log_probs = model(imgs)  # (T, B, VOCAB_SIZE)
    input_lengths = input_widths // 4

    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    loss = criterion(log_probs, targets, input_lengths, target_lengths)
    loss.backward()

    print(f"Batch input shape:  {tuple(imgs.shape)}")
    print(f"Log-probs shape:    {tuple(log_probs.shape)} (T={log_probs.shape[0]}, B={log_probs.shape[1]}, C={log_probs.shape[2]})")
    print(f"Initial CTC Loss:   {loss.item():.4f} (backward pass succeeded)")
