import argparse
import time

import jiwer
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import SyntheticOCRDataset, ctc_collate_fn
from model import CRNN
from vocab import BLANK_IDX, decode_ctc_greedy


def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device):
    model.eval()
    total_loss = 0.0
    all_preds, all_targets = [], []

    with torch.no_grad():
        for imgs, targets, input_widths, target_lengths, texts in loader:
            imgs = imgs.to(device)
            targets = targets.to(device)
            input_lengths = (input_widths // 2).to(device)
            target_lengths = target_lengths.to(device)

            log_probs = model(imgs).transpose(0, 1)
            loss = criterion(log_probs, targets, input_lengths, target_lengths)
            total_loss += loss.item()

            preds = log_probs.argmax(dim=-1).transpose(0, 1).cpu().tolist()
            for seq, valid_len, gt_text in zip(preds, input_lengths.tolist(), texts):
                decoded = decode_ctc_greedy(seq[:valid_len])
                all_preds.append(decoded)
                all_targets.append(gt_text)

    avg_loss = total_loss / max(1, len(loader))
    cer = jiwer.cer(all_targets, all_preds)
    return avg_loss, cer, list(zip(all_targets[:3], all_preds[:3]))


def main():
    parser = argparse.ArgumentParser(description="Train CRNN OCR from scratch")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--train-samples", type=int, default=64000)
    parser.add_argument("--val-samples", type=int, default=4000)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=str, default="best_model.pt")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_gpus = torch.cuda.device_count()
    print(f"Training on device: {device} (GPUs detected: {num_gpus})")

    train_ds = SyntheticOCRDataset(num_samples=args.train_samples)
    val_ds = SyntheticOCRDataset(num_samples=args.val_samples)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        collate_fn=ctc_collate_fn,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.workers > 0),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        collate_fn=ctc_collate_fn,
        persistent_workers=(args.workers > 0),
    )

    model = CRNN(batch_first=True).to(device)
    if num_gpus > 1:
        print(f"Wrapping CRNN in DataParallel across {num_gpus} GPUs")
        model = nn.DataParallel(model, dim=0)

    criterion = nn.CTCLoss(blank=BLANK_IDX, zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_cer = float("inf")

    for epoch in range(1, args.epochs + 1):
        model.train()
        start_t = time.time()
        running_loss = 0.0

        for step, (imgs, targets, input_widths, target_lengths, _) in enumerate(train_loader, 1):
            imgs = imgs.to(device)
            targets = targets.to(device)
            input_lengths = (input_widths // 2).to(device)
            target_lengths = target_lengths.to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                log_probs = model(imgs).transpose(0, 1)
                loss = criterion(log_probs, targets, input_lengths, target_lengths)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item()
            if step % 100 == 0 or step == len(train_loader):
                print(f"  Epoch {epoch:02d} [{step}/{len(train_loader)}] | Train CTC Loss: {running_loss / step:.4f}")

        scheduler.step()
        val_loss, val_cer, samples = evaluate(model, val_loader, criterion, device)
        elapsed = time.time() - start_t

        print(f"Epoch {epoch:02d}/{args.epochs:02d} ({elapsed:.1f}s) | Val Loss: {val_loss:.4f} | Val CER: {val_cer * 100:.2f}%")
        for gt, pred in samples:
            print(f"    GT: '{gt}'  -->  PRED: '{pred}'")

        if val_cer < best_cer:
            best_cer = val_cer
            raw_model = model.module if isinstance(model, nn.DataParallel) else model
            torch.save(raw_model.state_dict(), args.out)
            print(f"  [*] Saved new best checkpoint to {args.out} (CER: {best_cer * 100:.2f}%)")


if __name__ == "__main__":
    main()
