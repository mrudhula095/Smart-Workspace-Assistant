"""Train + evaluate one architecture.

    python -m swa.train --data-root data/mrlEyes_2018_01 --arch mobilenet_v3_small --epochs 8

Outputs in results/<arch>/: best.pt (checkpoint), metrics.json (test-set numbers that
go on your resume), history.json (per-epoch curves), splits.json (which subjects were
in which split, so the experiment is reproducible).
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .data import MRLEyes, build_splits
from .models import ARCHS, build_model, count_params
from .preprocess import IMG_SIZE


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, device, criterion, optimizer=None, scaler=None, amp=False, desc=""):
    """One pass over `loader`. Trains if an optimizer is given, otherwise only evaluates."""
    training = optimizer is not None
    model.train(training)
    total_loss, n, probs, labels = 0.0, 0, [], []
    with torch.set_grad_enabled(training):
        for x, y in tqdm(loader, desc=desc, leave=False):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=amp):
                logits = model(x).squeeze(1)
            loss = criterion(logits.float(), y)
            if training:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            total_loss += loss.item() * x.size(0)
            n += x.size(0)
            probs.append(torch.sigmoid(logits.detach().float()).cpu())
            labels.append(y.cpu())
    return total_loss / n, torch.cat(probs).numpy(), torch.cat(labels).numpy()


def metrics_from(probs, labels):
    preds = (probs >= 0.5).astype(int)
    labels = labels.astype(int)
    p, r, f1, _ = precision_recall_fscore_support(labels, preds, average="binary", zero_division=0)
    return {"accuracy": float(accuracy_score(labels, preds)), "precision": float(p),
            "recall": float(r), "f1": float(f1),
            "confusion_matrix [[TN,FP],[FN,TP]] (positive = open)": confusion_matrix(labels, preds).tolist()}


def breakdown(items, probs):
    """Accuracy per condition. This is the honest 'where does it fail?' analysis."""
    preds = (probs >= 0.5).astype(int)
    labels = np.array([it["label"] for it in items])
    groups = {"glasses": {0: "no_glasses", 1: "glasses"},
              "lighting": {0: "bad_light", 1: "good_light"},
              "reflections": {0: "none", 1: "small", 2: "large"}}
    out = {}
    for key, names in groups.items():
        for value, name in names.items():
            idx = [i for i, it in enumerate(items) if it["meta"][key] == value]
            if idx:
                out[f"{key}={name}"] = {"n": len(idx),
                                        "accuracy": float((preds[idx] == labels[idx]).mean())}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--arch", choices=ARCHS, default="mobilenet_v3_small")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--patience", type=int, default=3, help="early-stop after N epochs w/o val gain")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--max-per-split", type=int, default=None, help="subsample for a quick smoke test")
    ap.add_argument("--no-pretrained", action="store_true")
    args = ap.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    out = Path(args.out_dir) / args.arch
    out.mkdir(parents=True, exist_ok=True)

    splits, subjects = build_splits(args.data_root, seed=args.seed, max_per_split=args.max_per_split)
    (out / "splits.json").write_text(json.dumps(subjects, indent=2))
    print({k: f"{len(v)} images / {len(subjects[k])} subjects" for k, v in splits.items()})

    def loader(name, train):
        return DataLoader(MRLEyes(splits[name], train=train), batch_size=args.batch_size,
                          shuffle=train, num_workers=args.workers, pin_memory=amp,
                          drop_last=train)

    train_dl, val_dl, test_dl = loader("train", True), loader("val", False), loader("test", False)

    model = build_model(args.arch, pretrained=not args.no_pretrained).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler(device.type, enabled=amp)

    history, best_acc, stale = [], -1.0, 0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr_loss, tr_p, tr_y = run_epoch(model, train_dl, device, criterion, optimizer, scaler, amp, f"train {epoch}")
        va_loss, va_p, va_y = run_epoch(model, val_dl, device, criterion, amp=amp, desc=f"val {epoch}")
        scheduler.step()
        tr_acc = float(((tr_p >= 0.5) == tr_y).mean())
        va_acc = float(((va_p >= 0.5) == va_y).mean())
        history.append({"epoch": epoch, "train_loss": tr_loss, "train_acc": tr_acc,
                        "val_loss": va_loss, "val_acc": va_acc, "seconds": round(time.time() - t0, 1)})
        print(history[-1])
        if va_acc > best_acc:  # keep the checkpoint that did best on VALIDATION data
            best_acc, stale = va_acc, 0
            torch.save({"arch": args.arch, "model": model.state_dict(), "img_size": IMG_SIZE}, out / "best.pt")
        else:
            stale += 1
            if stale >= args.patience:
                print("early stopping")
                break

    # The test set is touched exactly once, with the best validation checkpoint.
    model.load_state_dict(torch.load(out / "best.pt", map_location=device)["model"])
    _, te_p, te_y = run_epoch(model, test_dl, device, criterion, amp=amp, desc="test")
    result = {"arch": args.arch, "num_params": count_params(model), "best_val_acc": best_acc,
              "test": metrics_from(te_p, te_y), "test_breakdown": breakdown(splits["test"], te_p),
              "args": vars(args)}
    (out / "metrics.json").write_text(json.dumps(result, indent=2))
    (out / "history.json").write_text(json.dumps(history, indent=2))
    print(json.dumps(result["test"], indent=2))


if __name__ == "__main__":
    main()
