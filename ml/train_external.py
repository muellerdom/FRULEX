"""
Transfer Learning auf einem EXTERNEN Internet-Datensatz statt den Projektbildern.

Datensatz: HuggingFace 'Nattakarn/fruit-and-vegetable-image-recognition'
(36 Klassen Obst/Gemuese, REALE/variable Hintergruende, 2490 Train / 623 Test).

Warum: Das hauseigene Modell wurde auf dunklem Studio-Hintergrund trainiert und
ist dadurch hintergrund-abhaengig (eine weisse Internet-Banane kam nur auf
56.9 % Konfidenz). Hypothese: ein Datensatz mit variablen Hintergruenden liefert
ein Modell, das auf Fremdbildern robuster ist. Dieses Skript trainiert genau das
und ermoeglicht den direkten Vergleich auf denselben Fremdbildern.

Hinweis: FRUVEG67 selbst ist nicht oeffentlich herunterladbar (nur Paper); dies
ist eine vergleichbare, frei verfuegbare Varianz-Hintergrund-Alternative.

Aufruf (vom Repo-Root):
    uv run python ml/train_external.py --epochs 15 --finetune
"""

import argparse

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from train_cnn import MODELS, build_model, build_transforms, pick_device

DATASET_ID = "Nattakarn/fruit-and-vegetable-image-recognition"
CKPT_PATH = MODELS / "mobilenet_v3_external.pt"


class HFImageDataset(Dataset):
    def __init__(self, hf_split, img_col, label_col, transform):
        self.ds = hf_split
        self.img_col, self.label_col = img_col, label_col
        self.transform = transform

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        ex = self.ds[idx]
        img = ex[self.img_col].convert("RGB")
        return self.transform(img), int(ex[self.label_col])


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    pred_all, true_all = [], []
    for imgs, labels in loader:
        out = model(imgs.to(device))
        pred_all.extend(out.argmax(1).cpu().numpy().tolist())
        true_all.extend(labels.numpy().tolist())
    return np.array(true_all), np.array(pred_all)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--finetune", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    device = pick_device()
    print(f"Device: {device}")

    from datasets import load_dataset
    print("Lade Datensatz (Download beim ersten Mal ~1.7 GB) ...")
    ds = load_dataset(DATASET_ID)
    cols = ds["train"].column_names
    img_col = "image" if "image" in cols else cols[0]
    label_col = "label" if "label" in cols else [c for c in cols if c != img_col][0]
    classes = ds["train"].features[label_col].names
    print(f"{len(classes)} Klassen | Train {len(ds['train'])} | Test {len(ds['test'])}")

    train_tf, eval_tf = build_transforms()
    train_loader = DataLoader(
        HFImageDataset(ds["train"], img_col, label_col, train_tf),
        batch_size=args.batch_size, shuffle=True, num_workers=args.workers)
    test_loader = DataLoader(
        HFImageDataset(ds["test"], img_col, label_col, eval_tf),
        batch_size=args.batch_size, shuffle=False, num_workers=args.workers)

    model = build_model(len(classes), args.finetune).to(device)
    criterion = nn.CrossEntropyLoss()
    if args.finetune:
        optimizer = torch.optim.Adam([
            {"params": model.features.parameters(), "lr": args.lr * 0.1},
            {"params": model.classifier.parameters(), "lr": args.lr},
        ])
    else:
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.Adam(params, lr=args.lr)

    MODELS.mkdir(exist_ok=True)
    best_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum, correct, total = 0.0, 0, 0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            out = model(imgs)
            loss = criterion(out, labels)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * imgs.size(0)
            correct += (out.argmax(1) == labels).sum().item()
            total += labels.size(0)

        y_true, y_pred = evaluate(model, test_loader, device)
        test_acc = (y_true == y_pred).mean()
        print(f"Epoch {epoch:02d}/{args.epochs} | loss={loss_sum/total:.3f} "
              f"train_acc={correct/total:.3f} | test_acc={test_acc:.3f}")
        if test_acc > best_acc:
            best_acc = test_acc
            torch.save({"state_dict": model.state_dict(), "classes": classes},
                       CKPT_PATH)

    print(f"\nBeste Test-Accuracy (extern): {best_acc:.3f} -> {CKPT_PATH}")


if __name__ == "__main__":
    main()
