"""
Gewicht-Fusion: MobileNetV3 (Bild) + Waagen-Gewicht -> gemeinsame Klassifikation.

Motivation: Die Restfehler des reinen Bildmodells sind aehnliche Sorten
(Apfel-Varianten, Tomatensorten). Die unterscheiden sich aber im GEWICHT
(z. B. Apfel Golden ~189 g vs. Jonagold ~596 g). Eine Kasse misst das Gewicht
ohnehin -- es als zweiten Eingang ins Netz zu geben, adressiert genau die
Sortenverwechslung.

Architektur (Late Fusion):
    Bild  -> MobileNetV3-Backbone -> 960-dim Merkmalsvektor  ┐
                                                             ├─ concat -> MLP -> Klasse
    Gewicht (1 standardisierter Skalar) ─────────────────────┘

Gewichtsquelle: data.csv enthaelt reale Exemplar-Gewichte je Sorte. Da sich die
realen Bilddateien nicht zuverlaessig 1:1 einem Einzelgewicht zuordnen lassen,
wird pro Bild ein Gewicht aus der Gewichtsverteilung SEINER Sorte gezogen
(+/- 5 % Mess-Rauschen) -- das simuliert die Waage realistisch.

  WICHTIG/ehrlich: Dadurch ist das Test-Gewicht per Konstruktion mit dem Label
  korreliert (so wie eine echte Waage es auch waere). Der gemessene Zugewinn
  setzt also eine korrekte Wiegung voraus und ist eher eine obere Schranke.

Aufruf (vom Repo-Root):
    uv run python ml/train_cnn_fusion.py --epochs 18 --finetune --include-tuete
"""

import argparse
import random

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models

from train_cnn import (
    IMAGES, MODELS, RESULTS, IMG_EXTS, pick_device, discover_classes,
    list_split_samples, list_tuete_samples, build_transforms,
)
from train_cnn import REPO  # Repo-Root fuer data.csv

DATA_CSV = REPO / "data.csv"


def load_category_weights(classes):
    """folder-Klassenname -> Liste realer Exemplar-Gewichte (aus data.csv).
    Header nutzt Leerzeichen ('Apfel GOLDEN DELICIOUS'), Ordner Bindestriche."""
    rows = [line.rstrip("\n").split(";") for line in open(DATA_CSV)]
    header = [h.strip() for h in rows[0]]
    by_name = {h: [] for h in header}
    for r in rows[1:]:
        for i, cell in enumerate(r):
            cell = cell.strip()
            if cell.isdigit():
                by_name[header[i]].append(float(cell))
    # nach Klassenindex sortieren
    per_class = []
    for c in classes:
        per_class.append(by_name.get(c.replace("-", " "), []))
    return per_class


class WeightFusionDataset(Dataset):
    def __init__(self, samples, transform, cat_weights, w_mean, w_std,
                 jitter=0.05, seed=0):
        self.samples = samples
        self.transform = transform
        self.cat_weights = cat_weights
        self.w_mean, self.w_std, self.jitter = w_mean, w_std, jitter
        self.rng = random.Random(seed)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = self.transform(Image.open(path).convert("RGB"))
        wlist = self.cat_weights[label]
        w = self.rng.choice(wlist) if wlist else self.w_mean
        w *= 1 + self.rng.uniform(-self.jitter, self.jitter)  # Waagen-Rauschen
        w = (w - self.w_mean) / self.w_std                    # standardisieren
        return img, torch.tensor([w], dtype=torch.float32), label


class WeightFusionNet(nn.Module):
    def __init__(self, num_classes, finetune):
        super().__init__()
        bb = models.mobilenet_v3_large(
            weights=models.MobileNet_V3_Large_Weights.IMAGENET1K_V2)
        if not finetune:
            for p in bb.features.parameters():
                p.requires_grad = False
        self.features = bb.features
        self.avgpool = bb.avgpool
        feat_dim = bb.classifier[0].in_features  # 960
        self.head = nn.Sequential(
            nn.Linear(feat_dim + 1, 512), nn.Hardswish(), nn.Dropout(0.2),
            nn.Linear(512, num_classes),
        )

    def forward(self, img, weight):
        x = self.avgpool(self.features(img))
        x = torch.flatten(x, 1)
        x = torch.cat([x, weight], dim=1)  # Late Fusion
        return self.head(x)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    pred_all, true_all = [], []
    for imgs, weights, labels in loader:
        out = model(imgs.to(device), weights.to(device))
        pred_all.extend(out.argmax(1).cpu().numpy().tolist())
        true_all.extend(labels.numpy().tolist())
    return np.array(true_all), np.array(pred_all)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=18)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--finetune", action="store_true")
    ap.add_argument("--include-tuete", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    device = pick_device()
    print(f"Device: {device}")

    classes = discover_classes(IMAGES)
    class_to_idx = {c: i for i, c in enumerate(classes)}
    cat_weights = load_category_weights(classes)

    # globale Standardisierungs-Statistik ueber alle Gewichte
    all_w = [w for lst in cat_weights for w in lst]
    w_mean, w_std = float(np.mean(all_w)), float(np.std(all_w))
    print(f"{len(classes)} Klassen | Gewicht mean={w_mean:.0f}g std={w_std:.0f}g")

    train_tf, eval_tf = build_transforms()
    train_samples = list_split_samples(IMAGES, "train", classes, class_to_idx)
    test_samples = list_split_samples(IMAGES, "test", classes, class_to_idx)
    bagtest_samples = []
    if args.include_tuete:
        tuete_train, bagtest_samples = list_tuete_samples(
            IMAGES, classes, class_to_idx)
        train_samples += tuete_train
        print(f"Tuetenbilder: +{len(tuete_train)} Training, "
              f"{len(bagtest_samples)} Bag-Test")

    mk = lambda s, tf, seed: WeightFusionDataset(
        s, tf, cat_weights, w_mean, w_std, seed=seed)
    train_loader = DataLoader(mk(train_samples, train_tf, 1),
                              batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers)
    test_loader = DataLoader(mk(test_samples, eval_tf, 2),
                             batch_size=args.batch_size, shuffle=False,
                             num_workers=args.workers)
    bagtest_loader = (DataLoader(mk(bagtest_samples, eval_tf, 3),
                                 batch_size=args.batch_size, shuffle=False,
                                 num_workers=args.workers)
                      if bagtest_samples else None)
    print(f"Train: {len(train_samples)} | Test: {len(test_samples)}")

    model = WeightFusionNet(len(classes), args.finetune).to(device)
    criterion = nn.CrossEntropyLoss()
    if args.finetune:
        optimizer = torch.optim.Adam([
            {"params": model.features.parameters(), "lr": args.lr * 0.1},
            {"params": model.head.parameters(), "lr": args.lr},
        ])
    else:
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.Adam(params, lr=args.lr)

    MODELS.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    ckpt_path = MODELS / "mobilenet_v3_fusion.pt"
    best_acc = 0.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum, correct, total = 0.0, 0, 0
        for imgs, weights, labels in train_loader:
            imgs, weights, labels = (imgs.to(device), weights.to(device),
                                     labels.to(device))
            optimizer.zero_grad()
            out = model(imgs, weights)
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
            torch.save({"state_dict": model.state_dict(), "classes": classes,
                        "w_mean": w_mean, "w_std": w_std}, ckpt_path)

    print(f"\nBeste Test-Accuracy (Fusion): {best_acc:.3f} -> {ckpt_path}")
    if bagtest_loader is not None:
        model.load_state_dict(torch.load(ckpt_path, map_location=device)["state_dict"])
        bt_true, bt_pred = evaluate(model, bagtest_loader, device)
        bag_acc = (bt_true == bt_pred).mean() if len(bt_true) else float("nan")
        print(f"Bag-Test (Fusion, n={len(bt_true)}): accuracy = {bag_acc:.3f}")


if __name__ == "__main__":
    main()
