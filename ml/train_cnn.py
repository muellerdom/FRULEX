"""
Transfer Learning mit MobileNetV3 fuer die Obst/Gemuese-Klassifikation.

Ersetzt die handcrafted Pipeline (Hintergrundentfernung + GLCM/LBP/Farbe + KNN)
durch ein vortrainiertes CNN, das Farbe, Textur und Form selbst lernt. Trainiert
direkt auf der bestehenden Ordnerstruktur images/<Klasse>/{train,test}.

Schritte:
  1. vortrainiertes MobileNetV3-Large laden (ImageNet)
  2. Backbone einfrieren, neuen Klassifikationskopf auf die N Klassen setzen
  3. Kopf trainieren (Data Augmentation auf dem Train-Split)
  4. auf dem Test-Split auswerten: Accuracy, per-Klasse Precision/Recall/F1
     und Confusion Matrix (PNG), um Sortenverwechslungen sichtbar zu machen

Aufruf (vom Repo-Root):
    uv run python ml/train_cnn.py --epochs 20
"""

import argparse
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

REPO = Path(__file__).resolve().parent.parent
IMAGES = REPO / "images"
RESULTS = REPO / "results"
MODELS = REPO / "models"

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
IMG_EXTS = (".jpg", ".jpeg", ".png")


def pick_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")  # Apple Silicon
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class FruitDataset(Dataset):
    """Dataset aus einer expliziten (Pfad, Label)-Liste, damit Train/Test und
    die optionalen Tuetenbilder frei zusammengestellt werden koennen."""

    def __init__(self, samples: list[tuple[Path, int]], transform):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        return self.transform(img), label


def list_split_samples(root: Path, split: str, classes, class_to_idx):
    """Sammelt images/<Klasse>/<split>/*.jpg. Die losen Originalbilder direkt
    unter images/<Klasse>/ werden ignoriert -- nur train|test."""
    samples = []
    for c in classes:
        d = root / c / split
        if not d.is_dir():
            continue
        for f in sorted(os.listdir(d)):
            if f.lower().endswith(IMG_EXTS):
                samples.append((d / f, class_to_idx[c]))
    return samples


def list_tuete_samples(root: Path, classes, class_to_idx, holdout_per_class=1):
    """Teilt die wenigen Tuetenbilder je Klasse auf: bei >=2 Bildern wandert
    holdout_per_class in einen separaten, NICHT trainierten Bag-Test (damit die
    Tueten-Generalisierung ehrlich gemessen wird), der Rest geht ins Training.
    Bei nur 1 Bild geht es komplett ins Training."""
    train_s, bagtest_s = [], []
    for c in classes:
        d = root / c / "tuete"
        if not d.is_dir():
            continue
        files = sorted(f for f in os.listdir(d) if f.lower().endswith(IMG_EXTS))
        held = files[:holdout_per_class] if len(files) >= 2 else []
        rest = files[len(held):]
        for f in held:
            bagtest_s.append((d / f, class_to_idx[c]))
        for f in rest:
            train_s.append((d / f, class_to_idx[c]))
    return train_s, bagtest_s


def discover_classes(root: Path) -> list[str]:
    classes = [
        d for d in sorted(os.listdir(root))
        if (root / d).is_dir() and d != "background"
    ]
    return classes


def build_transforms():
    train_tf = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(20),
        # Tueten verzerren die Form und erzeugen Reflexe -- Perspektive und
        # leichter Blur simulieren das, damit das Modell nicht nur das saubere
        # Studiobild lernt und auf Tueten/Handyfotos besser generalisiert.
        transforms.RandomPerspective(distortion_scale=0.3, p=0.5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return train_tf, eval_tf


def build_model(num_classes: int, finetune: bool) -> nn.Module:
    model = models.mobilenet_v3_large(
        weights=models.MobileNet_V3_Large_Weights.IMAGENET1K_V2
    )
    if not finetune:
        for p in model.features.parameters():
            p.requires_grad = False
    # Klassifikationskopf auf unsere Klassenzahl umbauen.
    in_feat = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(in_feat, num_classes)
    return model


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_pred, all_true = [], []
    for imgs, labels in loader:
        imgs = imgs.to(device)
        out = model(imgs)
        pred = out.argmax(1).cpu().numpy()
        all_pred.extend(pred.tolist())
        all_true.extend(labels.numpy().tolist())
    return np.array(all_true), np.array(all_pred)


def save_confusion_matrix(y_true, y_pred, classes, out_path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix

    cm = confusion_matrix(y_true, y_pred, labels=range(len(classes)))
    fig, ax = plt.subplots(figsize=(13, 12))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=90, fontsize=7)
    ax.set_yticklabels(classes, fontsize=7)
    ax.set_xlabel("Vorhergesagt")
    ax.set_ylabel("Tatsaechlich")
    ax.set_title("Confusion Matrix (Test-Split)")
    # Zellwerte eintragen (nur != 0, damit es lesbar bleibt).
    thresh = cm.max() / 2 if cm.max() else 0
    for i in range(len(classes)):
        for j in range(len(classes)):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=6,
                        color="white" if cm[i, j] > thresh else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--finetune", action="store_true",
                        help="auch das Backbone mittrainieren (mehr Daten noetig)")
    parser.add_argument("--include-tuete", action="store_true",
                        help="Tuetenbilder ins Training aufnehmen (+ Bag-Test)")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    device = pick_device()
    print(f"Device: {device}")

    classes = discover_classes(IMAGES)
    class_to_idx = {c: i for i, c in enumerate(classes)}
    print(f"{len(classes)} Klassen erkannt.")

    train_tf, eval_tf = build_transforms()
    train_samples = list_split_samples(IMAGES, "train", classes, class_to_idx)
    test_samples = list_split_samples(IMAGES, "test", classes, class_to_idx)

    bagtest_samples = []
    if args.include_tuete:
        tuete_train, bagtest_samples = list_tuete_samples(
            IMAGES, classes, class_to_idx)
        train_samples += tuete_train
        print(f"Tuetenbilder: +{len(tuete_train)} ins Training, "
              f"{len(bagtest_samples)} als Bag-Test zurueckgehalten")

    train_ds = FruitDataset(train_samples, train_tf)
    test_ds = FruitDataset(test_samples, eval_tf)
    print(f"Train: {len(train_ds)} Bilder | Test: {len(test_ds)} Bilder")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.workers)
    bagtest_loader = (
        DataLoader(FruitDataset(bagtest_samples, eval_tf),
                   batch_size=args.batch_size, shuffle=False,
                   num_workers=args.workers)
        if bagtest_samples else None)

    model = build_model(len(classes), args.finetune).to(device)
    criterion = nn.CrossEntropyLoss()
    if args.finetune:
        # Differenzielle Lernraten: vortrainiertes Backbone vorsichtig (lr/10),
        # frischer Kopf mit voller Rate -- so werden die ImageNet-Features
        # verfeinert statt zerstoert.
        optimizer = torch.optim.Adam([
            {"params": model.features.parameters(), "lr": args.lr * 0.1},
            {"params": model.classifier.parameters(), "lr": args.lr},
        ])
    else:
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.Adam(params, lr=args.lr)

    best_acc = 0.0
    MODELS.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    ckpt_path = MODELS / "mobilenet_v3_fruit.pt"

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss, correct, total = 0.0, 0, 0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            out = model(imgs)
            loss = criterion(out, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * imgs.size(0)
            correct += (out.argmax(1) == labels).sum().item()
            total += labels.size(0)

        y_true, y_pred = evaluate(model, test_loader, device)
        test_acc = (y_true == y_pred).mean()
        print(f"Epoch {epoch:02d}/{args.epochs} | "
              f"train_loss={running_loss/total:.3f} "
              f"train_acc={correct/total:.3f} | test_acc={test_acc:.3f}")

        if test_acc > best_acc:
            best_acc = test_acc
            torch.save({"state_dict": model.state_dict(), "classes": classes},
                       ckpt_path)

    print(f"\nBeste Test-Accuracy: {best_acc:.3f}  (Modell -> {ckpt_path})")

    # Abschlussbericht mit dem besten Modell.
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    y_true, y_pred = evaluate(model, test_loader, device)

    from sklearn.metrics import classification_report
    print("\n=== Per-Klasse-Report (Test-Split) ===")
    print(classification_report(y_true, y_pred, target_names=classes,
                                digits=3, zero_division=0))

    # Ehrliche Messung der Tueten-Generalisierung auf nie trainierten Bildern.
    if bagtest_loader is not None:
        bt_true, bt_pred = evaluate(model, bagtest_loader, device)
        bag_acc = (bt_true == bt_pred).mean() if len(bt_true) else float("nan")
        print(f"=== Bag-Test (zurueckgehaltene Tuetenbilder, n={len(bt_true)}): "
              f"accuracy = {bag_acc:.3f} ===")

    cm_path = RESULTS / "confusion_matrix.png"
    save_confusion_matrix(y_true, y_pred, classes, cm_path)
    print(f"Confusion Matrix gespeichert -> {cm_path}")


if __name__ == "__main__":
    main()
