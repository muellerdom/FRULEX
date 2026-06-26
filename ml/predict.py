"""
Einzelbild-Inferenz mit dem trainierten MobileNetV3-Modell.

Laedt models/mobilenet_v3_fruit.pt (Modellgewichte + Klassennamen) und gibt fuer
ein oder mehrere Bilder die Top-k wahrscheinlichsten Klassen aus.

Aufruf (vom Repo-Root):
    uv run python ml/predict.py images/Gurke/test/PICT_XXXX.JPG
    uv run python ml/predict.py bild1.jpg bild2.jpg --topk 5

Voraussetzung: Modell wurde zuvor mit ml/train_cnn.py trainiert.
"""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

from train_cnn import MODELS, build_model, build_transforms, pick_device


def load_model(device):
    ckpt_path = MODELS / "mobilenet_v3_fruit.pt"
    if not ckpt_path.exists():
        raise SystemExit(
            f"Kein Modell unter {ckpt_path}. Erst trainieren:\n"
            f"    uv run python ml/train_cnn.py --epochs 15"
        )
    ckpt = torch.load(ckpt_path, map_location=device)
    classes = ckpt["classes"]
    model = build_model(len(classes), finetune=False).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, classes


@torch.no_grad()
def predict(model, classes, eval_tf, device, img_path: Path, topk: int):
    img = Image.open(img_path).convert("RGB")
    x = eval_tf(img).unsqueeze(0).to(device)
    probs = F.softmax(model(x), dim=1)[0]
    k = min(topk, len(classes))
    top_p, top_i = probs.topk(k)
    return [(classes[i], float(p)) for p, i in zip(top_p, top_i)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("images", nargs="+", help="ein oder mehrere Bildpfade")
    parser.add_argument("--topk", type=int, default=3)
    args = parser.parse_args()

    device = pick_device()
    model, classes = load_model(device)
    _, eval_tf = build_transforms()

    for path_str in args.images:
        path = Path(path_str)
        if not path.exists():
            print(f"\n{path}  -> Datei nicht gefunden")
            continue
        results = predict(model, classes, eval_tf, device, path, args.topk)
        best_label, best_p = results[0]
        print(f"\n{path.name}")
        print(f"  -> {best_label}  ({best_p*100:.1f}%)")
        for label, p in results[1:]:
            print(f"     {label:<26} {p*100:5.1f}%")


if __name__ == "__main__":
    main()
