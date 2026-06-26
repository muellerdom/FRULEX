"""
Mehrere Fruechte zaehlen: YOLO (Detektion) -> MobileNetV3 (feine Klassifikation).

Warum diese Zwei-Stufen-Pipeline?
  Euer Datensatz besteht aus EINZELfrucht-Bildern OHNE Bounding-Box-Labels.
  Damit laesst sich kein eigener Detektor trainieren. Ein vortrainiertes YOLO
  liefert aber generische Objekt-Boxen; jeder Ausschnitt geht dann durch euren
  feinen 30-Klassen-Classifier. So bekommt man Lokalisierung + Stueckzahl, ohne
  Boxen annotieren zu muessen.

  GRENZEN (ehrlich):
   - Ein COCO-vortrainiertes YOLO kennt von eurem Sortiment nur apple/banana/
     orange als Objektklassen -> Fenchel, Radieschen etc. werden u. U. nicht
     als Box erkannt. Volle Abdeckung braucht ein auf euren Artikeln
     fein-getuntes YOLO -- und dafuer muesst ihr Boxen annotieren.
   - Alternative fuer euer kontrolliertes Setup (Obst auf dunklem Grund):
     klassische Segmentierung (remove_bg + Connected Components, habt ihr schon)
     findet ALLE Artikel heute, ohne YOLO und ohne Annotationen.

Die feine Klassifikation nutzt die Konfidenz-Schwelle aus predict.py: unsichere
Ausschnitte (z. B. Nicht-Obst-Boxen) werden nicht mitgezaehlt.

Aufruf (vom Repo-Root):
    uv run python ml/count_yolo.py bild_mit_mehreren_fruechten.jpg
    uv run python ml/count_yolo.py szene.jpg --det-conf 0.3 --min-confidence 0.5
"""

import argparse
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

from train_cnn import MODELS, build_model, build_transforms, pick_device
from predict import DEFAULT_MIN_CONFIDENCE


def load_classifier(device):
    ckpt_path = MODELS / "mobilenet_v3_fruit.pt"
    if not ckpt_path.exists():
        raise SystemExit(f"Kein Classifier unter {ckpt_path}. Erst trainieren.")
    ckpt = torch.load(ckpt_path, map_location=device)
    classes = ckpt["classes"]
    model = build_model(len(classes), finetune=False).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    _, eval_tf = build_transforms()
    return model, classes, eval_tf


@torch.no_grad()
def classify_crop(model, classes, eval_tf, device, crop: Image.Image):
    x = eval_tf(crop).unsqueeze(0).to(device)
    probs = F.softmax(model(x), dim=1)[0]
    idx = int(probs.argmax())
    return classes[idx], float(probs[idx])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image", help="Bild mit (mehreren) Fruechten")
    ap.add_argument("--det-conf", type=float, default=0.25,
                    help="YOLO-Detektionsschwelle")
    ap.add_argument("--min-confidence", type=float,
                    default=DEFAULT_MIN_CONFIDENCE,
                    help="Classifier-Schwelle; darunter wird nicht gezaehlt")
    ap.add_argument("--model", default="yolov8n.pt",
                    help="vortrainiertes YOLO-Modell (wird ggf. geladen)")
    args = ap.parse_args()

    path = Path(args.image)
    if not path.exists():
        raise SystemExit(f"Datei nicht gefunden: {path}")

    try:
        from ultralytics import YOLO
    except ImportError:
        raise SystemExit("ultralytics fehlt:  uv add ultralytics")

    device = pick_device()
    model, classes, eval_tf = load_classifier(device)
    yolo = YOLO(args.model)

    img = Image.open(path).convert("RGB")
    results = yolo.predict(source=str(path), conf=args.det_conf, verbose=False)
    boxes = results[0].boxes

    print(f"\n{path.name}: {len(boxes)} Objekt-Box(en) detektiert")
    counts = Counter()
    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
        crop = img.crop((x1, y1, x2, y2))
        label, prob = classify_crop(model, classes, eval_tf, device, crop)
        if prob < args.min_confidence:
            print(f"  Box {i+1}: unsicher ({label} {prob*100:.0f}%) -> nicht gezaehlt")
            continue
        counts[label] += 1
        print(f"  Box {i+1} [{x1},{y1},{x2},{y2}]: {label} ({prob*100:.0f}%)")

    print("\n=== Stueckzahl je Sorte ===")
    if not counts:
        print("  (nichts sicher erkannt)")
    for label, n in counts.most_common():
        print(f"  {label}: {n}")
    print(f"  Gesamt: {sum(counts.values())}")


if __name__ == "__main__":
    main()
