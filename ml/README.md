# ml/ — Erweiterung der Klassifikation

Erweitert FRULEX vom handcrafted-Feature-Ansatz (GLCM/LBP/Farbe + KNN/Decision Tree)
um lernende Klassifikatoren. Beide Skripte werden **vom Repo-Root** ausgeführt.

## 1. Baseline — stärkere flache Klassifikatoren

```bash
uv run python ml/baseline_sklearn.py
```

Vergleicht **KNN vs. SVM vs. RandomForest** per stratifizierter 5-fach-Kreuz­validierung
auf den *bestehenden* Feature-Datensätzen (`datasets/stat.json`, `lbp.json`,
`color_data.json`). Zeigt, wie viel ein besserer Klassifikator bei identischen
Features gegenüber dem aktuellen KNN bringt — schnell, kein Training nötig.

## 2. CNN — Transfer Learning (der eigentliche Sprung)

```bash
# eingefroren (schnell, ~6 Min auf MPS) -> ~95.7% Test-Accuracy
uv run python ml/train_cnn.py --epochs 15

# bestes Ergebnis: Backbone mittrainieren + Tütenbilder einbeziehen
uv run python ml/train_cnn.py --epochs 18 --finetune --include-tuete
```

Vortrainiertes **MobileNetV3-Large** (ImageNet), neuer Klassifikationskopf auf
die 30 Klassen. Trainiert direkt auf `images/<Klasse>/{train,test}` —
**ersetzt** Hintergrundentfernung + GLCM/LBP/Farbe + KNN. Das Netz lernt Farbe,
Textur und Form selbst.

**Flags:**
- `--finetune` — entfriert das Backbone (differenzielle Lernrate: Backbone lr/10,
  Kopf voll), damit die ImageNet-Features verfeinert statt zerstört werden.
- `--include-tuete` — nimmt die `images/<Klasse>/tuete/`-Bilder (Obst in Tüte)
  ins Training auf und hält je Klasse 1 Bild als **Bag-Test** zurück (ehrliche
  Messung der Tüten-Generalisierung auf nie trainierten Bildern).

**Ergebnisse (`--finetune --include-tuete`, 18 Epochen):**
- Clean Test: **98.7%** (vs. 82% KNN)
- Bag-Test (Obst in Tüte, nie trainiert): **62.1%** — vorher praktisch 0%

**Ausgaben:**
- `models/mobilenet_v3_fruit.pt` — bestes Modell (inkl. Klassennamen)
- `results/confusion_matrix.png` — Verwechslungen sichtbar (Apfel-/Tomatensorten)
- Per-Klasse Precision/Recall/F1 + Bag-Test in der Konsole

## 3. Einzelbild-Inferenz

```bash
uv run python ml/predict.py pfad/zum/bild.jpg
uv run python ml/predict.py bild1.jpg bild2.jpg --topk 5
uv run python ml/predict.py bild.jpg --min-confidence 0.75   # strenger
```

Lädt das trainierte Modell und gibt die Top-k Klassen mit Wahrscheinlichkeiten
aus. **Konfidenz-Schwelle (Default 60%):** liegt die Top-1-Sicherheit darunter,
wird *kein* Vorschlag angezeigt, sondern „Keine sichere Erkennung" — besser
nichts zeigen als falsch raten. Begründung des Werts steht kommentiert im Code.

## Hardware
Nutzt automatisch **MPS** (Apple Silicon), sonst CUDA, sonst CPU.

## Nächste sinnvolle Schritte (noch offen)
- **Mehr Tütenbilder** sammeln — aktuell nur ~2/Klasse; der Bag-Test (62%) steigt
  damit deutlich.
- **Sensor-Fusion:** Gewicht (steckt schon im Dateinamen / `stat`-Features) als
  Zusatz-Input ins CNN — stark gegen Sortenverwechslung.
- **YOLO:** Objekterkennung statt Klassifikation, um mehrere Früchte zu *zählen*.
- **Edge-Deployment:** Modell nach TFLite/ONNX quantisieren.
