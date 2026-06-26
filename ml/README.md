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
uv run python ml/train_cnn.py --epochs 20
# optional auch das Backbone mittrainieren:
uv run python ml/train_cnn.py --epochs 25 --finetune
```

Vortrainiertes **MobileNetV3-Large** (ImageNet), Backbone eingefroren, neuer
Klassifikationskopf auf die 29 Klassen. Trainiert direkt auf
`images/<Klasse>/{train,test}` — **ersetzt** Hintergrundentfernung +
GLCM/LBP/Farbe + KNN. Das Netz lernt Farbe, Textur und Form selbst.

**Ausgaben:**
- `models/mobilenet_v3_fruit.pt` — bestes Modell (inkl. Klassennamen)
- `results/confusion_matrix.png` — Verwechslungen sichtbar (z. B. Apfelsorten,
  Tomatensorten — genau die teuren Fehler im Retail)
- Per-Klasse Precision/Recall/F1 in der Konsole

## Hardware
Nutzt automatisch **MPS** (Apple Silicon), sonst CUDA, sonst CPU.

## Nächste sinnvolle Schritte (noch offen)
- **Sensor-Fusion:** Gewicht (steckt schon im Dateinamen / `stat`-Features) als
  Zusatz-Input ins CNN — stark gegen Sortenverwechslung.
- **YOLO:** Objekterkennung statt Klassifikation, um mehrere Früchte zu *zählen*.
- **Edge-Deployment:** Modell nach TFLite/ONNX quantisieren.
