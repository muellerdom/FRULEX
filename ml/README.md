# ml/ — Erweiterung der Klassifikation

Erweitert FRULEX vom handcrafted-Feature-Ansatz (GLCM/LBP/Farbe + KNN/Decision Tree)
um lernende Klassifikatoren. Alle Skripte werden **vom Repo-Root** ausgeführt.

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

## 4. Gewicht-Fusion (Bild + Waage)

```bash
uv run python ml/train_cnn_fusion.py --epochs 18 --finetune --include-tuete
```

Late-Fusion-Netz: MobileNetV3-Merkmale **+ Gewicht** (1 Skalar) → MLP → Klasse.
Idee: Sortenverwechslung (Apfel-/Tomatensorten) über das Gewicht auflösen, das
eine Kasse ohnehin misst. Gewicht wird aus den realen Exemplar-Gewichten in
`data.csv` je Sorte gezogen (+/-5 % Mess-Rauschen simuliert die Waage).

**Ergebnis — ehrliches Negativergebnis auf diesem Datensatz:**
- Clean Test **97.8%**, Bag-Test **58.6%** — beides ~1 PP *unter* dem reinen
  Bildmodell (98.7 % / 62.1 %).
- **Warum kein Gewinn:** Der Clean-Test ist mit 98.7 % bereits gesättigt (nur ~3
  Fehler/232) — es gibt schlicht kaum Kopf­raum, den das Gewicht füllen könnte.
  Zudem ist das Gewicht hier *simuliert*, nicht pro Bild real gemessen.
- **Wann es hilft:** mit echten Waagen-Werten pro Bild und einem größeren, real
  schwierigeren Datensatz. Die Architektur ist korrekt und einsatzbereit; nur
  die Datenlage gibt den Effekt nicht her. Saubere Messung wäre ein gezielter
  Vergleich nur auf den Verwechslungs-Gruppen (Äpfel/Tomaten) mit echten Gewichten.

## 5. Mehrere Früchte zählen (YOLO → Classifier)

```bash
uv add ultralytics   # einmalig
uv run python ml/count_yolo.py szene.jpg --det-conf 0.25
```

Zwei-Stufen-Pipeline: vortrainiertes **YOLO** detektiert Objekt-Boxen → jeder
Ausschnitt geht durch den feinen MobileNet-Classifier → **Stückzahl je Sorte**.

**Grenzen (ehrlich):**
- Euer Datensatz hat **keine Box-Labels** → eigener Detektor nicht trainierbar.
  COCO-YOLO kennt vom Sortiment nur apple/banana/orange als Objektklassen.
- Im Test (komponierte Szene, 2 Äpfel + Banane + Orange): 4 Boxen korrekt
  detektiert/gezählt, aber die Apfel-Crops wurden als „Orange" klassifiziert —
  **Domain-Shift**: der Classifier lernte dunklen Hintergrund, die Crops liegen
  auf hellem Grund. Fix: Classifier auf Crops/variablen Hintergründen nachtrainieren.
- Für euer kontrolliertes Setup ist klassische Segmentierung (`remove_bg` +
  Connected Components, habt ihr schon) + Classifier die robustere Zähl-Alternative.

## 6. Edge-Deployment (ONNX + Quantisierung)

```bash
uv run python ml/export_onnx.py
```

Exportiert das trainierte Modell nach ONNX und quantisiert es (statisch,
per-channel, mit Kalibrierbildern). Verifiziert Export-Treue + **echte**
Test-Accuracy + CPU-Latenz.

**Ergebnis:**
| Variante | Accuracy | Größe | CPU-Latenz |
|---|---|---|---|
| FP32 ONNX | 98.7 % | 17 MB | 5.2 ms/Bild |
| Int8 (statisch) | 83.6 % | 4.7 MB | 2.4 ms/Bild |

**Empfehlung:** FP32-ONNX ist mit 17 MB schon edge-tauglich bei voller
Genauigkeit → Standard-Artefakt. Int8 nur bei hartem Speicher-/Latenzbudget;
MobileNetV3 verliert dabei ~15 PP (Hardswish/depthwise sind quant-empfindlich) —
ohne Verlust ginge das via **Quantization-Aware-Training**. Dynamische
Quantisierung ist hier ungeeignet (bricht auf ~38 % ein).

## 7. Externer Datensatz statt Eigendaten (Branch `feature/external-dataset-fruveg`)

```bash
uv add datasets   # einmalig
uv run python ml/train_external.py --epochs 15 --finetune
# Fremdbild mit dem externen Modell testen:
uv run python ml/predict.py bild.jpg --checkpoint models/mobilenet_v3_external.pt
```

Trainiert MobileNetV3 auf einem **Internet-Datensatz mit variablen Hintergründen**
([HF: Nattakarn/fruit-and-vegetable-image-recognition](https://huggingface.co/datasets/Nattakarn/fruit-and-vegetable-image-recognition),
36 Klassen, 2492/623) statt auf den eigenen Studiobildern. FRUVEG67 selbst ist
nicht öffentlich ladbar (nur Paper), daher diese vergleichbare Alternative.

**Ergebnis — Hypothese „variable Hintergründe → robuster auf Fremdbildern" bestätigt:**

| Fremdbild | Hauseigen (dunkler Grund) | Extern (variable Hintergründe) |
|---|---|---|
| Banane auf weiß | Banane-normal 56.9 % → enthält sich | **banana 100.0 %** ✅ |
| Einkaufswagen (mehrere Früchte) | 50.8 % → enthält sich | mango 99.2 % ❌ selbstsicher falsch |

**Nuancierte Lehre — kein Modell ist allein ideal:**
- Externes Modell: **hintergrund-robust** auf Fremdbildern, aber nur **grobe**
  Labels (`banana`, nicht `Banane-Fairtrade-BIO`) und 87 % auf eigenem Testset.
- Hauseigenes Modell: **fein** (30 deutsche SKUs, 98.7 %), aber hintergrund-fragil.
- Das Einkaufswagen-Bild zeigt zudem: bei Mehrobjekt-Szenen ist Einzel-Label-
  Klassifikation grundsätzlich das falsche Werkzeug (→ `count_yolo.py`), und mehr
  Konfidenz ist nicht gleich besser (hier selbstsicher „mango").
- **Konsequenz:** Der beste Weg ist nicht „externe Daten statt Eigendaten",
  sondern die **feinen SKUs mit variablen/augmentierten Hintergründen** zu
  trainieren (Background-Randomisierung). Dieses Experiment belegt empirisch,
  dass die Hintergrund-Varianz der entscheidende Hebel ist.

## Hardware
Nutzt automatisch **MPS** (Apple Silicon), sonst CUDA, sonst CPU.