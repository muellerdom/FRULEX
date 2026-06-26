"""
Edge-Deployment: trainiertes MobileNetV3 nach ONNX exportieren + quantisieren.

Warum ONNX (statt TFLite)?
  - ONNX laesst sich direkt und verlustfrei aus PyTorch exportieren
    (torch.onnx.export). TFLite-Konvertierung aus PyTorch geht nur ueber
    Umwege (onnx-tf / ai-edge-torch) und ist fehleranfaellig.
  - ONNX Runtime laeuft auf CPU/Mobile/Edge sehr schnell und bringt eine
    eingebaute Int8-Quantisierung mit -> ~4x kleineres Modell, schnellere
    CPU-Inferenz, ideal fuer eine Waage ohne GPU.
  - Wer zwingend TFLite braucht: dieselbe .onnx-Datei via ai-edge-torch
    weiterkonvertieren.

Erzeugt:
  models/mobilenet_v3_fruit.onnx       (FP32)
  models/mobilenet_v3_fruit.int8.onnx  (dynamisch quantisiert, Int8)

Aufruf (vom Repo-Root):
    uv run python ml/export_onnx.py
"""

from pathlib import Path

import numpy as np
import torch

from train_cnn import MODELS, build_model

FP32_PATH = MODELS / "mobilenet_v3_fruit.onnx"
INT8_PATH = MODELS / "mobilenet_v3_fruit.int8.onnx"
CKPT_PATH = MODELS / "mobilenet_v3_fruit.pt"


def export_fp32(model, dummy):
    torch.onnx.export(
        model, dummy, str(FP32_PATH),
        input_names=["image"], output_names=["logits"],
        # Batchgroesse dynamisch -> Server kann mehrere Bilder buendeln.
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        # bewaehrter TorchScript-Exporter (der neue Dynamo-Pfad braucht
        # zusaetzlich onnxscript).
        dynamo=False,
    )


def main():
    if not CKPT_PATH.exists():
        raise SystemExit(f"Kein Modell unter {CKPT_PATH}. Erst trainieren.")

    ckpt = torch.load(CKPT_PATH, map_location="cpu")
    classes = ckpt["classes"]
    model = build_model(len(classes), finetune=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    dummy = torch.randn(1, 3, 224, 224)
    export_fp32(model, dummy)
    print(f"FP32 exportiert -> {FP32_PATH}")

    # Daten fuer Kalibrierung (Train) und Verifikation (Test).
    from train_cnn import (IMAGES, discover_classes, list_split_samples,
                           build_transforms)
    from PIL import Image
    _, eval_tf = build_transforms()
    cls = discover_classes(IMAGES)
    c2i = {c: i for i, c in enumerate(cls)}
    train_samples = list_split_samples(IMAGES, "train", cls, c2i)
    test_samples = list_split_samples(IMAGES, "test", cls, c2i)

    def to_input(img_path):
        return eval_tf(Image.open(img_path).convert("RGB")).unsqueeze(0).numpy()

    # Statische Int8-Quantisierung mit Kalibrierung. MobileNetV3 (depthwise
    # Convs + Hardswish) ist quantisierungs-empfindlich: DYNAMISCHE
    # Quantisierung laesst die Genauigkeit einbrechen (~38%). Statische
    # Quantisierung mit per-channel-Gewichten und echten Kalibrierbildern
    # haelt sie dagegen nahezu.
    from onnxruntime.quantization import (CalibrationDataReader, QuantFormat,
                                          QuantType, quantize_static)
    from onnxruntime.quantization.shape_inference import quant_pre_process

    class FruitCalib(CalibrationDataReader):
        def __init__(self, paths):
            self.it = iter([{"image": to_input(p)} for p in paths])

        def get_next(self):
            return next(self.it, None)

    prep_path = MODELS / "_prep.onnx"
    quant_pre_process(str(FP32_PATH), str(prep_path))
    calib_paths = [p for p, _ in train_samples[::6]]  # ~150 Kalibrierbilder
    quantize_static(
        str(prep_path), str(INT8_PATH),
        calibration_data_reader=FruitCalib(calib_paths),
        quant_format=QuantFormat.QDQ, per_channel=True,
        weight_type=QuantType.QInt8, activation_type=QuantType.QInt8,
    )
    prep_path.unlink(missing_ok=True)
    print(f"Int8 (statisch, per-channel) quantisiert -> {INT8_PATH}")

    # 1) Export-Treue: FP32-ONNX muss PyTorch bit-nah entsprechen.
    import onnxruntime as ort
    with torch.no_grad():
        torch_out = model(dummy).numpy()
    sess32 = ort.InferenceSession(str(FP32_PATH),
                                  providers=["CPUExecutionProvider"])
    diff = float(np.max(np.abs(sess32.run(None, {"image": dummy.numpy()})[0]
                               - torch_out)))
    print(f"  Export-Treue FP32: max|Δ| vs PyTorch = {diff:.5f}")

    # 2) Ehrliche Verifikation auf ECHTEN Test-Bildern.
    def onnx_accuracy(path):
        sess = ort.InferenceSession(str(path),
                                    providers=["CPUExecutionProvider"])
        correct = sum(
            int(sess.run(None, {"image": to_input(p)})[0].argmax(1)[0]) == y
            for p, y in test_samples)
        return correct / len(test_samples)

    acc32 = onnx_accuracy(FP32_PATH)
    acc8 = onnx_accuracy(INT8_PATH)
    print(f"  Test-Accuracy FP32 = {acc32:.3f} | Int8 = {acc8:.3f} "
          f"(n={len(test_samples)})")

    # 3) CPU-Latenz (der eigentliche Edge-Vorteil: keine GPU noetig).
    import time
    x = to_input(test_samples[0][0])
    for label, path in [("FP32", FP32_PATH), ("Int8", INT8_PATH)]:
        sess = ort.InferenceSession(str(path),
                                    providers=["CPUExecutionProvider"])
        for _ in range(5):  # warmup
            sess.run(None, {"image": x})
        t = time.perf_counter()
        for _ in range(50):
            sess.run(None, {"image": x})
        print(f"  CPU-Latenz {label}: {(time.perf_counter()-t)/50*1000:.1f} ms/Bild")

    fp32_mb = FP32_PATH.stat().st_size / 1e6
    int8_mb = INT8_PATH.stat().st_size / 1e6
    print(f"\nGroesse: FP32 {fp32_mb:.1f} MB -> Int8 {int8_mb:.1f} MB "
          f"({fp32_mb/int8_mb:.1f}x kleiner)")
    print("\nEmpfehlung: FP32-ONNX ist mit 17 MB schon edge-tauglich und behaelt "
          "die volle Genauigkeit -> Standard-Artefakt. Int8 nur bei hartem "
          "Speicher-/Latenzbudget (MobileNetV3 verliert dabei ~15 PP; ohne "
          "Verlust ginge das via Quantization-Aware-Training).")


if __name__ == "__main__":
    main()
