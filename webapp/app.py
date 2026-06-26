import json
import os
import sys
import tempfile

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from c_optimized.optimized_lib import get_LBP_optimized  # noqa: E402

app = FastAPI(title="FRULEX Klassifikation")

DATASET_PATH = os.path.join(ROOT, "datasets", "lbp.json")


def _load_dataset() -> dict:
    with open(DATASET_PATH) as f:
        return json.load(f)


def _lbp_distance(a: list[float], b: list[float]) -> float:
    return sum((a[i] - b[i]) ** 2 for i in range(min(len(a), len(b))))


def knn_classify(lbp: list[float], k: int = 3) -> tuple[str, float]:
    dataset = _load_dataset()
    ranking: list[tuple[str, float]] = []

    for class_name, samples in dataset.items():
        for sample in samples:
            dist = _lbp_distance(lbp, sample)
            ranking.append((class_name, dist))

    ranking.sort(key=lambda x: x[1])

    votes: dict[str, int] = {}
    for cls, _ in ranking[:k]:
        votes[cls] = votes.get(cls, 0) + 1

    best = max(votes, key=votes.get)
    return best, ranking[0][1]


@app.post("/classify")
async def classify(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Nur Bilddateien erlaubt")

    suffix = ".jpg" if "jpeg" in (file.content_type or "") else ".png"

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    try:
        original_dir = os.getcwd()
        os.chdir(ROOT)
        lbp = get_LBP_optimized(tmp_path)
        os.chdir(original_dir)
    finally:
        os.unlink(tmp_path)

    if lbp is None:
        raise HTTPException(status_code=500, detail="Feature-Extraktion fehlgeschlagen")

    predicted_class, distance = knn_classify(lbp)
    display_name = predicted_class.replace("-", " ").replace("_", " ")

    return JSONResponse({
        "class": predicted_class,
        "display": display_name,
        "distance": round(distance, 6),
    })


@app.get("/", response_class=HTMLResponse)
async def root():
    html_path = os.path.join(os.path.dirname(__file__), "static", "index.html")
    with open(html_path, encoding="utf-8") as f:
        return f.read()


if __name__ == "__main__":
    import uvicorn

    ssl_args = {}
    cert = os.path.join(ROOT, "cert.pem")
    key = os.path.join(ROOT, "key.pem")
    if os.path.exists(cert) and os.path.exists(key):
        ssl_args = {"ssl_certfile": cert, "ssl_keyfile": key}

    uvicorn.run("webapp.app:app", host="0.0.0.0", port=8000, reload=True, **ssl_args)
