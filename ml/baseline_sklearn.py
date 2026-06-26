"""
Baseline-Vergleich: KNN vs. SVM vs. RandomForest auf den BESTEHENDEN
handcrafted Features (datasets/stat.json, lbp.json, color_data.json).

Ziel: zeigen, wie viel ein staerkerer flacher Klassifikator gegenueber dem
aktuellen KNN bringt -- bei identischen Features. Bewertung per stratifizierter
k-facher Kreuzvalidierung, damit der Vergleich fair und ohne separaten
Test-Split auskommt.

Aufruf (vom Repo-Root):
    uv run python ml/baseline_sklearn.py
"""

import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

REPO = Path(__file__).resolve().parent.parent
DATASETS = REPO / "datasets"

# Dieselben Feature-Datensaetze, die das Projekt schon erzeugt.
FEATURE_SETS = ["stat", "lbp", "color_data"]


def load_dataset(name: str, drop_background: bool = True):
    """Laedt datasets/<name>.json und flacht verschachtelte Feature-Listen ab.

    Spiegelt die Logik aus decisionTree.get_dataset, nutzt aber absolute Pfade,
    damit das Skript unabhaengig vom Arbeitsverzeichnis laeuft.
    """
    with open(DATASETS / f"{name}.json") as f:
        raw = json.load(f)

    X, y = [], []
    for label, rows in raw.items():
        if drop_background and label == "background":
            continue
        for row in rows:
            feat = []
            for v in row:
                if isinstance(v, list):
                    feat.extend(v)
                else:
                    feat.append(v)
            X.append(feat)
            y.append(label)
    return np.asarray(X, dtype=float), np.asarray(y)


def build_models():
    """KNN als Referenz (entspricht dem aktuellen Projektansatz) plus zwei
    staerkere flache Klassifikatoren. StandardScaler ist fuer KNN/SVM wichtig,
    da diese auf Distanzen bzw. Skalen reagieren."""
    return {
        "KNN (k=5)": make_pipeline(
            StandardScaler(), KNeighborsClassifier(n_neighbors=5)
        ),
        "SVM (RBF)": make_pipeline(
            StandardScaler(), SVC(kernel="rbf", C=10.0, gamma="scale")
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=300, random_state=42, n_jobs=-1
        ),
    }


def evaluate(name: str):
    X, y = load_dataset(name)
    # Folds nicht groesser als die kleinste Klasse waehlen.
    min_class = np.min(np.unique(y, return_counts=True)[1])
    n_splits = max(2, min(5, int(min_class)))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    print(f"\n=== Feature-Set '{name}'  (n={len(X)}, dim={X.shape[1]}, "
          f"Klassen={len(set(y))}, {n_splits}-fold CV) ===")
    for label, model in build_models().items():
        scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy")
        print(f"  {label:<14} accuracy = {scores.mean():.3f} "
              f"(+/- {scores.std():.3f})")


def main():
    print("Baseline-Vergleich flacher Klassifikatoren auf handcrafted Features")
    for name in FEATURE_SETS:
        if (DATASETS / f"{name}.json").exists():
            evaluate(name)
        else:
            print(f"\n(uebersprungen: datasets/{name}.json nicht gefunden)")
    print("\nFazit-Hinweis: SVM/RandomForest schlagen KNN auf denselben Features "
          "meist deutlich -- der naechste Schritt (CNN) ersetzt die Features ganz.")


if __name__ == "__main__":
    main()
