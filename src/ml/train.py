from pathlib import Path

import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


BASE_DIR = Path(__file__).resolve().parents[2]
DATASET_PATH = BASE_DIR / "data" / "ram_samples.csv"
MODEL_PATH = BASE_DIR / "models" / "ram_doctor.pkl"
MODEL_INFO_PATH = BASE_DIR / "models" / "model_info.pkl"


def load_dataset() -> tuple[pd.DataFrame, pd.Series]:
    """Carga y separa características y objetivo."""

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            "No se encontró el dataset. "
            "Ejecuta primero: python -m src.dataset.generator"
        )

    dataset = pd.read_csv(DATASET_PATH)

    if "estado_ram" not in dataset.columns:
        raise ValueError(
            "El dataset no contiene la columna 'estado_ram'."
        )

    X = dataset.drop(columns=["estado_ram"])
    y = dataset["estado_ram"]

    return X, y


def evaluate_model(
    name: str,
    model,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> float:
    """Entrena y evalúa un modelo."""

    print("\n" + "=" * 65)
    print(f"Entrenando: {name}")
    print("=" * 65)

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    print(f"Accuracy: {accuracy * 100:.2f}%\n")

    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0,
        )
    )

    return accuracy


def main() -> None:
    X, y = load_dataset()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    models = {
        "Árbol de decisión": DecisionTreeClassifier(
            criterion="entropy",
            max_depth=12,
            min_samples_leaf=4,
            random_state=42,
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=15,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        ),
    }

    results = {}

    for name, model in models.items():
        accuracy = evaluate_model(
            name,
            model,
            X_train,
            X_test,
            y_train,
            y_test,
        )

        results[name] = {
            "model": model,
            "accuracy": accuracy,
        }

    best_name = max(
        results,
        key=lambda name: results[name]["accuracy"],
    )

    best_model = results[best_name]["model"]
    best_accuracy = results[best_name]["accuracy"]

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(best_model, MODEL_PATH)

    joblib.dump(
        {
            "model_name": best_name,
            "accuracy": best_accuracy,
            "features": list(X.columns),
            "classes": list(best_model.classes_),
        },
        MODEL_INFO_PATH,
    )

    print("\n" + "=" * 65)
    print("RESULTADO FINAL")
    print("=" * 65)
    print(f"Mejor modelo: {best_name}")
    print(f"Accuracy: {best_accuracy * 100:.2f}%")
    print(f"Modelo guardado en: {MODEL_PATH}")
    print(f"Información guardada en: {MODEL_INFO_PATH}")


if __name__ == "__main__":
    main()