from pathlib import Path

import joblib
import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[2]
MODEL_PATH = BASE_DIR / "models" / "pc_doctor.pkl"
MODEL_INFO_PATH = BASE_DIR / "models" / "model_info.pkl"


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "No se encontró el modelo. Ejecuta primero: python src/ml/train.py"
        )

    if not MODEL_INFO_PATH.exists():
        raise FileNotFoundError(
            "No se encontró model_info.pkl. Vuelve a entrenar el modelo."
        )

    model = joblib.load(MODEL_PATH)
    model_info = joblib.load(MODEL_INFO_PATH)

    return model, model_info


def ask_yes_no(symptom: str) -> int:
    readable_name = symptom.replace("_", " ").capitalize()

    while True:
        answer = input(f"{readable_name}? [s/n]: ").strip().lower()

        if answer in {"s", "si", "sí", "1"}:
            return 1

        if answer in {"n", "no", "0"}:
            return 0

        print("Respuesta inválida. Escribe s o n.")


def predict_failure() -> None:
    model, model_info = load_model()

    features = model_info["features"]

    print("\n" + "=" * 60)
    print("PC DOCTOR AI")
    print("=" * 60)
    print("Responde las siguientes preguntas con s o n.\n")

    answers = {}

    for symptom in features:
        answers[symptom] = ask_yes_no(symptom)

    input_data = pd.DataFrame([answers], columns=features)

    prediction = model.predict(input_data)[0]

    probabilities = model.predict_proba(input_data)[0]
    classes = model.classes_

    ranking = sorted(
        zip(classes, probabilities),
        key=lambda item: item[1],
        reverse=True,
    )

    print("\n" + "=" * 60)
    print("RESULTADO DEL DIAGNÓSTICO")
    print("=" * 60)
    print(f"Falla más probable: {prediction}")
    print(f"Confianza: {ranking[0][1] * 100:.2f}%")

    print("\nOtras posibilidades:")

    for failure, probability in ranking[1:4]:
        print(f"- {failure}: {probability * 100:.2f}%")

    print(
        "\nAviso: este resultado es orientativo y no sustituye "
        "una revisión técnica profesional."
    )


if __name__ == "__main__":
    predict_failure()