from pathlib import Path

import joblib
import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[2]
MODEL_PATH = BASE_DIR / "models" / "pc_doctor.pkl"
MODEL_INFO_PATH = BASE_DIR / "models" / "model_info.pkl"


QUESTION_LABELS = {
    "no_enciende": "¿La computadora no enciende?",
    "sin_imagen": "¿La computadora no muestra imagen?",
    "pitidos": "¿Se escuchan pitidos al encender?",
    "reinicios": "¿La computadora se reinicia inesperadamente?",
    "pantalla_azul": "¿Aparece una pantalla azul?",
    "temperatura_alta": "¿La computadora alcanza temperaturas muy altas?",
    "ventiladores_no_giran": "¿Los ventiladores no giran?",
    "ruido_disco": "¿El disco produce ruidos extraños?",
    "bios_abre": "¿Puedes entrar a la BIOS?",
    "artefactos_graficos": "¿Aparecen líneas, cuadros o errores gráficos?",
    "apagados_repentinos": "¿La computadora se apaga repentinamente?",
    "windows_arranca": "¿Windows logra arrancar?",
    "usb_funciona": "¿Los puertos USB funcionan?",
    "leds_prenden": "¿Encienden los indicadores LED?",
    "beeps_continuos": "¿Se escuchan pitidos continuos?",
    "hora_incorrecta": "¿La fecha u hora se desconfigura?",
    "se_congela": "¿La computadora se congela?",
    "error_boot": "¿Aparece un error de arranque?",
}


# Preguntas específicas para cada tipo general de problema.
BRANCH_QUESTIONS = {
    "no_enciende": [
        "leds_prenden",
        "ventiladores_no_giran",
        "pitidos",
        "beeps_continuos",
        "temperatura_alta",
        "apagados_repentinos",
    ],

    "sin_imagen": [
        "pitidos",
        "beeps_continuos",
        "bios_abre",
        "artefactos_graficos",
        "leds_prenden",
        "ventiladores_no_giran",
        "reinicios",
    ],

    "no_arranca_windows": [
        "bios_abre",
        "error_boot",
        "ruido_disco",
        "pantalla_azul",
        "reinicios",
        "se_congela",
        "hora_incorrecta",
    ],

    "falla_durante_uso": [
        "temperatura_alta",
        "apagados_repentinos",
        "reinicios",
        "se_congela",
        "pantalla_azul",
        "artefactos_graficos",
        "ventiladores_no_giran",
        "hora_incorrecta",
    ],
}


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "No se encontró pc_doctor.pkl. "
            "Ejecuta primero: python src/ml/train.py"
        )

    if not MODEL_INFO_PATH.exists():
        raise FileNotFoundError(
            "No se encontró model_info.pkl. "
            "Vuelve a entrenar el modelo."
        )

    model = joblib.load(MODEL_PATH)
    model_info = joblib.load(MODEL_INFO_PATH)

    return model, model_info


def ask_yes_no(symptom: str) -> int:
    question = QUESTION_LABELS.get(
        symptom,
        symptom.replace("_", " ").capitalize(),
    )

    while True:
        response = input(f"\n{question} [s/n]: ").strip().lower()

        if response in {"s", "si", "sí", "1"}:
            return 1

        if response in {"n", "no", "0"}:
            return 0

        print("Respuesta inválida. Escribe s o n.")


def ask_initial_problem() -> str:
    print("\n¿Qué problema principal presenta la computadora?\n")

    print("1. No enciende")
    print("2. Enciende, pero no muestra imagen")
    print("3. Enciende y muestra imagen, pero Windows no inicia")
    print("4. Windows inicia, pero la computadora presenta fallas")

    options = {
        "1": "no_enciende",
        "2": "sin_imagen",
        "3": "no_arranca_windows",
        "4": "falla_durante_uso",
    }

    while True:
        selected = input("\nSelecciona una opción [1-4]: ").strip()

        if selected in options:
            return options[selected]

        print("Opción inválida. Escribe un número del 1 al 4.")


def create_initial_answers(
    features: list[str],
    branch: str,
) -> dict[str, int]:
    """
    Todos los síntomas comienzan en cero.

    Luego se establecen automáticamente los hechos que se
    deducen de la categoría inicial seleccionada.
    """

    answers = {
        feature: 0
        for feature in features
    }

    if branch == "no_enciende":
        answers.update({
            "no_enciende": 1,
            "sin_imagen": 1,
            "bios_abre": 0,
            "windows_arranca": 0,
            "artefactos_graficos": 0,
            "pantalla_azul": 0,
            "error_boot": 0,
        })

    elif branch == "sin_imagen":
        answers.update({
            "no_enciende": 0,
            "sin_imagen": 1,
            "windows_arranca": 0,
            "pantalla_azul": 0,
            "error_boot": 0,
        })

    elif branch == "no_arranca_windows":
        answers.update({
            "no_enciende": 0,
            "sin_imagen": 0,
            "windows_arranca": 0,
            "artefactos_graficos": 0,
        })

    elif branch == "falla_durante_uso":
        answers.update({
            "no_enciende": 0,
            "sin_imagen": 0,
            "windows_arranca": 1,
            "bios_abre": 1,
            "error_boot": 0,
        })

    return answers


def collect_branch_answers(
    branch: str,
    answers: dict[str, int],
) -> None:
    questions = BRANCH_QUESTIONS[branch]

    print("\nResponde únicamente las preguntas relacionadas con el problema.")

    for symptom in questions:
        answers[symptom] = ask_yes_no(symptom)


def predict(
    model,
    features: list[str],
    answers: dict[str, int],
):
    input_data = pd.DataFrame(
        [answers],
        columns=features,
    )

    prediction = model.predict(input_data)[0]
    probabilities = model.predict_proba(input_data)[0]

    ranking = sorted(
        zip(model.classes_, probabilities),
        key=lambda item: item[1],
        reverse=True,
    )

    return prediction, ranking


def get_positive_evidence(
    answers: dict[str, int],
) -> list[str]:
    evidence = []

    for symptom, answer in answers.items():
        if answer != 1:
            continue

        label = QUESTION_LABELS.get(
            symptom,
            symptom.replace("_", " "),
        )

        clean_label = (
            label.replace("¿", "")
            .replace("?", "")
        )

        evidence.append(clean_label)

    return evidence


def show_result(
    prediction: str,
    ranking: list[tuple[str, float]],
    answers: dict[str, int],
    number_of_questions: int,
) -> None:
    confidence = ranking[0][1]

    print("\n" + "=" * 65)
    print("RESULTADO DEL DIAGNÓSTICO")
    print("=" * 65)

    print(f"\nFalla más probable: {prediction}")
    print(f"Confianza: {confidence * 100:.2f}%")
    print(f"Preguntas específicas realizadas: {number_of_questions}")

    if confidence >= 0.80:
        print("Nivel del diagnóstico: alto")
    elif confidence >= 0.60:
        print("Nivel del diagnóstico: moderado")
    else:
        print("Nivel del diagnóstico: incierto")
        print(
            "Los síntomas pueden pertenecer a varias fallas "
            "o falta información."
        )

    evidence = get_positive_evidence(answers)

    if evidence:
        print("\nRespuestas que apoyaron el diagnóstico:")

        for item in evidence:
            print(f"- {item}")

    print("\nOtras posibilidades:")

    for failure, probability in ranking[1:4]:
        print(f"- {failure}: {probability * 100:.2f}%")

    print(
        "\nAviso: el diagnóstico es orientativo y no sustituye "
        "una revisión técnica profesional."
    )


def guided_diagnosis() -> None:
    model, model_info = load_model()

    features = model_info["features"]

    print("\n" + "=" * 65)
    print("PC DOCTOR AI — DIAGNÓSTICO GUIADO")
    print("=" * 65)

    branch = ask_initial_problem()

    answers = create_initial_answers(
        features,
        branch,
    )

    collect_branch_answers(
        branch,
        answers,
    )

    prediction, ranking = predict(
        model,
        features,
        answers,
    )

    show_result(
        prediction,
        ranking,
        answers,
        len(BRANCH_QUESTIONS[branch]),
    )


if __name__ == "__main__":
    guided_diagnosis()