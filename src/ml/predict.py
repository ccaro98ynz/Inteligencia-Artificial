import math
from typing import Optional

from src.dataset.constants import (
    FAILURES,
    FAILURE_SIGNATURES,
    OPTIONAL_PATTERNS,
    SYMPTOMS,
)


SIGNATURE_PROBABILITY = 0.95
NOISE_PROBABILITY = 0.02

MIN_QUESTIONS = 4
MAX_QUESTIONS = 10
CONFIDENCE_THRESHOLD = 0.85


QUESTION_LABELS = {
    "no_enciende": "¿La computadora no enciende?",
    "sin_imagen": "¿La computadora enciende, pero no muestra imagen?",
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


# Pares de respuestas que no pueden ser afirmativas al mismo tiempo.
CONTRADICTIONS = {
    frozenset(("no_enciende", "windows_arranca")):
        "La computadora no puede estar sin encender y arrancar Windows.",

    frozenset(("no_enciende", "bios_abre")):
        "No es posible entrar a la BIOS si la computadora no enciende.",

    frozenset(("no_enciende", "artefactos_graficos")):
        "No pueden aparecer artefactos gráficos si la computadora no enciende.",
}


def symptom_probability(failure: str, symptom: str) -> float:
    """
    Devuelve P(síntoma presente | falla).
    """

    if symptom in FAILURE_SIGNATURES[failure]:
        return SIGNATURE_PROBABILITY

    if symptom in OPTIONAL_PATTERNS[failure]:
        return OPTIONAL_PATTERNS[failure][symptom]

    return NOISE_PROBABILITY


def normalize(probabilities: dict[str, float]) -> dict[str, float]:
    total = sum(probabilities.values())

    if total == 0:
        uniform_probability = 1 / len(probabilities)

        return {
            failure: uniform_probability
            for failure in probabilities
        }

    return {
        failure: value / total
        for failure, value in probabilities.items()
    }


def calculate_probabilities(
    answers: dict[str, int],
) -> dict[str, float]:
    """
    Calcula la probabilidad posterior de cada falla utilizando
    solamente las preguntas que ya fueron contestadas.
    """

    log_probabilities = {}

    prior = 1 / len(FAILURES)

    for failure in FAILURES:
        log_probability = math.log(prior)

        for symptom, answer in answers.items():
            probability = symptom_probability(
                failure,
                symptom,
            )

            # Evita log(0).
            probability = min(
                max(probability, 0.001),
                0.999,
            )

            if answer == 1:
                log_probability += math.log(probability)
            else:
                log_probability += math.log(
                    1 - probability
                )

        log_probabilities[failure] = log_probability

    # Se resta el valor máximo para evitar desbordamiento.
    maximum = max(log_probabilities.values())

    probabilities = {
        failure: math.exp(value - maximum)
        for failure, value in log_probabilities.items()
    }

    return normalize(probabilities)


def entropy(probabilities: dict[str, float]) -> float:
    """
    Mide la incertidumbre del diagnóstico.
    """

    result = 0.0

    for probability in probabilities.values():
        if probability > 0:
            result -= probability * math.log2(probability)

    return result


def expected_entropy(
    symptom: str,
    current_probabilities: dict[str, float],
) -> float:
    """
    Calcula cuánta incertidumbre quedaría después de preguntar
    por un síntoma.
    """

    probability_yes = sum(
        current_probabilities[failure]
        * symptom_probability(failure, symptom)
        for failure in FAILURES
    )

    probability_no = 1 - probability_yes

    yes_distribution = {}
    no_distribution = {}

    for failure in FAILURES:
        symptom_chance = symptom_probability(
            failure,
            symptom,
        )

        yes_distribution[failure] = (
            current_probabilities[failure]
            * symptom_chance
        )

        no_distribution[failure] = (
            current_probabilities[failure]
            * (1 - symptom_chance)
        )

    yes_distribution = normalize(yes_distribution)
    no_distribution = normalize(no_distribution)

    return (
        probability_yes * entropy(yes_distribution)
        + probability_no * entropy(no_distribution)
    )


def choose_next_question(
    answers: dict[str, int],
    probabilities: dict[str, float],
) -> Optional[str]:
    """
    Elige la pregunta que más reduce la incertidumbre.
    """

    unanswered = [
        symptom
        for symptom in SYMPTOMS
        if symptom not in answers
    ]

    if not unanswered:
        return None

    current_entropy = entropy(probabilities)

    information_gains = {}

    for symptom in unanswered:
        remaining_entropy = expected_entropy(
            symptom,
            probabilities,
        )

        information_gains[symptom] = (
            current_entropy - remaining_entropy
        )

    return max(
        information_gains,
        key=information_gains.get,
    )


def find_contradiction(
    answers: dict[str, int],
    new_symptom: str,
    new_answer: int,
) -> Optional[str]:
    """
    Comprueba si una nueva respuesta contradice una anterior.
    """

    if new_answer == 0:
        return None

    for pair, message in CONTRADICTIONS.items():
        if new_symptom not in pair:
            continue

        other_symptoms = pair - {new_symptom}

        for other_symptom in other_symptoms:
            if answers.get(other_symptom) == 1:
                return message

    return None


def ask_question(
    symptom: str,
    answers: dict[str, int],
) -> int:
    question = QUESTION_LABELS.get(
        symptom,
        symptom.replace("_", " ").capitalize(),
    )

    while True:
        response = input(
            f"\n{question} [s/n]: "
        ).strip().lower()

        if response in {"s", "si", "sí", "1"}:
            answer = 1
        elif response in {"n", "no", "0"}:
            answer = 0
        else:
            print("Respuesta inválida. Escribe s o n.")
            continue

        contradiction = find_contradiction(
            answers,
            symptom,
            answer,
        )

        if contradiction:
            print(f"\n⚠ Respuesta contradictoria: {contradiction}")
            print("Revisa la respuesta e intenta nuevamente.")
            continue

        return answer


def get_ranking(
    probabilities: dict[str, float],
) -> list[tuple[str, float]]:
    return sorted(
        probabilities.items(),
        key=lambda item: item[1],
        reverse=True,
    )


def get_explanation(
    predicted_failure: str,
    answers: dict[str, int],
) -> list[tuple[str, float]]:
    """
    Encuentra los síntomas afirmativos que más apoyan el
    diagnóstico principal.
    """

    evidence = []

    other_failures = [
        failure
        for failure in FAILURES
        if failure != predicted_failure
    ]

    for symptom, answer in answers.items():
        if answer != 1:
            continue

        predicted_probability = symptom_probability(
            predicted_failure,
            symptom,
        )

        average_other_probability = sum(
            symptom_probability(failure, symptom)
            for failure in other_failures
        ) / len(other_failures)

        evidence_strength = (
            predicted_probability
            / max(average_other_probability, 0.01)
        )

        evidence.append(
            (symptom, evidence_strength)
        )

    evidence.sort(
        key=lambda item: item[1],
        reverse=True,
    )

    return evidence[:4]


def display_result(
    probabilities: dict[str, float],
    answers: dict[str, int],
) -> None:
    ranking = get_ranking(probabilities)

    predicted_failure, confidence = ranking[0]

    print("\n" + "=" * 65)
    print("RESULTADO DEL DIAGNÓSTICO")
    print("=" * 65)

    print(f"\nFalla más probable: {predicted_failure}")
    print(f"Confianza: {confidence * 100:.2f}%")
    print(f"Preguntas realizadas: {len(answers)}")

    if confidence < CONFIDENCE_THRESHOLD:
        print(
            "\n⚠ El diagnóstico no alcanzó una confianza alta."
        )
        print(
            "Los síntomas pueden coincidir con varias fallas."
        )

    evidence = get_explanation(
        predicted_failure,
        answers,
    )

    if evidence:
        print("\nEvidencia principal:")

        for symptom, _ in evidence:
            label = QUESTION_LABELS.get(
                symptom,
                symptom.replace("_", " "),
            )

            clean_label = (
                label.replace("¿", "")
                .replace("?", "")
            )

            print(f"- {clean_label}")

    print("\nOtras posibilidades:")

    for failure, probability in ranking[1:4]:
        print(
            f"- {failure}: {probability * 100:.2f}%"
        )

    print(
        "\nAviso: el diagnóstico es orientativo y no sustituye "
        "una revisión técnica profesional."
    )


def adaptive_diagnosis() -> None:
    answers: dict[str, int] = {}

    probabilities = {
        failure: 1 / len(FAILURES)
        for failure in FAILURES
    }

    print("\n" + "=" * 65)
    print("PC DOCTOR AI — DIAGNÓSTICO ADAPTATIVO")
    print("=" * 65)

    print(
        "\nEl sistema elegirá automáticamente las preguntas "
        "más útiles."
    )

    print(
        f"Realizará entre {MIN_QUESTIONS} y "
        f"{MAX_QUESTIONS} preguntas."
    )

    while len(answers) < MAX_QUESTIONS:
        ranking = get_ranking(probabilities)
        best_failure, best_confidence = ranking[0]

        if (
            len(answers) >= MIN_QUESTIONS
            and best_confidence >= CONFIDENCE_THRESHOLD
        ):
            print(
                "\nSe alcanzó suficiente confianza para emitir "
                "un diagnóstico."
            )
            break

        next_symptom = choose_next_question(
            answers,
            probabilities,
        )

        if next_symptom is None:
            break

        answer = ask_question(
            next_symptom,
            answers,
        )

        answers[next_symptom] = answer

        probabilities = calculate_probabilities(
            answers
        )

        current_ranking = get_ranking(probabilities)

        print(
            f"Progreso: {len(answers)}/{MAX_QUESTIONS} preguntas"
        )

        print(
            "Diagnóstico provisional: "
            f"{current_ranking[0][0]} "
            f"({current_ranking[0][1] * 100:.2f}%)"
        )

    display_result(
        probabilities,
        answers,
    )


if __name__ == "__main__":
    adaptive_diagnosis()