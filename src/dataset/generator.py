import random
from pathlib import Path

import pandas as pd

from src.dataset.constants import (
    FAILURES,
    FAILURE_SIGNATURES,
    OPTIONAL_PATTERNS,
    SYMPTOMS,
)


BASE_DIR = Path(__file__).resolve().parents[2]
DATA_PATH = BASE_DIR / "data" / "pc_failures.csv"


def validate_configuration() -> None:
    """Comprueba que todas las fallas estén configuradas correctamente."""

    for failure in FAILURES:
        if failure not in FAILURE_SIGNATURES:
            raise ValueError(
                f"No existe una firma para la falla: {failure}"
            )

        if failure not in OPTIONAL_PATTERNS:
            raise ValueError(
                f"No existen síntomas opcionales para: {failure}"
            )

        configured_symptoms = (
            set(FAILURE_SIGNATURES[failure])
            | set(OPTIONAL_PATTERNS[failure])
        )

        invalid = configured_symptoms - set(SYMPTOMS)

        if invalid:
            raise ValueError(
                f"{failure} contiene síntomas inválidos: {sorted(invalid)}"
            )


def generate_case(
    failure: str,
    signature_probability: float = 0.95,
    noise_probability: float = 0.02,
) -> dict:
    """
    Genera un caso sintético.

    signature_probability:
        Probabilidad de que aparezca cada síntoma firma.

    noise_probability:
        Probabilidad de que aparezca un síntoma no relacionado.
    """

    case = {
        symptom: int(random.random() < noise_probability)
        for symptom in SYMPTOMS
    }

    # Agregar síntomas firma.
    for symptom in FAILURE_SIGNATURES[failure]:
        case[symptom] = int(
            random.random() < signature_probability
        )

    # Agregar síntomas secundarios.
    for symptom, probability in OPTIONAL_PATTERNS[failure].items():
        case[symptom] = int(
            random.random() < probability
        )

    case["falla"] = failure

    return case


def generate_dataset(
    number_of_cases: int = 10000,
    random_seed: int = 42,
) -> pd.DataFrame:
    """Genera un dataset aproximadamente balanceado."""

    if number_of_cases <= 0:
        raise ValueError(
            "El número de casos debe ser mayor que cero."
        )

    random.seed(random_seed)

    cases = []

    cases_per_failure = number_of_cases // len(FAILURES)
    remaining_cases = number_of_cases % len(FAILURES)

    for index, failure in enumerate(FAILURES):
        amount = cases_per_failure

        if index < remaining_cases:
            amount += 1

        for _ in range(amount):
            cases.append(generate_case(failure))

    # Mezclar filas para que las fallas no queden agrupadas.
    random.shuffle(cases)

    return pd.DataFrame(cases)


def save_dataset(dataset: pd.DataFrame) -> None:
    """Guarda el dataset en la carpeta data."""

    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_csv(DATA_PATH, index=False)

    print("\nCantidad de registros por falla:")
    print(dataset["falla"].value_counts())

    print(f"\nDataset guardado en: {DATA_PATH}")
    print(f"Cantidad total de registros: {len(dataset)}")
    print(f"Cantidad de síntomas: {len(SYMPTOMS)}")


if __name__ == "__main__":
    validate_configuration()

    dataset = generate_dataset(
        number_of_cases=10000,
        random_seed=42,
    )

    save_dataset(dataset)