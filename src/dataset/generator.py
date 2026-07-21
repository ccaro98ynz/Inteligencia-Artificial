import random
from pathlib import Path

import pandas as pd

from src.dataset.constants import (
    FEATURES,
    NOISE_PROBABILITY,
    OPTIONAL_PATTERNS,
    RAM_SIGNATURES,
    RAM_STATE_DISTRIBUTION,
    RAM_STATES,
    SIGNATURE_PROBABILITY,
)


BASE_DIR = Path(__file__).resolve().parents[2]
DATASET_PATH = BASE_DIR / "data" / "ram_samples.csv"


def validate_configuration() -> None:
    """Valida que la configuración del dataset sea coherente."""

    if set(RAM_STATES) != set(RAM_STATE_DISTRIBUTION):
        raise ValueError(
            "RAM_STATE_DISTRIBUTION debe contener exactamente "
            "los mismos estados que RAM_STATES."
        )

    total_probability = sum(RAM_STATE_DISTRIBUTION.values())

    if abs(total_probability - 1.0) > 0.0001:
        raise ValueError(
            "Las probabilidades de RAM_STATE_DISTRIBUTION "
            f"deben sumar 1.0. Actualmente suman {total_probability}."
        )

    for state in RAM_STATES:
        if state not in RAM_SIGNATURES:
            raise ValueError(
                f"No existe una firma definida para: {state}"
            )

        if state not in OPTIONAL_PATTERNS:
            raise ValueError(
                f"No existen patrones opcionales para: {state}"
            )

        configured_features = (
            set(RAM_SIGNATURES[state])
            | set(OPTIONAL_PATTERNS[state])
        )

        invalid_features = configured_features - set(FEATURES)

        if invalid_features:
            raise ValueError(
                f"{state} contiene variables inválidas: "
                f"{sorted(invalid_features)}"
            )


def generate_case(state: str) -> dict:
    """Genera una muestra sintética para un estado de RAM."""

    case = {
        feature: int(random.random() < NOISE_PROBABILITY)
        for feature in FEATURES
    }

    signature_probability = SIGNATURE_PROBABILITY[state]

    for feature in RAM_SIGNATURES[state]:
        case[feature] = int(
            random.random() < signature_probability
        )

    for feature, probability in OPTIONAL_PATTERNS[state].items():
        case[feature] = int(
            random.random() < probability
        )

    case["estado_ram"] = state

    return case


def calculate_state_amounts(
    number_of_cases: int,
) -> dict[str, int]:
    """
    Calcula cuántas muestras generar por estado según
    la distribución configurada.
    """

    amounts = {
        state: int(
            number_of_cases
            * RAM_STATE_DISTRIBUTION[state]
        )
        for state in RAM_STATES
    }

    generated_total = sum(amounts.values())
    remaining = number_of_cases - generated_total

    # Corrige diferencias producidas por redondeo.
    ordered_states = sorted(
        RAM_STATES,
        key=lambda state: RAM_STATE_DISTRIBUTION[state],
        reverse=True,
    )

    for index in range(remaining):
        selected_state = ordered_states[
            index % len(ordered_states)
        ]

        amounts[selected_state] += 1

    return amounts


def generate_dataset(
    number_of_cases: int = 20000,
    random_seed: int = 42,
) -> pd.DataFrame:
    """Genera un dataset con una distribución no balanceada."""

    if number_of_cases <= 0:
        raise ValueError(
            "El número de muestras debe ser mayor que cero."
        )

    random.seed(random_seed)

    state_amounts = calculate_state_amounts(
        number_of_cases
    )

    cases = []

    for state, amount in state_amounts.items():
        for _ in range(amount):
            cases.append(
                generate_case(state)
            )

    random.shuffle(cases)

    return pd.DataFrame(cases)


def save_dataset(dataset: pd.DataFrame) -> None:
    """Guarda el dataset generado."""

    DATASET_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    dataset.to_csv(
        DATASET_PATH,
        index=False,
    )

    print("\nDistribución del dataset:")
    print(
        dataset["estado_ram"]
        .value_counts()
    )

    print("\nDistribución porcentual:")
    print(
        dataset["estado_ram"]
        .value_counts(normalize=True)
        .mul(100)
        .round(2)
        .astype(str)
        + "%"
    )

    print(f"\nDataset guardado en: {DATASET_PATH}")
    print(f"Cantidad total: {len(dataset)}")
    print(f"Cantidad de variables: {len(FEATURES)}")


if __name__ == "__main__":
    validate_configuration()

    dataset = generate_dataset(
        number_of_cases=20000,
        random_seed=42,
    )

    save_dataset(dataset)