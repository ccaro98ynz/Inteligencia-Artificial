RAM_STATES = [
    "RAM saludable",
    "RAM mal colocada o con mal contacto",
    "RAM incompatible o mal configurada",
    "RAM defectuosa",
]
RAM_STATE_DISTRIBUTION = {
    "RAM saludable": 0.35,
    "RAM mal colocada o con mal contacto": 0.30,
    "RAM incompatible o mal configurada": 0.22,
    "RAM defectuosa": 0.13,
}

FEATURES = [
    "pitidos_al_encender",
    "pantalla_azul",
    "reinicios_aleatorios",
    "congelamientos",
    "sin_imagen",
    "ram_detectada_completa",
    "errores_memtest",
    "falla_en_otro_slot",
    "falla_con_otro_modulo",
    "xmp_activado",
    "frecuencia_inestable",
    "modulos_diferentes",
    "contactos_sucios",
    "problema_desaparece_al_reinstalar",
]

# Síntomas característicos de cada estado.
# Estos aparecen casi siempre en los casos generados.
RAM_SIGNATURES = {
    "RAM saludable": [
        "ram_detectada_completa",
    ],

    "RAM mal colocada o con mal contacto": [
        "contactos_sucios",
        "problema_desaparece_al_reinstalar",
    ],

    "RAM incompatible o mal configurada": [
        "frecuencia_inestable",
        "modulos_diferentes",
    ],

    "RAM defectuosa": [
        "errores_memtest",
        "falla_en_otro_slot",
    ],
}

# Síntomas secundarios que pueden aparecer.
OPTIONAL_PATTERNS = {
    "RAM saludable": {
        "pitidos_al_encender": 0.01,
        "pantalla_azul": 0.02,
        "reinicios_aleatorios": 0.02,
        "congelamientos": 0.02,
        "sin_imagen": 0.01,
        "errores_memtest": 0.01,
        "falla_en_otro_slot": 0.01,
        "falla_con_otro_modulo": 0.01,
        "xmp_activado": 0.35,
        "frecuencia_inestable": 0.02,
        "modulos_diferentes": 0.10,
        "contactos_sucios": 0.02,
        "problema_desaparece_al_reinstalar": 0.02,
    },

    "RAM mal colocada o con mal contacto": {
        "pitidos_al_encender": 0.75,
        "pantalla_azul": 0.20,
        "reinicios_aleatorios": 0.35,
        "congelamientos": 0.30,
        "sin_imagen": 0.70,
        "ram_detectada_completa": 0.20,
        "errores_memtest": 0.15,
        "falla_en_otro_slot": 0.15,
        "falla_con_otro_modulo": 0.10,
        "xmp_activado": 0.25,
        "frecuencia_inestable": 0.10,
        "modulos_diferentes": 0.15,
    },

    "RAM incompatible o mal configurada": {
        "pitidos_al_encender": 0.20,
        "pantalla_azul": 0.65,
        "reinicios_aleatorios": 0.80,
        "congelamientos": 0.75,
        "sin_imagen": 0.20,
        "ram_detectada_completa": 0.75,
        "errores_memtest": 0.30,
        "falla_en_otro_slot": 0.15,
        "falla_con_otro_modulo": 0.65,
        "xmp_activado": 0.80,
        "contactos_sucios": 0.05,
        "problema_desaparece_al_reinstalar": 0.10,
    },

    "RAM defectuosa": {
        "pitidos_al_encender": 0.65,
        "pantalla_azul": 0.90,
        "reinicios_aleatorios": 0.85,
        "congelamientos": 0.85,
        "sin_imagen": 0.45,
        "ram_detectada_completa": 0.35,
        "falla_con_otro_modulo": 0.15,
        "xmp_activado": 0.20,
        "frecuencia_inestable": 0.35,
        "modulos_diferentes": 0.15,
        "contactos_sucios": 0.10,
        "problema_desaparece_al_reinstalar": 0.05,
    },
}

# Probabilidad de que aparezcan los síntomas firma.
SIGNATURE_PROBABILITY = {
    "RAM saludable": 0.98,
    "RAM mal colocada o con mal contacto": 0.92,
    "RAM incompatible o mal configurada": 0.90,
    "RAM defectuosa": 0.95,
}

# Probabilidad pequeña de introducir ruido en síntomas no definidos.
NOISE_PROBABILITY = 0.01