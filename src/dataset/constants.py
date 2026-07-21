FAILURES = [
    "Fuente dañada",
    "RAM defectuosa",
    "Disco duro dañado",
    "Sobrecalentamiento",
    "GPU defectuosa",
    "BIOS corrupta",
    "CMOS agotada",
    "Ventilador dañado",
    "CPU defectuoso",
    "Sistema operativo corrupto",
]

SYMPTOMS = [
    "no_enciende",
    "sin_imagen",
    "pitidos",
    "reinicios",
    "pantalla_azul",
    "temperatura_alta",
    "ventiladores_no_giran",
    "ruido_disco",
    "bios_abre",
    "artefactos_graficos",
    "apagados_repentinos",
    "windows_arranca",
    "usb_funciona",
    "leds_prenden",
    "beeps_continuos",
    "hora_incorrecta",
    "se_congela",
    "error_boot",
]

# Síntomas característicos de cada falla.
# Aparecen en aproximadamente el 95 % de sus casos.
FAILURE_SIGNATURES = {
    "Fuente dañada": [
        "no_enciende",
        "sin_imagen",
        "ventiladores_no_giran",
    ],

    "RAM defectuosa": [
        "pitidos",
        "beeps_continuos",
        "pantalla_azul",
    ],

    "Disco duro dañado": [
        "ruido_disco",
        "error_boot",
        "bios_abre",
    ],

    "Sobrecalentamiento": [
        "temperatura_alta",
        "apagados_repentinos",
        "reinicios",
    ],

    "GPU defectuosa": [
        "sin_imagen",
        "artefactos_graficos",
    ],

    "BIOS corrupta": [
        "sin_imagen",
        "pitidos",
        "error_boot",
    ],

    "CMOS agotada": [
        "hora_incorrecta",
        "bios_abre",
        "windows_arranca",
    ],

    "Ventilador dañado": [
        "ventiladores_no_giran",
        "temperatura_alta",
        "apagados_repentinos",
    ],

    "CPU defectuoso": [
        "no_enciende",
        "sin_imagen",
        "se_congela",
    ],

    "Sistema operativo corrupto": [
        "bios_abre",
        "error_boot",
        "pantalla_azul",
    ],
}

# Síntomas secundarios que pueden presentarse.
OPTIONAL_PATTERNS = {
    "Fuente dañada": {
        "apagados_repentinos": 0.70,
        "reinicios": 0.25,
        "leds_prenden": 0.10,
        "bios_abre": 0.05,
        "windows_arranca": 0.03,
        "usb_funciona": 0.08,
    },

    "RAM defectuosa": {
        "reinicios": 0.75,
        "se_congela": 0.70,
        "sin_imagen": 0.45,
        "bios_abre": 0.65,
        "windows_arranca": 0.50,
        "leds_prenden": 0.90,
    },

    "Disco duro dañado": {
        "windows_arranca": 0.10,
        "reinicios": 0.50,
        "pantalla_azul": 0.40,
        "se_congela": 0.55,
        "usb_funciona": 0.90,
        "leds_prenden": 0.95,
    },

    "Sobrecalentamiento": {
        "se_congela": 0.75,
        "pantalla_azul": 0.30,
        "bios_abre": 0.90,
        "windows_arranca": 0.70,
        "leds_prenden": 0.95,
        "ventiladores_no_giran": 0.15,
    },

    "GPU defectuosa": {
        "pantalla_azul": 0.55,
        "reinicios": 0.40,
        "se_congela": 0.60,
        "temperatura_alta": 0.30,
        "bios_abre": 0.70,
        "windows_arranca": 0.45,
    },

    "BIOS corrupta": {
        "bios_abre": 0.03,
        "windows_arranca": 0.03,
        "beeps_continuos": 0.65,
        "leds_prenden": 0.90,
        "usb_funciona": 0.20,
        "no_enciende": 0.25,
    },

    "CMOS agotada": {
        "reinicios": 0.12,
        "error_boot": 0.20,
        "leds_prenden": 0.95,
        "usb_funciona": 0.95,
        "pitidos": 0.05,
        "pantalla_azul": 0.03,
    },

    "Ventilador dañado": {
        "reinicios": 0.65,
        "se_congela": 0.55,
        "bios_abre": 0.90,
        "windows_arranca": 0.65,
        "leds_prenden": 0.95,
        "pantalla_azul": 0.20,
    },

    "CPU defectuoso": {
        "temperatura_alta": 0.70,
        "reinicios": 0.65,
        "apagados_repentinos": 0.65,
        "pitidos": 0.35,
        "bios_abre": 0.20,
        "windows_arranca": 0.10,
    },

    "Sistema operativo corrupto": {
        "reinicios": 0.75,
        "se_congela": 0.70,
        "windows_arranca": 0.05,
        "usb_funciona": 0.95,
        "leds_prenden": 0.95,
        "pitidos": 0.02,
    },
}