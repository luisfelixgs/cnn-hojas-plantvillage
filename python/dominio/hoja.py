from dataclasses import dataclass, field

CARPETAS = [
    "Tomato___healthy",
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Septoria_leaf_spot",
]
CLASES = [
    "Sana",
    "Mancha bacteriana",
    "Tizón temprano",
    "Tizón tardío",
    "Septoriosis",
]
UMBRAL_CONFIANZA = 0.60


@dataclass(frozen=True)
class Diagnostico:
    probabilidades: list

    @property
    def indice(self):
        return max(range(len(self.probabilidades)), key=lambda i: self.probabilidades[i])

    @property
    def clase(self):
        return CLASES[self.indice]

    @property
    def confianza(self):
        return self.probabilidades[self.indice]

    @property
    def esta_sana(self):
        return self.indice == 0

    @property
    def es_confiable(self):
        return self.confianza >= UMBRAL_CONFIANZA


@dataclass
class Division:
    X_ent: object
    X_val: object
    X_pru: object
    y_ent: object
    y_val: object
    y_pru: object
    Y_ent: object = None
    Y_val: object = None
    Y_pru: object = None


@dataclass
class ResultadoExperimento:
    conjetura: str
    experimento: str
    parametros: int
    exactitud_entrenamiento: float
    exactitud_validacion: float
    exactitud_prueba: float
    exactitud_prueba_movida: float
    relu_en_cero: float
    filtros_muertos: float
    segundos: float = 0.0
    extra: dict = field(default_factory=dict)
