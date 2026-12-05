# CAPA DE DOMINIO: las ideas del problema, sin Keras, sin archivos, sin pantallas.
# Aquí solo vive "qué es" una hoja, sus clases y un diagnóstico.
from dataclasses import dataclass, field

# Carpetas originales de PlantVillage que usamos (5 clases de tomate)
CARPETAS = [
    "Tomato___healthy",
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Septoria_leaf_spot",
]
# Nombres en español (mismo orden que CARPETAS); la posición es la etiqueta 0..4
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
    """Respuesta de la red para una foto: la clase ganadora y las 5 probabilidades (softmax)."""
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
    """Datos ya divididos: 70 % entrenamiento, 15 % validación y 15 % prueba."""
    X_ent: object
    X_val: object
    X_pru: object
    y_ent: object
    y_val: object
    y_pru: object
    Y_ent: object = None   # versiones One-Hot
    Y_val: object = None
    Y_pru: object = None


@dataclass
class ResultadoExperimento:
    """Una fila de la tabla de conjeturas."""
    conjetura: str
    experimento: str
    parametros: int
    exactitud_entrenamiento: float
    exactitud_validacion: float
    exactitud_prueba: float
    exactitud_prueba_movida: float
    relu_en_cero: float          # % de activaciones de la 1.ª convolución que valen 0
    filtros_muertos: float       # % de filtros que nunca se activan
    segundos: float = 0.0
    extra: dict = field(default_factory=dict)
