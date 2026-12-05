# CAPA DE APLICACIÓN (caso de uso 6): diagnosticar una hoja nueva.
import numpy as np
from dominio.hoja import Diagnostico


class DiagnosticarHoja:
    def __init__(self, clasificador):
        self.red = clasificador

    def ejecutar(self, imagen):
        """imagen: arreglo (96, 96, 3) con valores 0..255. Devuelve un Diagnostico."""
        muestra = np.asarray(imagen, dtype="float32").reshape(1, *imagen.shape) / 255.0
        return Diagnostico(list(map(float, self.red.predecir(muestra)[0])))
