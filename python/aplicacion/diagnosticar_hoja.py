import numpy as np
from dominio.hoja import Diagnostico


class DiagnosticarHoja:
    def __init__(self, clasificador):
        self.red = clasificador

    def ejecutar(self, imagen):
        muestra = np.asarray(imagen, dtype="float32").reshape(1, *imagen.shape) / 255.0
        return Diagnostico(list(map(float, self.red.predecir(muestra)[0])))
