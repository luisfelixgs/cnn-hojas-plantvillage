import numpy as np
from dominio.hoja import CARPETAS, CLASES


class PrepararDatos:
    def __init__(self, fuente, almacen, graficos=None):
        self.fuente = fuente
        self.almacen = almacen
        self.graficos = graficos

    def ejecutar(self, por_clase, tam, semilla):
        rng = np.random.default_rng(semilla)
        indice, conteo = [], {}
        for etiqueta, carpeta in enumerate(CARPETAS):
            archivos = self.fuente.listar(carpeta)
            conteo[carpeta] = len(archivos)
            for a in rng.choice(archivos, size=min(por_clase, len(archivos)), replace=False):
                indice.append({"archivo": str(a), "etiqueta": etiqueta, "clase": CLASES[etiqueta]})

        X = np.zeros((len(indice), tam, tam, 3), dtype=np.uint8)
        for i, fila in enumerate(indice):
            X[i] = self.fuente.leer(fila["archivo"], tam)
        y = np.array([f["etiqueta"] for f in indice])

        self.almacen.guardar(X, y, indice)
        if self.graficos:
            self.graficos.ejemplos(X, y, semilla)
        return conteo, X.shape, y.shape
