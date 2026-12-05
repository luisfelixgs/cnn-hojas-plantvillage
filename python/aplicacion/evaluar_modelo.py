# CAPA DE APLICACIÓN (caso de uso 2b): evaluar un modelo ya entrenado, sin volver a entrenarlo.
import os
import numpy as np
from dominio.metricas import matriz_confusion, reporte


class EvaluarModelo:
    def __init__(self, almacen, clasificador, graficos, carpeta_resultados):
        self.almacen = almacen
        self.red = clasificador
        self.graficos = graficos
        self.carpeta = carpeta_resultados

    def ejecutar(self):
        d = self.almacen.cargar_division()
        pred = np.argmax(self.red.predecir(d.X_pru), axis=1)
        cm = matriz_confusion(d.y_pru, pred)
        texto = reporte(cm)
        open(os.path.join(self.carpeta, "reporte_clasificacion.txt"), "w", encoding="utf-8").write(texto)
        self.graficos.matriz_confusion(cm)
        return cm, texto
