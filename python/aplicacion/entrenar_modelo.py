# CAPA DE APLICACIÓN (caso de uso 2): entrenar y evaluar la CNN final.
import json
import os
import numpy as np
import pandas as pd
from dominio.metricas import matriz_confusion, reporte


class EntrenarModelo:
    def __init__(self, almacen, crear_clasificador, transformar_prueba, graficos, carpeta_resultados):
        self.almacen = almacen
        self.crear_clasificador = crear_clasificador   # función que devuelve un Clasificador nuevo
        self.transformar_prueba = transformar_prueba   # gira y mueve las hojas de prueba
        self.graficos = graficos
        self.carpeta = carpeta_resultados

    def ejecutar(self, epocas, ruta_modelo):
        d = self.almacen.cargar_division()
        print(f"Entrenamiento {d.X_ent.shape}  Validación {d.X_val.shape}  Prueba {d.X_pru.shape}")
        red = self.crear_clasificador()
        red.resumen()
        print("Entrenando el modelo ...")
        historial = red.entrenar(d, epocas, con_aumento=True, parar_temprano=True)
        print("Modelo entrenado.")

        # Evaluación con datos que la red nunca vio (normales y girados/movidos)
        perdida, exactitud = red.evaluar(d.X_pru, d.Y_pru)
        perdida_mov, exactitud_mov = red.evaluar(self.transformar_prueba(d.X_pru), d.Y_pru)
        print(f"Prueba:               pérdida {perdida:.4f}  exactitud {exactitud:.4f}")
        print(f"Prueba girada/movida: pérdida {perdida_mov:.4f}  exactitud {exactitud_mov:.4f}")

        red.guardar(ruta_modelo)

        pred = np.argmax(red.predecir(d.X_pru), axis=1)
        cm = matriz_confusion(d.y_pru, pred)
        texto = reporte(cm)
        print(texto)

        pd.DataFrame(historial, index=pd.RangeIndex(1, len(historial["loss"]) + 1, name="epoca")) \
            .to_csv(os.path.join(self.carpeta, "historial.csv"))
        open(os.path.join(self.carpeta, "reporte_clasificacion.txt"), "w", encoding="utf-8").write(texto)
        self.graficos.curvas(historial)
        self.graficos.matriz_confusion(cm)

        metricas = {"epocas": len(historial["loss"]), "mejor_epoca": int(np.argmin(historial["val_loss"]) + 1),
                    "parametros": red.numero_parametros(),
                    "perdida_prueba": perdida, "exactitud_prueba": exactitud,
                    "perdida_prueba_movida": perdida_mov, "exactitud_prueba_movida": exactitud_mov}
        json.dump(metricas, open(os.path.join(self.carpeta, "metricas.json"), "w"), indent=2)
        return metricas
