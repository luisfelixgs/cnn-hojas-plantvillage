# CAPA DE APLICACIÓN (caso de uso 5): preparar lo que la web necesita (el "contrato").
# Python entrega a JavaScript: model.json + group1-shard1of1.bin + clases.json + metricas.json
# y algunas fotos de ejemplo que NO se usaron para entrenar.
import json
import os
import shutil
import numpy as np
import pandas as pd
from PIL import Image
from dominio.hoja import CARPETAS, CLASES


class ExportarWeb:
    def __init__(self, exportador, fuente, almacen):
        self.exportador = exportador
        self.fuente = fuente
        self.almacen = almacen

    def ejecutar(self, ruta_h5, carpeta_modelo, carpeta_ejemplos, metricas, semilla, por_clase=2):
        manifiesto, tam_bytes = self.exportador.exportar(ruta_h5, carpeta_modelo, CLASES, metricas)

        os.makedirs(carpeta_ejemplos, exist_ok=True)
        for f in os.listdir(carpeta_ejemplos):
            os.remove(os.path.join(carpeta_ejemplos, f))
        usados = self.almacen.archivos_usados()
        rng = np.random.default_rng(semilla + 1)
        lista = []
        for i, carpeta in enumerate(CARPETAS):
            libres = [a for a in self.fuente.listar(carpeta) if a not in usados]
            for j, a in enumerate(rng.choice(libres, por_clase, replace=False)):
                nombre = f"ejemplo_{i}_{j}.jpg"
                Image.fromarray(self.fuente.leer(str(a))).save(os.path.join(carpeta_ejemplos, nombre), quality=88)
                lista.append({"archivo": f"ejemplos/{nombre}", "clase": CLASES[i], "origen": str(a)})
        with open(os.path.join(carpeta_ejemplos, "lista.json"), "w", encoding="utf-8") as f:
            json.dump(lista, f, ensure_ascii=False, indent=1)
        return manifiesto, tam_bytes, len(lista)

    def anotar_predicciones(self, carpeta_ejemplos, diagnosticar, tam):
        """Anota en lista.json la respuesta de la red para cada foto de ejemplo, para que la web
        avise cuáles acierta y cuáles no (se reduce igual que al entrenar: BILINEAR)."""
        archivo = os.path.join(carpeta_ejemplos, "lista.json")
        with open(archivo, encoding="utf-8") as f:
            lista = json.load(f)
        for ej in lista:
            img = Image.open(os.path.join(carpeta_ejemplos, os.path.basename(ej["archivo"]))).convert("RGB")
            d = diagnosticar.ejecutar(np.array(img.resize((tam, tam), Image.BILINEAR)))
            ej["prediccion_python"], ej["confianza_python"] = d.clase, round(d.confianza, 4)
        with open(archivo, "w", encoding="utf-8") as f:
            json.dump(lista, f, ensure_ascii=False, indent=1)
        return lista

    def publicar_resultados(self, carpeta_resultados, carpeta_figuras):
        """Copia a la web las figuras y la tabla de conjeturas que produjo Python (pasos 2, 3 y 4)."""
        os.makedirs(carpeta_figuras, exist_ok=True)
        figuras = ["curvas_aprendizaje.png", "matriz_confusion.png", "conjetura1.png", "conjetura2.png",
                   "conjetura3.png", "conjetura4.png", "filtros_conv1.png", "ejemplos_dataset.png"]
        copiadas = []
        for f in figuras:
            origen = os.path.join(carpeta_resultados, f)
            if os.path.exists(origen):
                shutil.copy(origen, os.path.join(carpeta_figuras, f))
                copiadas.append(f)
        csv = os.path.join(carpeta_resultados, "conjeturas.csv")
        if os.path.exists(csv):
            pd.read_csv(csv).to_json(os.path.join(carpeta_figuras, "conjeturas.json"),
                                     orient="records", force_ascii=False, indent=1)
            copiadas.append("conjeturas.json")
        reporte = os.path.join(carpeta_resultados, "reporte_clasificacion.txt")
        if os.path.exists(reporte):
            shutil.copy(reporte, os.path.join(carpeta_figuras, "reporte_clasificacion.txt"))
            copiadas.append("reporte_clasificacion.txt")
        return copiadas
