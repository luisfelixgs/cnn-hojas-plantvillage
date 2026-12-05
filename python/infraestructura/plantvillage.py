# CAPA DE INFRAESTRUCTURA: lectura de las fotos de PlantVillage con PIL.
import os
import numpy as np
from PIL import Image
from dominio.puertos import FuenteImagenes


class FuentePlantVillage(FuenteImagenes):
    def __init__(self, ruta):
        if not os.path.isdir(ruta):
            raise FileNotFoundError(f"No se encontró la carpeta de PlantVillage: {ruta}\n"
                                    "Revisa el README (sección 'Descargar el dataset').")
        self.ruta = ruta

    def listar(self, carpeta):
        return sorted(f"{carpeta}/{f}" for f in os.listdir(os.path.join(self.ruta, carpeta))
                      if f.lower().endswith((".jpg", ".jpeg", ".png")))

    def leer(self, archivo, tam=None):
        img = Image.open(os.path.join(self.ruta, archivo)).convert("RGB")
        if tam:
            img = img.resize((tam, tam), Image.BILINEAR)
        return np.array(img)          # (alto, ancho, 3) con valores 0..255
