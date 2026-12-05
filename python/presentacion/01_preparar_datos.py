# PASO 1: Preparar los datos (3000 fotos de 96x96 de PlantVillage).
# Uso: python 01_preparar_datos.py [ruta a PlantVillage-Dataset/raw/color]
import _rutas  # noqa: F401
import sys
import config
from infraestructura.plantvillage import FuentePlantVillage
from infraestructura.almacen_npz import AlmacenNpz
from infraestructura.graficos import Graficos
from aplicacion.preparar_datos import PrepararDatos

ruta = sys.argv[1] if len(sys.argv) > 1 else config.RUTA_PLANTVILLAGE
caso = PrepararDatos(FuentePlantVillage(ruta),
                     AlmacenNpz(config.DATOS_NPZ, config.INDICE_CSV, config.SEMILLA),
                     Graficos(config.RESULTADOS))
conteo, forma_X, forma_y = caso.ejecutar(config.POR_CLASE, config.TAM, config.SEMILLA)

for carpeta, n in conteo.items():
    print(f"{carpeta:30s} {n:5d} fotos disponibles")
print(f"\nSe eligieron {config.POR_CLASE} por clase -> X{forma_X}, y{forma_y}")
print("Guardado:", config.DATOS_NPZ)
print("Figura:   resultados/ejemplos_dataset.png")
