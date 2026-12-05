# PASO 2b (opcional): evaluar el modelo guardado con los datos de prueba, sin reentrenar.
import _rutas  # noqa: F401
import os
import config
from infraestructura.almacen_npz import AlmacenNpz
from infraestructura.redes_keras import ClasificadorKeras
from infraestructura.graficos import Graficos
from aplicacion.evaluar_modelo import EvaluarModelo

red = ClasificadorKeras.cargar(os.path.join(config.MODELOS, "modelo_hojas.keras"))
cm, texto = EvaluarModelo(AlmacenNpz(config.DATOS_NPZ, config.INDICE_CSV, config.SEMILLA), red,
                          Graficos(config.RESULTADOS), config.RESULTADOS).ejecutar()
print("Matriz de confusión (filas = clase real, columnas = clase predicha):")
print(cm)
print()
print(texto)
