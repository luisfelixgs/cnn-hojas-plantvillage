# PASO 2: Entrenar la CNN final con Keras (con aumento de datos y EarlyStopping).
import _rutas  # noqa: F401
import os
import config
from infraestructura.almacen_npz import AlmacenNpz
from infraestructura.redes_keras import ClasificadorKeras, crear_cnn
from infraestructura.transformaciones import desplazar
from infraestructura.graficos import Graficos
from aplicacion.entrenar_modelo import EntrenarModelo

caso = EntrenarModelo(AlmacenNpz(config.DATOS_NPZ, config.INDICE_CSV, config.SEMILLA),
                      crear_clasificador=lambda: ClasificadorKeras(crear_cnn(), config.SEMILLA),
                      transformar_prueba=desplazar,
                      graficos=Graficos(config.RESULTADOS),
                      carpeta_resultados=config.RESULTADOS)
metricas = caso.ejecutar(config.EPOCAS, os.path.join(config.MODELOS, "modelo_hojas"))
print("\nMétricas:", metricas)
print("Modelo guardado en modelos/modelo_hojas.keras y modelos/modelo_hojas.h5")
