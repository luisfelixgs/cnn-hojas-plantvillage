# PASO 3: Poner a prueba las 4 conjeturas de la Práctica Calificada 3.
# Uso: python 03_conjeturas.py            (las cuatro)
#      python 03_conjeturas.py C2 C4      (solo algunas)
import _rutas  # noqa: F401
import sys
import config
from infraestructura.almacen_npz import AlmacenNpz
from infraestructura.redes_keras import ClasificadorKeras, crear_cnn, crear_red_mini
from infraestructura.transformaciones import desplazar
from infraestructura.graficos import Graficos
from aplicacion.probar_conjeturas import ProbarConjeturas


class Redes:
    """Fábrica de redes nuevas (sin entrenar) para cada experimento."""
    def cnn(self):
        return ClasificadorKeras(crear_cnn(), config.SEMILLA)

    def mini(self, filtros, k, pooling="max", sesgo=0.0):
        return ClasificadorKeras(crear_red_mini(filtros, k, pooling, sesgo), config.SEMILLA)


caso = ProbarConjeturas(AlmacenNpz(config.DATOS_NPZ, config.INDICE_CSV, config.SEMILLA),
                        Redes(), desplazar, Graficos(config.RESULTADOS), config.RESULTADOS)
if "--solo-graficos" in sys.argv:          # redibuja desde resultados/conjeturas.csv sin entrenar
    R = caso.redibujar()
else:
    R = caso.ejecutar(sys.argv[1:] or ["C1", "C2", "C3", "C4"], config.EPOCAS_MINI, config.EPOCAS_CNN)
print()
print(R.to_string(index=False))
print("\nTabla: resultados/conjeturas.csv   Gráficos: resultados/conjetura1..4.png")
