# PASO 4: ¿Qué aprendió la red? Mapas de características y filtros (diapositivas IIA04).
import _rutas  # noqa: F401
import os
import config
from infraestructura.almacen_npz import AlmacenNpz
from infraestructura.redes_keras import ClasificadorKeras
from infraestructura.graficos import Graficos
from aplicacion.analizar_filtros import AnalizarFiltros

red = ClasificadorKeras.cargar(os.path.join(config.MODELOS, "modelo_hojas.keras"))
caso = AnalizarFiltros(AlmacenNpz(config.DATOS_NPZ, config.INDICE_CSV, config.SEMILLA), red, Graficos(config.RESULTADOS))
for nombre, diag in caso.ejecutar().items():
    print(f"Hoja {nombre}: la red dice '{diag.clase}' ({diag.confianza * 100:.1f} %)")
print("Figuras guardadas en resultados/ (mapas_conv1_*.png, mapas_conv2_*.png, filtros_conv1.png)")
