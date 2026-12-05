# PASO 5: Exportar el modelo a TensorFlow.js para la página web (como "digitosweb" del profesor).
import _rutas  # noqa: F401
import json
import os
import config
from infraestructura.plantvillage import FuentePlantVillage
from infraestructura.almacen_npz import AlmacenNpz
from infraestructura.exportador_tfjs import ExportadorTfjs
from infraestructura.redes_keras import ClasificadorKeras
from aplicacion.exportar_web import ExportarWeb
from aplicacion.diagnosticar_hoja import DiagnosticarHoja

metricas = json.load(open(os.path.join(config.RESULTADOS, "metricas.json")))
caso = ExportarWeb(ExportadorTfjs(), FuentePlantVillage(config.RUTA_PLANTVILLAGE),
                   AlmacenNpz(config.DATOS_NPZ, config.INDICE_CSV, config.SEMILLA))
manifiesto, tam, n = caso.ejecutar(os.path.join(config.MODELOS, "modelo_hojas.h5"),
                                   config.WEB_MODELO, config.WEB_EJEMPLOS, metricas, config.SEMILLA)
print(f"Modelo exportado en web/modelo: {len(manifiesto)} tensores de pesos, {tam / 1024:.0f} KB")
for w in manifiesto:
    print(f"   {w['name']:16s} {w['shape']}")
print(f"{n} fotos de ejemplo copiadas a web/ejemplos")
red = ClasificadorKeras.cargar(os.path.join(config.MODELOS, "modelo_hojas.keras"))
for i, ej in enumerate(caso.anotar_predicciones(config.WEB_EJEMPLOS, DiagnosticarHoja(red), config.TAM), 1):
    marca = "acierta" if ej["prediccion_python"] == ej["clase"] else "FALLA"
    print(f"   PV-{i:02d} {ej['clase']:18s} -> {ej['prediccion_python']:18s} {ej['confianza_python']:.1%}  {marca}")
copiadas = caso.publicar_resultados(config.RESULTADOS, config.WEB_FIGURAS)
print("Resultados publicados en web/figuras:", ", ".join(copiadas))
