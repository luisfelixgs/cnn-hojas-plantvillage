# CAPA DE INFRAESTRUCTURA: exportar el modelo a TensorFlow.js.
# Une los dos scripts que el profesor usó en "digitosweb":
#   Exp_tfjs.py  -> lee el .h5 y escribe model.json + group1-shard1of1.bin
#   Fix_json.py  -> adapta el JSON de Keras 3 al formato que entiende TensorFlow.js
import os
import json
import h5py
import numpy as np
from dominio.puertos import Exportador


def limpiar_config(obj):
    """Fix_json.py del profesor (más dos claves nuevas de Keras 3)."""
    if isinstance(obj, dict):
        # 1. Convertir DTypePolicy a string simple
        if obj.get("class_name") == "DTypePolicy":
            return obj["config"]["name"]
        # 2. Cambiar batch_shape por batchInputShape
        if "batch_shape" in obj:
            obj["batchInputShape"] = obj.pop("batch_shape")
        # 3. Eliminar claves exclusivas de Keras 3
        for clave in ("module", "registered_name", "build_input_shape", "build_config", "compile_config"):
            obj.pop(clave, None)
        return {k: limpiar_config(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [limpiar_config(i) for i in obj]
    return obj


class ExportadorTfjs(Exportador):
    def exportar(self, ruta_h5, carpeta_salida, clases, metricas=None):
        os.makedirs(carpeta_salida, exist_ok=True)
        with h5py.File(ruta_h5, "r") as f:
            # 1. Extraer la arquitectura JSON del modelo
            model_config = f.attrs.get("model_config")
            if isinstance(model_config, bytes):
                model_config = model_config.decode("utf-8")
            topologia = json.loads(model_config)
            version = f.attrs.get("keras_version", "3")
            version = version.decode() if isinstance(version, bytes) else version

            # 2. Extraer todos los pesos numéricos y sus metadatos (capa/kernel, capa/bias)
            manifiesto, binario = [], bytearray()

            def visitar_pesos(nombre, obj):
                if isinstance(obj, h5py.Dataset):
                    partes = nombre.split("/")
                    limpio = partes[0] + "/" + partes[-1].split(":")[0]
                    arr = np.array(obj, dtype=np.float32)
                    manifiesto.append({"name": limpio, "shape": list(arr.shape), "dtype": "float32"})
                    binario.extend(arr.tobytes())

            f["model_weights"].visititems(visitar_pesos)

        topologia = limpiar_config(topologia)
        # TF.js no usa un InputLayer separado: su forma pasa a la primera capa
        capas = topologia["config"]["layers"]
        if capas and capas[0]["class_name"] == "InputLayer":
            forma = capas.pop(0)["config"].get("batchInputShape")
            capas[0]["config"]["batchInputShape"] = forma

        # 3. Guardar el archivo binario de pesos
        with open(os.path.join(carpeta_salida, "group1-shard1of1.bin"), "wb") as fb:
            fb.write(binario)
        # 4. Construir y guardar el model.json de TensorFlow.js
        model_json = {
            "format": "layers-model",
            "generatedBy": "keras v" + str(version),
            "convertedBy": "exportador_tfjs.py (basado en Exp_tfjs.py y Fix_json.py)",
            "modelTopology": {"keras_version": "2.15.0", "backend": "tensorflow", "model_config": topologia},
            "weightsManifest": [{"paths": ["group1-shard1of1.bin"], "weights": manifiesto}],
        }
        with open(os.path.join(carpeta_salida, "model.json"), "w", encoding="utf-8") as fj:
            json.dump(model_json, fj)
        # 5. Contrato con la web: nombres de las clases y métricas
        with open(os.path.join(carpeta_salida, "clases.json"), "w", encoding="utf-8") as fc:
            json.dump(clases, fc, ensure_ascii=False)
        if metricas:
            with open(os.path.join(carpeta_salida, "metricas.json"), "w", encoding="utf-8") as fm:
                json.dump(metricas, fm, indent=2)
        return manifiesto, len(binario)
