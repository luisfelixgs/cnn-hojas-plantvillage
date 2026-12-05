import os
import json
import h5py
import numpy as np
from dominio.puertos import Exportador


def limpiar_config(obj):
    if isinstance(obj, dict):
        if obj.get("class_name") == "DTypePolicy":
            return obj["config"]["name"]
        if "batch_shape" in obj:
            obj["batchInputShape"] = obj.pop("batch_shape")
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
            model_config = f.attrs.get("model_config")
            if isinstance(model_config, bytes):
                model_config = model_config.decode("utf-8")
            topologia = json.loads(model_config)
            version = f.attrs.get("keras_version", "3")
            version = version.decode() if isinstance(version, bytes) else version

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
        capas = topologia["config"]["layers"]
        if capas and capas[0]["class_name"] == "InputLayer":
            forma = capas.pop(0)["config"].get("batchInputShape")
            capas[0]["config"]["batchInputShape"] = forma

        with open(os.path.join(carpeta_salida, "group1-shard1of1.bin"), "wb") as fb:
            fb.write(binario)
        model_json = {
            "format": "layers-model",
            "generatedBy": "keras v" + str(version),
            "convertedBy": "exportador_tfjs.py (basado en Exp_tfjs.py y Fix_json.py)",
            "modelTopology": {"keras_version": "2.15.0", "backend": "tensorflow", "model_config": topologia},
            "weightsManifest": [{"paths": ["group1-shard1of1.bin"], "weights": manifiesto}],
        }
        with open(os.path.join(carpeta_salida, "model.json"), "w", encoding="utf-8") as fj:
            json.dump(model_json, fj)
        with open(os.path.join(carpeta_salida, "clases.json"), "w", encoding="utf-8") as fc:
            json.dump(clases, fc, ensure_ascii=False)
        if metricas:
            with open(os.path.join(carpeta_salida, "metricas.json"), "w", encoding="utf-8") as fm:
                json.dump(metricas, fm, indent=2)
        return manifiesto, len(binario)
