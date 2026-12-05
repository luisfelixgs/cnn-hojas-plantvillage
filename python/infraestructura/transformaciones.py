# CAPA DE INFRAESTRUCTURA: transformaciones de imágenes con PIL.
import numpy as np
from PIL import Image


def desplazar(X, semilla=7, max_ang=35, max_mov=0.18):
    """Copia de X con cada hoja girada (hasta ±35°) y movida (hasta 18 %) al azar.
    Sirve para medir si la red reconoce la FORMA de la mancha o solo su POSICIÓN."""
    rng = np.random.default_rng(semilla)
    salida = np.empty_like(X)
    t = X.shape[1]
    for i, img in enumerate(X):
        borde = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]]).mean(axis=0)
        pil = Image.fromarray((img * 255).astype("uint8"))
        ang = rng.uniform(-max_ang, max_ang)
        dx, dy = rng.uniform(-max_mov, max_mov, 2) * t
        pil = pil.rotate(ang, resample=Image.BILINEAR, translate=(dx, dy),
                         fillcolor=tuple(int(c * 255) for c in borde))
        salida[i] = np.asarray(pil, dtype="float32") / 255.0
    return salida
