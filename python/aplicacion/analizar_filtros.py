import numpy as np
from dominio.hoja import Diagnostico


class AnalizarFiltros:
    def __init__(self, almacen, clasificador, graficos):
        self.almacen = almacen
        self.red = clasificador
        self.graficos = graficos

    def ejecutar(self):
        d = self.almacen.cargar_division()
        ejemplos = {"sana": d.X_pru[np.where(d.y_pru == 0)[0][0]],
                    "enferma": d.X_pru[np.where(d.y_pru == 4)[0][0]]}
        for capa in ("conv1", "conv2"):
            for nombre, img in ejemplos.items():
                A = self.red.activaciones(capa, img[None])[0]
                self.graficos.mapas(img, A, f"Mapas de características de {capa} – hoja {nombre}",
                                    f"mapas_{capa}_{nombre}.png")
        self.graficos.filtros(self.red.pesos("conv1")[0], "filtros_conv1.png")
        return {n: Diagnostico(list(map(float, self.red.predecir(img[None])[0]))) for n, img in ejemplos.items()}
