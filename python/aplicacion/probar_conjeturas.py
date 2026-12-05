import os
import time
from dataclasses import asdict
import pandas as pd
from dominio.hoja import ResultadoExperimento


class ProbarConjeturas:
    def __init__(self, almacen, redes, transformar_prueba, graficos, carpeta_resultados):
        self.almacen = almacen
        self.redes = redes
        self.transformar_prueba = transformar_prueba
        self.graficos = graficos
        self.carpeta = carpeta_resultados

    def _medir(self, conjetura, nombre, red, d, X_mov, epocas, con_aumento=False):
        t0 = time.time()
        h = red.entrenar(d, epocas, con_aumento=con_aumento)
        _, acc = red.evaluar(d.X_pru, d.Y_pru)
        _, acc_mov = red.evaluar(X_mov, d.Y_pru)
        A = red.activaciones("conv1", d.X_pru)
        ceros = float((A <= 0).mean() * 100)
        muertos = float(((A.reshape(-1, A.shape[-1]) > 0).sum(axis=0) == 0).mean() * 100)
        r = ResultadoExperimento(conjetura, nombre, red.numero_parametros(),
                                 h["accuracy"][-1], h["val_accuracy"][-1], acc, acc_mov,
                                 ceros, muertos, round(time.time() - t0, 1))
        print(f"[{conjetura}] {nombre:38s} prueba={acc:.3f}  movida={acc_mov:.3f}  "
              f"ReLU=0: {ceros:5.1f}%  filtros muertos: {muertos:5.1f}%  ({r.segundos} s)")
        return r

    def ejecutar(self, cuales, epocas_mini, epocas_cnn):
        d = self.almacen.cargar_division()
        X_mov = self.transformar_prueba(d.X_pru)
        res = []
        if "C1" in cuales:
            res.append(self._medir("C1", "CNN sin aumento de datos", self.redes.cnn(), d, X_mov, epocas_cnn, False))
            res.append(self._medir("C1", "CNN con aumento de datos", self.redes.cnn(), d, X_mov, epocas_cnn, True))
        if "C2" in cuales:
            for k in (2, 3):
                for f in (1, 8, 32):
                    res.append(self._medir("C2", f"Mini: {f} filtro(s) de {k}x{k}", self.redes.mini(f, k), d, X_mov, epocas_mini))
        if "C3" in cuales:
            res.append(self._medir("C3", "Mini 8x3x3 + MaxPool 2x2 + Flatten", self.redes.mini(8, 3, "max"), d, X_mov, epocas_mini))
            res.append(self._medir("C3", "Mini 8x3x3 + GlobalMaxPooling", self.redes.mini(8, 3, "global"), d, X_mov, epocas_mini))
        if "C4" in cuales:
            for b in (0.0, -0.5, -3.0):
                res.append(self._medir("C4", f"Mini 8x3x3, sesgo inicial b1 = {b}", self.redes.mini(8, 3, "max", b), d, X_mov, epocas_mini))

        R = pd.DataFrame([asdict(r) for r in res]).drop(columns="extra")
        archivo = os.path.join(self.carpeta, "conjeturas.csv")
        if os.path.exists(archivo):
            previo = pd.read_csv(archivo)
            R = pd.concat([previo[~previo["conjetura"].isin(cuales)], R]).sort_values("conjetura", kind="stable")
        R.to_csv(archivo, index=False, float_format="%.4f")
        self._graficar(R)
        return R

    def redibujar(self):
        R = pd.read_csv(os.path.join(self.carpeta, "conjeturas.csv"))
        self._graficar(R)
        return R

    def _graficar(self, R):
        R = R.assign(relu_en_cero_frac=R["relu_en_cero"] / 100)
        g = lambda c: R[R["conjetura"] == c].to_dict("records")
        self.graficos.barras(g("C1"), ["exactitud_prueba", "exactitud_prueba_movida"], ["Prueba normal", "Prueba girada/movida"],
                             "C1: efecto del aumento de datos", "conjetura1.png")
        self.graficos.barras(g("C2"), ["exactitud_entrenamiento", "exactitud_prueba"], ["Entrenamiento", "Prueba"],
                             "C2: cantidad y tamaño de filtros", "conjetura2.png")
        self.graficos.barras(g("C3"), ["exactitud_prueba", "exactitud_prueba_movida"], ["Prueba normal", "Prueba girada/movida"],
                             "C3: max pooling 2x2 vs. pooling global", "conjetura3.png")
        self.graficos.barras(g("C4"), ["exactitud_prueba", "relu_en_cero_frac"], ["Exactitud de prueba", "ReLU en cero (fracción)"],
                             "C4: sesgo inicial y ReLU muertas", "conjetura4.png")
