import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from dominio.puertos import AlmacenDatos
from dominio.hoja import Division, CLASES


class AlmacenNpz(AlmacenDatos):
    def __init__(self, ruta_npz, ruta_csv, semilla=42):
        self.ruta_npz = ruta_npz
        self.ruta_csv = ruta_csv
        self.semilla = semilla

    def guardar(self, X, y, indice):
        np.savez_compressed(self.ruta_npz, X=X, y=y)
        pd.DataFrame(indice).to_csv(self.ruta_csv, index=False, encoding="utf-8")

    def cargar(self):
        d = np.load(self.ruta_npz)
        X = d["X"].astype("float32") / 255.0
        return X, d["y"]

    def cargar_division(self):
        X, y = self.cargar()
        X_ent, X_tmp, y_ent, y_tmp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=self.semilla)
        X_val, X_pru, y_val, y_pru = train_test_split(X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=self.semilla)
        enc = OneHotEncoder(categories=[list(range(len(CLASES)))], sparse_output=False)
        enc.fit(y.reshape(-1, 1))
        oh = lambda v: enc.transform(v.reshape(-1, 1))
        return Division(X_ent, X_val, X_pru, y_ent, y_val, y_pru, oh(y_ent), oh(y_val), oh(y_pru))

    def archivos_usados(self):
        return set(pd.read_csv(self.ruta_csv)["archivo"])
