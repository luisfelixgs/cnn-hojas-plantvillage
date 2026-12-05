# CAPA DE INFRAESTRUCTURA: todos los gráficos con Matplotlib (se guardan como PNG).
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
from dominio.hoja import CLASES

# Paleta del boletín técnico (la misma de la página web)
VERDE, OCRE, OXIDO, TINTA, FILETE = "#14532d", "#c8a215", "#9b3b22", "#3d443f", "#d5dad3"
plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": TINTA,
    "axes.labelcolor": TINTA, "xtick.color": TINTA, "ytick.color": TINTA, "text.color": "#111111",
    "axes.titleweight": "bold", "axes.titlesize": 12, "axes.grid": True, "grid.color": FILETE,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "font.size": 10,
    "axes.prop_cycle": matplotlib.cycler(color=[VERDE, OCRE, OXIDO, TINTA]),
})


class Graficos:
    def __init__(self, carpeta):
        self.carpeta = carpeta

    def _guardar(self, nombre, dpi=120):
        plt.tight_layout()
        plt.savefig(os.path.join(self.carpeta, nombre), dpi=dpi)
        plt.close()

    def ejemplos(self, X, y, semilla=42):
        """25 hojas al azar con su clase (igual que el profesor con MNIST)."""
        idx = np.random.default_rng(semilla).choice(len(X), 25, replace=False)
        plt.figure(figsize=(10, 10))
        for k, i in enumerate(idx):
            plt.subplot(5, 5, k + 1)
            plt.imshow(X[i]); plt.xticks([]); plt.yticks([])
            plt.xlabel(CLASES[y[i]])
        self._guardar("ejemplos_dataset.png", 110)

    def curvas(self, historial):
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        ep = np.arange(1, len(historial["loss"]) + 1)
        ax[0].plot(ep, historial["loss"], color=VERDE, lw=2, label="entrenamiento")
        ax[0].plot(ep, historial["val_loss"], color=OXIDO, lw=2, label="validación")
        ax[0].set_title("Pérdida (entropía cruzada)"); ax[0].set_xlabel("Épocas"); ax[0].legend()
        ax[1].plot(ep, historial["accuracy"], color=VERDE, lw=2, label="entrenamiento")
        ax[1].plot(ep, historial["val_accuracy"], color=OXIDO, lw=2, label="validación")
        ax[1].set_title("Exactitud"); ax[1].set_xlabel("Épocas"); ax[1].legend()
        self._guardar("curvas_aprendizaje.png")

    def matriz_confusion(self, cm):
        ConfusionMatrixDisplay(cm, display_labels=CLASES).plot(cmap="Greens", xticks_rotation=30, colorbar=False)
        plt.grid(False)
        plt.title("Matriz de confusión (datos de prueba)")
        plt.xlabel("Clase que predijo la red")
        plt.ylabel("Clase real")
        self._guardar("matriz_confusion.png")

    def barras(self, filas, columnas, etiquetas, titulo, archivo):
        if not filas:
            return
        x = np.arange(len(filas)); ancho = 0.8 / len(columnas)
        plt.figure(figsize=(max(6.4, 1.5 * len(filas)), 4.4))
        for j, (c, e) in enumerate(zip(columnas, etiquetas)):
            b = plt.bar(x + j * ancho - 0.4 + ancho / 2, [f[c] for f in filas], ancho, label=e, color=[VERDE, OCRE][j % 2])
            plt.bar_label(b, fmt="%.2f", fontsize=9, padding=2)
        nombres = [f["experimento"].replace("Mini: ", "").replace("Mini ", "").replace(" filtro(s) de ", " × ")
                   .replace(", ", "\n").replace(" + ", "\n+ ").replace("CNN ", "CNN\n") for f in filas]
        plt.xticks(x, nombres, fontsize=9)
        plt.grid(axis="x", visible=False)
        plt.ylim(0, 1.12); plt.title(titulo, loc="left"); plt.legend(fontsize=9, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.2))
        self._guardar(archivo)

    def mapas(self, img, A, titulo, archivo):
        n = min(16, A.shape[-1])
        plt.figure(figsize=(11, 6))
        plt.subplot(3, 6, 1); plt.imshow(img); plt.title("Entrada"); plt.axis("off")
        for k in range(n):
            plt.subplot(3, 6, k + 2)
            plt.imshow(A[:, :, k], cmap="viridis"); plt.title(f"Filtro {k + 1}", fontsize=8); plt.axis("off")
        plt.suptitle(titulo)
        self._guardar(archivo, 110)

    def filtros(self, K, archivo):
        K = (K - K.min()) / (K.max() - K.min())         # (3, 3, 3, 16) normalizado para verlo como color
        plt.figure(figsize=(8, 2.4))
        for k in range(K.shape[-1]):
            plt.subplot(2, 8, k + 1); plt.imshow(K[:, :, :, k], interpolation="nearest"); plt.axis("off")
            plt.title(str(k + 1), fontsize=8)
        plt.suptitle("Filtros aprendidos por conv1 (3x3, RGB)")
        self._guardar(archivo, 130)
