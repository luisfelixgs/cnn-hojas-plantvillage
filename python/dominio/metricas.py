import numpy as np
from dominio.hoja import CLASES


def matriz_confusion(y_real, y_pred, n=len(CLASES)):
    cm = np.zeros((n, n), dtype=int)
    for r, p in zip(y_real, y_pred):
        cm[r, p] += 1
    return cm


def reporte(cm):
    filas = [f"{'':20s}{'precisión':>10s}{'recall':>10s}{'F1':>10s}{'hojas':>8s}"]
    for i, c in enumerate(CLASES):
        vp = cm[i, i]
        precision = vp / cm[:, i].sum() if cm[:, i].sum() else 0.0
        recall = vp / cm[i, :].sum() if cm[i, :].sum() else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        filas.append(f"{c:20s}{precision:10.3f}{recall:10.3f}{f1:10.3f}{cm[i, :].sum():8d}")
    filas.append(f"{'Exactitud (accuracy)':20s}{np.trace(cm) / cm.sum():30.3f}{cm.sum():8d}")
    return "\n".join(filas)
