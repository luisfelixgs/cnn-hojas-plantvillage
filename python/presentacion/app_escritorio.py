# Aplicación de escritorio (tkinter), al estilo de digitos.py del profesor:
# se elige la foto de una hoja de tomate y la red dice si está sana o qué enfermedad tiene.
import _rutas  # noqa: F401
import os
import sys
import tkinter as tk
from tkinter import filedialog
import numpy as np
from PIL import Image, ImageTk
import config
from dominio.hoja import CLASES
from infraestructura.redes_keras import ClasificadorKeras
from aplicacion.diagnosticar_hoja import DiagnosticarHoja

if sys.platform == "win32":
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass

print("Cargando el modelo ...")
diagnosticar = DiagnosticarHoja(ClasificadorKeras.cargar(os.path.join(config.MODELOS, "modelo_hojas.keras")))
print("Modelo cargado.")


def abrir():
    ruta = filedialog.askopenfilename(filetypes=[("Imágenes", "*.jpg *.jpeg *.png")])
    if not ruta:
        return
    img = Image.open(ruta).convert("RGB")
    vista = ImageTk.PhotoImage(img.resize((256, 256)))
    lblimg.config(image=vista)
    lblimg.image = vista
    d = diagnosticar.ejecutar(np.array(img.resize((config.TAM, config.TAM), Image.BILINEAR)))
    lblrpta.config(text=f"{d.clase} ({d.confianza * 100:.1f} %)", fg="darkgreen" if d.esta_sana else "firebrick")
    lblprobs.config(text="\n".join(f"{c:18s} {p * 100:6.2f} %" for c, p in zip(CLASES, d.probabilidades)))


win = tk.Tk()
win.title("Detector de enfermedades en hojas de tomate")
win.geometry("440x600")
win.resizable(False, False)
tk.Button(win, text="Abrir foto de hoja ...", command=abrir, font=("Segoe UI", 11)).pack(pady=10)
lblimg = tk.Label(win, bg="gray85", width=256, height=256)
lblimg.pack()
lblrpta = tk.Label(win, text="??", font=("Segoe UI", 15, "bold"))
lblrpta.pack(pady=8)
lblprobs = tk.Label(win, text="", font=("Consolas", 10), justify="left")
lblprobs.pack()
win.mainloop()
