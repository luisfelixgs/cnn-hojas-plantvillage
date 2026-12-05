"""Toma capturas de páginas web con Chrome sin ventana (headless) para el informe.
Uso: python capturar.py nombre.png URL [ancho alto]"""
import os
import subprocess
import sys
import tempfile

CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
IMG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "img")
perfil = os.path.join(tempfile.gettempdir(), "chrome_capturas_informe")

nombre, url = sys.argv[1], sys.argv[2]
ancho, alto = (sys.argv[3], sys.argv[4]) if len(sys.argv) > 4 else ("1366", "900")
subprocess.run([CHROME, "--headless=new", "--disable-gpu", f"--user-data-dir={perfil}", "--hide-scrollbars",
                f"--window-size={ancho},{alto}", "--virtual-time-budget=15000", "--lang=es",
                f"--screenshot={os.path.join(IMG, nombre)}", url], capture_output=True)
print(nombre, os.path.getsize(os.path.join(IMG, nombre)), "bytes")
