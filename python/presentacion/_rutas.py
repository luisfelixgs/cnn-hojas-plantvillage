# Permite ejecutar los scripts de esta carpeta con "python 01_preparar_datos.py"
# (agrega la carpeta python/ al camino de búsqueda de módulos).
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
