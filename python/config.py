# Configuración: rutas y parámetros. Es lo único que hay que tocar para cambiar el experimento.
# Si descargaste PlantVillage en otra carpeta, cambia RUTA_PLANTVILLAGE
# o define la variable de entorno PLANTVILLAGE.
import os

AQUI = os.path.dirname(os.path.abspath(__file__))     # .../python
RAIZ = os.path.dirname(AQUI)                          # raíz del repositorio

RUTA_PLANTVILLAGE = os.environ.get(
    "PLANTVILLAGE",
    os.path.join(os.path.expanduser("~"), "Datasets", "PlantVillage-Dataset", "raw", "color"),
)

TAM = 96               # las fotos de 256x256 se reducen a 96x96 píxeles
POR_CLASE = 600        # imágenes por clase (3000 en total)
SEMILLA = 42
EPOCAS = 60            # máximo; EarlyStopping corta antes
EPOCAS_MINI = 15       # conjeturas C2, C3 y C4
EPOCAS_CNN = 30        # conjetura C1

DATOS_NPZ = os.path.join(RAIZ, "datos", "hojas_96.npz")
INDICE_CSV = os.path.join(RAIZ, "datos", "indice.csv")
RESULTADOS = os.path.join(RAIZ, "resultados")
MODELOS = os.path.join(RAIZ, "modelos")
WEB_MODELO = os.path.join(RAIZ, "web", "modelo")      # contrato con la parte JavaScript
WEB_EJEMPLOS = os.path.join(RAIZ, "web", "ejemplos")
WEB_FIGURAS = os.path.join(RAIZ, "web", "figuras")

for carpeta in (os.path.dirname(DATOS_NPZ), RESULTADOS, MODELOS):
    os.makedirs(carpeta, exist_ok=True)

# Mismas dos líneas que usa el profesor al inicio de cada script con Keras
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
