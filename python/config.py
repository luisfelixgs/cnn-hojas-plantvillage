import os

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(AQUI)

RUTA_PLANTVILLAGE = os.environ.get(
    "PLANTVILLAGE",
    os.path.join(os.path.expanduser("~"), "Datasets", "PlantVillage-Dataset", "raw", "color"),
)

TAM = 96
POR_CLASE = 600
SEMILLA = 42
EPOCAS = 60
EPOCAS_MINI = 15
EPOCAS_CNN = 30

DATOS_NPZ = os.path.join(RAIZ, "datos", "hojas_96.npz")
INDICE_CSV = os.path.join(RAIZ, "datos", "indice.csv")
RESULTADOS = os.path.join(RAIZ, "resultados")
MODELOS = os.path.join(RAIZ, "modelos")
WEB_MODELO = os.path.join(RAIZ, "web", "modelo")
WEB_EJEMPLOS = os.path.join(RAIZ, "web", "ejemplos")
WEB_FIGURAS = os.path.join(RAIZ, "web", "figuras")

for carpeta in (os.path.dirname(DATOS_NPZ), RESULTADOS, MODELOS):
    os.makedirs(carpeta, exist_ok=True)

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
