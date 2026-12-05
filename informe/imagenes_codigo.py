"""Genera las imágenes de código y de terminal del informe (estilo editor oscuro, como VS Code).
Uso: python imagenes_codigo.py"""
import os
from PIL import Image, ImageDraw, ImageFont
from pygments import highlight
from pygments.formatters import ImageFormatter
from pygments.lexers import PythonLexer, JavascriptLexer, TextLexer

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG = os.path.join(RAIZ, "informe", "img")
FUENTE = "Consolas"
BARRA, FONDO = (30, 30, 30), (13, 17, 23)


def tramo(ruta, desde=1, hasta=None):
    with open(os.path.join(RAIZ, ruta), encoding="utf-8") as f:
        lineas = f.read().splitlines()
    return "\n".join(lineas[desde - 1:hasta]), desde


def con_barra(png, titulo):
    """Agrega una barra de título como la pestaña de un editor."""
    im = Image.open(png).convert("RGB")
    alto = 34
    lienzo = Image.new("RGB", (im.width, im.height + alto), BARRA)
    lienzo.paste(im, (0, alto))
    d = ImageDraw.Draw(lienzo)
    for i, c in enumerate([(255, 95, 86), (255, 189, 46), (39, 201, 63)]):
        d.ellipse((12 + i * 20, 11, 24 + i * 20, 23), fill=c)
    try:
        f = ImageFont.truetype("consola.ttf", 15)
    except OSError:
        f = ImageFont.load_default()
    d.text((84, 8), titulo, fill=(220, 220, 220), font=f)
    lienzo.save(png)


def codigo(nombre, ruta, desde=1, hasta=None):
    texto, inicio = tramo(ruta, desde, hasta)
    lexer = JavascriptLexer() if ruta.endswith(".js") else PythonLexer()
    fmt = ImageFormatter(style="github-dark", font_name=FUENTE, font_size=17, line_numbers=True,
                         line_number_start=inicio, line_number_bg="#0d1117", line_number_fg="#6e7681",
                         line_pad=4, image_pad=14)
    png = os.path.join(IMG, nombre + ".png")
    with open(png, "wb") as f:
        f.write(highlight(texto, lexer, fmt))
    con_barra(png, ruta.replace("\\", "/"))
    print(nombre)


def terminal(nombre, titulo, texto):
    fmt = ImageFormatter(style="github-dark", font_name=FUENTE, font_size=16, line_numbers=False,
                         line_pad=3, image_pad=16)
    png = os.path.join(IMG, nombre + ".png")
    with open(png, "wb") as f:
        f.write(highlight(texto, TextLexer(), fmt))
    con_barra(png, titulo)
    print(nombre)


def log(archivo, desde=1, hasta=None):
    return tramo(os.path.join("resultados", archivo), desde, hasta)[0]


# ---------------- código Python ----------------
codigo("cod_01_crear_cnn", "python/infraestructura/redes_keras.py", 16, 54)
codigo("cod_02_clasificador_keras", "python/infraestructura/redes_keras.py", 56, 107)
codigo("cod_03_almacen_npz", "python/infraestructura/almacen_npz.py")
codigo("cod_04_entrenar_caso", "python/aplicacion/entrenar_modelo.py")
codigo("cod_05_presentacion_02", "python/presentacion/02_entrenar.py")
codigo("cod_06_conjeturas", "python/aplicacion/probar_conjeturas.py", 21, 61)
codigo("cod_07_exportador", "python/infraestructura/exportador_tfjs.py")
codigo("cod_08_puertos", "python/dominio/puertos.py")
# ---------------- código JavaScript ----------------
codigo("cod_09_main_js", "web/src/main.js")
codigo("cod_10_clasificador_tfjs", "web/src/infraestructura/clasificadorTfjs.js")
codigo("cod_11_reducir_pil", "web/src/infraestructura/reducirComoPIL.js")
codigo("cod_12_casos_js", "web/src/aplicacion/casosDeUso.js")

# ---------------- salidas de la terminal ----------------
terminal("ter_01_preparar", "python 01_preparar_datos.py", log("log_01_preparar_datos.txt"))
entreno = log("log_02_entrenar.txt").splitlines()
terminal("ter_02a_resumen", "python 02_entrenar.py  (resumen de la red)", "\n".join(entreno[:31]))
fin = [l for l in entreno if not l.startswith(("WARNING", "C:\\", "  self.", "Métricas"))]
terminal("ter_02b_entrenamiento", "python 02_entrenar.py  (épocas y evaluación)",
         "\n".join(fin[31:39] + ["   ..."] + fin[-22:]))
terminal("ter_03_conjeturas", "python 03_conjeturas.py",
         "\n".join(l for l in log("log_03_conjeturas.txt").splitlines() if l.startswith("[C")))
terminal("ter_05_exportar", "python 05_exportar_web.py", log("log_05_exportar.txt"))

# ---------------- descarga del dataset (comandos que ejecutamos) ----------------
terminal("ter_00_descarga", "Git Bash  ~/Datasets", """$ git clone --filter=blob:none --no-checkout --depth 1 https://github.com/spMohanty/PlantVillage-Dataset.git
$ cd PlantVillage-Dataset
$ git sparse-checkout init --no-cone
$ git sparse-checkout set "/raw/color/Tomato___healthy/" "/raw/color/Tomato___Bacterial_spot/" \
      "/raw/color/Tomato___Early_blight/" "/raw/color/Tomato___Late_blight/" "/raw/color/Tomato___Septoria_leaf_spot/"
$ git checkout master
$ ls raw/color
Tomato___Bacterial_spot  Tomato___Early_blight  Tomato___Late_blight  Tomato___Septoria_leaf_spot  Tomato___healthy
$ for d in raw/color/*/; do echo "$(ls $d | wc -l) $d"; done
2127 raw/color/Tomato___Bacterial_spot/
1000 raw/color/Tomato___Early_blight/
1909 raw/color/Tomato___Late_blight/
1771 raw/color/Tomato___Septoria_leaf_spot/
1591 raw/color/Tomato___healthy/
$ du -sh raw/color
152M    raw/color""")


def arbol(carpeta, prefijo=""):
    """Árbol de carpetas como el comando tree (sin __pycache__)."""
    ruta = os.path.join(RAIZ, carpeta)
    hijos = sorted(h for h in os.listdir(ruta) if h not in ("__pycache__", "__init__.py"))
    lineas = []
    for i, h in enumerate(hijos):
        ultimo = i == len(hijos) - 1
        lineas.append(prefijo + ("└── " if ultimo else "├── ") + h)
        if os.path.isdir(os.path.join(ruta, h)):
            lineas += arbol(os.path.join(carpeta, h), prefijo + ("    " if ultimo else "│   "))
    return lineas


izq = ["python/"] + arbol("python")
der = ["web/src/"] + arbol(os.path.join("web", "src"))
ancho = max(map(len, izq)) + 6
filas = [izq[i].ljust(ancho) + (der[i] if i < len(der) else "") if i < len(izq) else " " * ancho + der[i]
         for i in range(max(len(izq), len(der)))]
terminal("ter_04_arbol", "Estructura del código (arquitectura limpia)", "\n".join(filas))

# ---------------- publicación ----------------
terminal("ter_06_publicar", "Publicación en GitHub y Vercel", """$ git init -b main
$ git add -A
$ git commit -m "Trabajo final IIA: CNN en Keras con PlantVillage y prueba de las conjeturas de la PC3"
$ gh repo create luisfelixgs/cnn-hojas-plantvillage --public --source . --push
To https://github.com/luisfelixgs/cnn-hojas-plantvillage.git
 * [new branch]      HEAD -> main

$ npx vercel --prod
  Production      https://cnn-hojas-plantvillage-acpjr4o7j-luisfelix122s-projects.vercel.app
▲ Aliased         https://cnn-hojas-plantvillage.vercel.app""")
