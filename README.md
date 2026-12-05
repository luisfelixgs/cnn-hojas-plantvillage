# Detector de enfermedades en hojas de tomate con una CNN (Keras + PlantVillage)

**Trabajo final – Introducción a la Inteligencia Artificial**
Universidad Nacional de Piura · Facultad de Ingeniería Industrial · Escuela Profesional de Ingeniería Informática
Docente: **Pedro A. Criollo Gonzales**
Integrantes: **Gonzales Sandoval, Luis Felix · Castro Villegas, Pedro Ignacio · Huarache Arrieta, Walter Hugo**

🌐 **Página en línea:** https://cnn-hojas-plantvillage.vercel.app
📄 **Informe:** `informe/TF_CNN_Hojas_PlantVillage.docx` (se arma con `informe/construir.py` desde `informe/informe.md`)

Este trabajo es la **continuación de la Práctica Calificada 3**. En la PC3 resolvimos *a mano* el
forward y el backpropagation de una CNN mínima (un filtro de 2×2, un max pooling y una neurona) que
distinguía una mancha de una nervadura en un parche de 5×5, y terminamos con **cuatro conjeturas**.
Aquí construimos una **CNN real con Keras**, la entrenamos con **fotos reales de PlantVillage** y
**ponemos a prueba esas cuatro conjeturas** con experimentos.

---

## 1. ¿Qué hace?

Recibe la foto de una hoja de tomate y dice si está **sana** o si tiene una de cuatro enfermedades:

| Etiqueta | Clase (PlantVillage)           | En español        |
|---------:|--------------------------------|-------------------|
| 0        | `Tomato___healthy`             | Sana              |
| 1        | `Tomato___Bacterial_spot`      | Mancha bacteriana |
| 2        | `Tomato___Early_blight`        | Tizón temprano    |
| 3        | `Tomato___Late_blight`         | Tizón tardío      |
| 4        | `Tomato___Septoria_leaf_spot`  | Septoriosis       |

Hay dos formas de usarlo:

1. **En la web** (no hay que instalar nada): https://cnn-hojas-plantvillage.vercel.app
2. **En la computadora**, con Python, la app de escritorio `python/presentacion/app_escritorio.py`, hecha en tkinter como `digitos.py` de la clase.

---

## 2. Tecnologías usadas y por qué

Usamos **solo lo que se vio en el curso** (diapositivas IIA01–IIA04 y los códigos de clase). No usamos
YOLO, modelos preentrenados ni plantillas: la red se arma capa por capa.

| Tecnología | Para qué la usamos | Por qué |
|---|---|---|
| **Python 3** | Todo el entrenamiento | Es el lenguaje del curso. |
| **TensorFlow + Keras** | Crear y entrenar la CNN (`Sequential`, `Conv2D`, `MaxPooling2D`, `Flatten`, `Dense`, `Dropout`, `compile`, `fit`, `evaluate`, `predict`, `save`, `load_model`) | Es el framework de la diapositiva IIA04 y el que usamos en `digitos.py`, `mnist.py` y `Diagonales`. |
| **NumPy** | Las imágenes son matrices (M, 96, 96, 3) | Visto en `NUMPY.docx`. |
| **Pandas** | Índice de las fotos elegidas (`indice.csv`), historial y tabla de conjeturas | Visto en `Pandas.docx` y en IIA04. |
| **scikit-learn** | `train_test_split` (70/15/15) y `OneHotEncoder` | Diapositiva IIA04 (normalización, One-Hot, train_test_split). |
| **Matplotlib** | Curvas de aprendizaje, matriz de confusión, mapas de características | Igual que en los códigos de clase. |
| **Pillow (PIL)** | Abrir y reducir las fotos a 96×96 | La usa `lienzo.py` del profesor (`ImageGrab`). |
| **tkinter** | App de escritorio | Igual que `digitos.py` y `lienzo.py`. |
| **h5py** | Leer el `.h5` para exportar a la web | Es lo que usa `Exp_tfjs.py` del profesor. |
| **TensorFlow.js** | Usar el modelo en el navegador | Igual que `digitosweb` del profesor. |
| **HTML + CSS + JavaScript** | La página web | Solo para mostrar; **no entrena nada**. |
| **Git + GitHub** | Guardar el código y su historial | Para que el profesor pueda descargarlo. |
| **Vercel** | Publicar la página en internet | Ver sección 7. |

---

## 3. Arquitectura del código: arquitectura limpia (Clean Architecture)

El código está separado en **capas**. Cada capa solo conoce a la de adentro, nunca a la de afuera:

```
        ┌──────────────────────────────────────────────┐
        │ PRESENTACIÓN  (scripts 01..05, tkinter, HTML) │  ← lo que se ejecuta / lo que se ve
        │   ┌──────────────────────────────────────┐   │
        │   │ INFRAESTRUCTURA (Keras, PIL, NumPy,  │   │  ← las librerías concretas
        │   │   Matplotlib, h5py, TensorFlow.js)   │   │
        │   │   ┌──────────────────────────────┐   │   │
        │   │   │ APLICACIÓN (casos de uso)    │   │   │  ← qué hace el sistema
        │   │   │   ┌──────────────────────┐   │   │   │
        │   │   │   │ DOMINIO (clases,     │   │   │   │  ← las ideas del problema
        │   │   │   │ Diagnóstico, puertos)│   │   │   │
        │   │   │   └──────────────────────┘   │   │   │
        │   │   └──────────────────────────────┘   │   │
        │   └──────────────────────────────────────┘   │
        └──────────────────────────────────────────────┘
```

**¿Por qué?** Para que cada parte tenga una sola responsabilidad. Por ejemplo, si mañana se cambiara
Keras por PyTorch, solo cambiaría `infraestructura/redes_keras.py`; los casos de uso y el dominio
quedarían igual. También deja claro qué parte está en Python y qué parte está en JavaScript.

### 3.1 Dos partes que "conversan" por archivos

```
   PYTHON (entrena)                                   JAVASCRIPT (solo usa)
   python/ ── Keras ──► modelos/modelo_hojas.h5
                         │  05_exportar_web.py
                         ▼  (Exp_tfjs.py + Fix_json.py del profesor)
                       web/modelo/model.json  ───────►  TensorFlow.js en el navegador
                       web/modelo/group1-shard1of1.bin
                       web/modelo/clases.json
                       web/modelo/metricas.json
```

- **Python es el 100 % del aprendizaje**: prepara los datos, entrena, evalúa, prueba las conjeturas y exporta.
- **JavaScript no aprende nada**: carga los pesos que Python entrenó y hace solo la propagación hacia adelante (forward).
- El **contrato** entre los dos es la carpeta `web/modelo/`. JavaScript no lee nada más de Python.

### 3.2 Estructura de carpetas

```
TF_CNN_Hojas_PlantVillage/
├── python/                         ← PARTE PYTHON (fiel al estilo de clase)
│   ├── config.py                   rutas y parámetros (TAM=96, POR_CLASE=600, SEMILLA=42…)
│   ├── dominio/                    sin librerías externas de IA
│   │   ├── hoja.py                 CLASES, CARPETAS, Diagnostico, Division, ResultadoExperimento
│   │   ├── puertos.py              contratos: FuenteImagenes, AlmacenDatos, Clasificador, Exportador
│   │   └── metricas.py             matriz de confusión, precisión, recall y F1 (NumPy)
│   ├── aplicacion/                 casos de uso
│   │   ├── preparar_datos.py       1. elegir y reducir las fotos
│   │   ├── entrenar_modelo.py      2. entrenar y evaluar la CNN
│   │   ├── evaluar_modelo.py       2b. volver a evaluar el modelo guardado (sin reentrenar)
│   │   ├── probar_conjeturas.py    3. experimentos C1..C4 de la PC3
│   │   ├── analizar_filtros.py     4. mapas de características
│   │   ├── exportar_web.py         5. entregar el modelo a la web
│   │   └── diagnosticar_hoja.py    6. diagnosticar una foto nueva
│   ├── infraestructura/            adaptadores con librerías concretas
│   │   ├── plantvillage.py         leer las fotos (PIL)
│   │   ├── almacen_npz.py          guardar/cargar .npz, train_test_split, OneHotEncoder
│   │   ├── transformaciones.py     girar y mover hojas (prueba de robustez)
│   │   ├── redes_keras.py          las redes en Keras (Sequential, compile, fit…)
│   │   ├── graficos.py             gráficos con Matplotlib
│   │   └── exportador_tfjs.py      Exp_tfjs.py + Fix_json.py del profesor
│   └── presentacion/               lo que se ejecuta
│       ├── 01_preparar_datos.py
│       ├── 02_entrenar.py
│       ├── 02b_evaluar.py
│       ├── 03_conjeturas.py
│       ├── 04_mapas_caracteristicas.py
│       ├── 05_exportar_web.py
│       └── app_escritorio.py       app tkinter
├── web/                            ← PARTE JAVASCRIPT (lo que publica Vercel)
│   ├── index.html, estilos.css
│   ├── modelo/                     contrato generado por Python
│   ├── ejemplos/                   10 fotos de PlantVillage que NO se usaron para entrenar
│   ├── figuras/                    gráficos y tablas publicados por 05_exportar_web.py
│   └── src/
│       ├── main.js                 conecta las capas
│       ├── dominio/diagnostico.js
│       ├── dominio/conjeturas.js                 (las 4 conjeturas con sus conclusiones)
│       ├── aplicacion/casosDeUso.js
│       ├── infraestructura/clasificadorTfjs.js   (único archivo que usa TensorFlow.js)
│       ├── infraestructura/reducirComoPIL.js     (reduce la foto igual que PIL en Python)
│       ├── infraestructura/repositorioArchivos.js
│       ├── presentacion/vista.js                 (único archivo que toca el HTML)
│       └── presentacion/pestanas.js              (fichas/pestañas accesibles con teclado)
├── modelos/                        modelo_hojas.keras y modelo_hojas.h5
├── resultados/                     gráficos, tablas y registros (log_0X.txt) de cada paso
├── informe/                        informe en Word, capturas y script que lo arma
├── PRODUCT.md, DESIGN.md           decisiones de diseño de la página (skill impeccable)
├── requirements.txt
└── vercel.json
```

---

## 4. Cómo ejecutarlo en su computadora (paso a paso)

### 4.1 Requisitos

- Python 3.10 o superior (lo probamos con Python 3.14 y TensorFlow 2.22).
- Git.
- Unos 300 MB libres (150 MB de fotos + librerías).

### 4.2 Descargar el código

```bash
git clone https://github.com/luisfelixgs/cnn-hojas-plantvillage.git
cd cnn-hojas-plantvillage
```

### 4.3 Instalar las librerías

```bash
python -m venv .venv
.venv\Scripts\activate            # en Windows  (en Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
```

### 4.4 Descargar el dataset (solo las 5 carpetas de tomate)

PlantVillage completo pesa ~2 GB, pero solo necesitamos 5 carpetas (~150 MB). Con Git se descargan
solo esas carpetas (*sparse checkout*):

```bash
mkdir %USERPROFILE%\Datasets
cd %USERPROFILE%\Datasets
git clone --filter=blob:none --no-checkout --depth 1 https://github.com/spMohanty/PlantVillage-Dataset.git
cd PlantVillage-Dataset
git sparse-checkout init --no-cone
git sparse-checkout set "/raw/color/Tomato___healthy/" "/raw/color/Tomato___Bacterial_spot/" "/raw/color/Tomato___Early_blight/" "/raw/color/Tomato___Late_blight/" "/raw/color/Tomato___Septoria_leaf_spot/"
git checkout master
```

Si lo guarda en otra carpeta, cambie `RUTA_PLANTVILLAGE` en `python/config.py` (o defina la variable
de entorno `PLANTVILLAGE`).

> **No funciona como YOLO/Roboflow.** No hay que subir nada a Google Colab ni descargar un `.zip` con un
> modelo `.pt`. Se descargan las **fotos crudas**, nuestro script `01` las prepara y Keras genera el
> modelo (`.keras` / `.h5`).

### 4.5 Ejecutar los pasos

```bash
cd python/presentacion
python 01_preparar_datos.py         # elige 600 fotos por clase y las reduce a 96x96  (~1 min)
python 02_entrenar.py               # entrena la CNN final                             (~4-6 min en CPU)
python 02b_evaluar.py               # (opcional) evalúa el modelo guardado sin reentrenar
python 03_conjeturas.py             # 13 experimentos de las conjeturas C1..C4         (~15 min en CPU)
                                    #   python 03_conjeturas.py C2 C4      → solo algunas
                                    #   python 03_conjeturas.py --solo-graficos → redibuja sin entrenar
python 04_mapas_caracteristicas.py  # mapas de características y filtros
python 05_exportar_web.py           # exporta a TensorFlow.js (web/modelo)
python app_escritorio.py            # app de escritorio para probar con cualquier foto
```

Cada paso deja sus resultados en `resultados/`. El modelo ya entrenado viene en `modelos/`, así que
`app_escritorio.py` funciona sin volver a entrenar.

### 4.6 Ver la página web en su computadora

La página usa módulos de JavaScript, así que hay que abrirla con un servidor (no con doble clic):

```bash
cd web
python -m http.server 8000
```

y abrir http://localhost:8000

---

## 5. La red neuronal

```
Entrada 96×96×3
 → Conv2D 16 filtros 3×3 + ReLU → MaxPooling 2×2      (48×48×16)
 → Conv2D 32 filtros 3×3 + ReLU → MaxPooling 2×2      (24×24×32)
 → Conv2D 64 filtros 3×3 + ReLU → MaxPooling 2×2      (12×12×64)
 → Flatten (9216) → Dropout 0.4 → Dense 64 + ReLU → Dense 5 + Softmax
```

- Pérdida: entropía cruzada categórica; optimizador: Adam (0.001).
- **Aumento de datos** (voltear, girar, mover y acercar las fotos) solo durante el entrenamiento.
- **EarlyStopping** (paciencia 8) para evitar el overfitting (diapositiva IIA04).
- Datos: 3000 fotos (600 por clase) → 2100 entrenamiento, 450 validación, 450 prueba.

**Resultados obtenidos** (semilla 42, CPU):

| Medida | Valor |
|---|---|
| Parámetros entrenables | 613 797 (2.4 MB) |
| Épocas | 45 (EarlyStopping restauró la mejor, la 37) |
| Exactitud en prueba (450 fotos nunca vistas) | **91.8 %** |
| Exactitud en prueba con hojas giradas ±35° y movidas 18 % | **90.7 %** |
| Pérdida en prueba | 0.244 |

El detalle por clase (precisión, recall, F1) está en `resultados/reporte_clasificacion.txt`;
la matriz de confusión y las curvas, en `resultados/` y en el informe.

---

## 6. Las conjeturas de la PC3 y cómo se prueban

| # | Conjetura (PC3) | Experimento |
|---|---|---|
| C1 | La red aprendió la *posición* y no la *forma*; con aumento de datos aprendería la forma. | CNN sin y con aumento de datos; se evalúa con las hojas de prueba **giradas y movidas**. |
| C2 | Un solo filtro de 2×2 no alcanza para distinguir bloque de línea. | Red de una convolución con 1, 8 y 32 filtros, de 2×2 y de 3×3. |
| C3 | Un pooling global haría que la posición importe menos. | `MaxPooling2D + Flatten` contra `GlobalMaxPooling2D`. |
| C4 | Un sesgo muy negativo en la convolución mata las ReLU y la red no aprende. | Sesgo inicial b1 = 0, −0.5 y −3; se mide el % de ReLU en cero y los filtros muertos. |

| # | Veredicto | Lo que mostraron los números |
|---|---|---|
| C1 | **Se confirma** | Con hojas giradas/movidas: sin aumento de datos 71.1 %, con aumento 89.1 %. La red aprende la forma de la mancha, no su posición. |
| C2 | **En parte** | 1 filtro: ~54 % en prueba; 32 filtros: ~86 %. Más filtros sí ayudan; en una sola capa, 3×3 no fue mejor que 2×2. |
| C3 | **En parte** | Con GlobalMaxPooling la exactitud casi no cambia al mover la hoja (42.4 % → 44.4 %), pero la red con una sola capa queda con poca exactitud. |
| C4 | **Se confirma** | b1 = −3: 100 % de las ReLU en cero, todos los filtros muertos y 20 % de exactitud (azar entre 5 clases). b1 = −0.5 mata la mitad de los filtros (72.2 %). |

Tabla completa: `resultados/conjeturas.csv`; gráficos: `resultados/conjetura1..4.png`.

---

## 7. Despliegue: ¿qué es Vercel y por qué lo usamos?

**Vercel** es un servicio de alojamiento web (*hosting*). Toma una carpeta con archivos HTML, CSS y
JavaScript y la publica en internet con una dirección `https://…vercel.app`. Para proyectos personales
o académicos es **gratis** y no necesita configurar servidores.

¿Por qué Vercel?

- Nuestra página es **estática**: no tiene base de datos ni servidor propio. La red se ejecuta **en el
  navegador** del visitante con TensorFlow.js, así que las fotos no se suben a ningún lado.
- Vercel publica justamente ese tipo de páginas, con HTTPS y en pocos segundos.
- Se puede conectar con GitHub para que cada cambio subido al repositorio actualice la página solo (opcional; nosotros publicamos con la línea de comandos).

Cómo se publicó:

1. El archivo `vercel.json` le dice a Vercel que publique la carpeta `web/` tal cual (sin compilar nada).
2. Con la herramienta de línea de comandos de Vercel: `npx vercel --prod` desde la raíz del proyecto.
3. Vercel devuelve la dirección pública: https://cnn-hojas-plantvillage.vercel.app

Para publicarlo uno mismo: crear una cuenta gratuita en https://vercel.com, ejecutar `npx vercel login`
y luego `npx vercel --prod` en la carpeta del proyecto.

---

## 8. Proceso y herramientas de apoyo

Además de las librerías de la sección 2, en el proceso usamos estas herramientas:

| Herramienta | Para qué |
|---|---|
| **Visual Studio Code** | Editar y revisar el código. |
| **Git + GitHub** | Descargar solo las 5 carpetas de PlantVillage (*sparse checkout*) y publicar nuestro código. |
| **Claude Code** (asistente de programación con IA) | Apoyo para escribir y revisar código, ordenar la arquitectura limpia y redactar la documentación. Todo lo revisamos y ejecutamos nosotros. |
| **Skill `impeccable`** (para Claude Code) | Guía de diseño con la que se rediseñó la página como un "boletín técnico" (ver `PRODUCT.md` y `DESIGN.md`). |
| **Google Chrome** | Probar la página y tomar las capturas del informe. |
| **Google Traductor** | Las páginas de origen del dataset están en inglés; las capturas del informe se tomaron traducidas al español y se indica en cada pie de figura. |
| **Vercel** | Publicar la página (sección 7). |
| **pandoc + python-docx + Word** | Armar el informe con la misma carátula de nuestros trabajos anteriores. |

---

## 9. Decisiones que tomamos

| Decisión | Por qué |
|---|---|
| **PlantVillage** como dataset | Es abierto, es el que usaron Mohanty et al. (2016), ya citado en la PC3, y trae las fotos separadas por clase. |
| **Solo tomate, 5 clases** | El tomate tiene las enfermedades de "manchas" de la PC3 y suficientes fotos. Con 38 clases el entrenamiento en CPU tardaría horas. |
| **600 fotos por clase** | Clases balanceadas (la de menos fotos tiene 1000) y entrenamiento de pocos minutos en una laptop sin GPU. |
| **96×96 píxeles** | Las manchas todavía se ven y cada foto tiene ~7 veces menos píxeles que la original de 256×256. |
| **3 capas convolucionales pequeñas** | Suficiente para el problema; 613 797 pesos (2.4 MB): la página carga rápido. |
| **Aumento de datos + Dropout + EarlyStopping** | Evitar el overfitting y probar la conjetura C1. |
| **Prueba con hojas giradas y movidas** | Medir si la red aprendió la forma de la mancha o solo su posición (la gran conclusión de la PC3). |
| **Exportación con los scripts del profesor** | El conversor oficial `tensorflowjs` no instala bien con Keras 3; el profesor ya resolvió eso con `Exp_tfjs.py` + `Fix_json.py`. |
| **Arquitectura limpia** | Separar responsabilidades y que quede claro qué hace Python (entrenar) y qué hace JavaScript (mostrar). |
| **Reducir la foto en JavaScript igual que PIL** (`reducirComoPIL.js`) | Al principio la web y Python daban diagnósticos distintos para la misma foto: el navegador reduce las imágenes de otra forma que `PIL.Image.resize`. Replicamos el filtro de PIL y ahora los 10 ejemplos dan el mismo resultado en ambos. |
| **Información en fichas (pestañas)** | Para que la página no se vea amontonada: arriba el diagnóstico; abajo, en fichas, la red, resultados, conjeturas, enfermedades, datos y licencia, proceso y equipo. |
| **Sin base de datos** | No se guarda nada de los usuarios; todo pasa en su navegador. |
| **Semilla fija (42)** | Para que los resultados se puedan repetir. |

---

## 10. Datos y licencia

- **Dataset:** PlantVillage — Hughes, D. P. y Salathé, M. (2015); Mohanty, S. P., Hughes, D. P. y Salathé, M. (2016).
- **Repositorio original:** https://github.com/spMohanty/PlantVillage-Dataset (54 306 imágenes, 14 cultivos, 38 clases).
- **Licencia:** la versión publicada en Mendeley Data (https://data.mendeley.com/datasets/tywbtsjrjv/1, DOI
  10.17632/tywbtsjrjv.1) está bajo **CC0 1.0** (dominio público). La copia oficial en Hugging Face
  (`mohanty/PlantVillage`) indica **CC BY-SA 3.0**. Respetamos la condición más exigente: **citamos a los
  autores**, indicamos los cambios (reducción a 96×96 y selección de 5 clases) y **no redistribuimos el
  dataset**: el repositorio solo incluye 10 fotos de ejemplo para la página, con su origen anotado en
  `web/ejemplos/lista.json`.
- **Uso:** académico, sin fines de lucro. El modelo **no es un diagnóstico agronómico**: se entrenó con
  fotos de laboratorio (una hoja sobre fondo liso) y con fotos de campo su respuesta no es confiable.

## 11. Referencias

- Criollo Gonzales, P. A. (2026). *Introducción a la inteligencia artificial* [Diapositivas IIA01–IIA04 y códigos del curso]. Universidad Nacional de Piura.
- Hughes, D. P. y Salathé, M. (2015). An open access repository of images on plant health to enable the development of mobile disease diagnostics. *arXiv:1511.08060*. https://arxiv.org/abs/1511.08060
- Mohanty, S. P., Hughes, D. P. y Salathé, M. (2016). Using deep learning for image-based plant disease detection. *Frontiers in Plant Science, 7*, 1419. https://doi.org/10.3389/fpls.2016.01419
- Pandian, J. A. y Gopal, G. (2019). *Data for: Identification of plant leaf diseases using a 9-layer deep convolutional neural network* (Versión 1) [Conjunto de datos]. Mendeley Data. https://doi.org/10.17632/tywbtsjrjv.1
- Martin, R. C. (2017). *Clean architecture: A craftsman's guide to software structure and design*. Prentice Hall.
