# 1. Introducción {#s1}

Este trabajo es la **continuación de la Práctica Calificada 3 (PC3)**. En la PC3 resolvimos a mano el recorrido hacia adelante (*forward*) y la retropropagación (*backpropagation*) de una red neuronal convolucional mínima: un filtro de 2×2, una ReLU, un *max pooling* de 2×2 y una neurona de salida con sigmoide. Esa red miraba un pedacito de hoja de 5×5 píxeles y decía si tenía una **mancha** (hoja enferma) o solo una **nervadura** (hoja sana). Comprobamos las 10 derivadas con el gradiente numérico y con TensorFlow/Keras, y la red separó bien los dos parches.

Pero al final de la PC3 descubrimos algo incómodo: la red no había aprendido la *forma* de la mancha, sino *en qué lugar* estaba. Cuando movimos la misma mancha a otra esquina, la red dijo que la hoja estaba sana. A partir de eso escribimos **cuatro conjeturas**:

1. El problema no es el algoritmo, sino que faltan ejemplos variados; con aumento de datos la red aprendería la forma.
2. Un solo filtro de 2×2 no alcanza para diferenciar "bloque" de "línea"; con más filtros o con un filtro de 3×3 sí.
3. Un *pooling* global haría que la posición importe menos.
4. El sesgo de la convolución decide cuántas ventanas "mueren"; si es muy negativo, el filtro no aprende.

En la PC3 estas conjeturas se quedaron como ideas, porque con dos parches de 5×5 no se podían probar. En este trabajo final **las ponemos a prueba con una CNN real**. La construimos en Keras, capa por capa, igual que en las clases del curso (Criollo, 2026). La entrenamos con **fotos reales de hojas de tomate** del conjunto de datos abierto **PlantVillage** (Hughes y Salathé, 2015), el mismo que usaron Mohanty et al. (2016), a quienes ya citamos en la PC3. La red distingue cinco clases: hoja sana y cuatro enfermedades con manchas (mancha bacteriana, tizón temprano, tizón tardío y septoriosis).

Además del entrenamiento en Python, la red se exportó a **TensorFlow.js** con los scripts que nos dio el profesor (`Exp_tfjs.py` y `Fix_json.py`), como en el ejemplo `digitosweb` de clase, y se publicó en una página web que cualquiera puede usar desde el navegador o el celular:

**https://cnn-hojas-plantvillage.vercel.app**

Todo el código está en **https://github.com/luisfelixgs/cnn-hojas-plantvillage**, ordenado con **arquitectura limpia** para que se vea claro qué parte está en Python (la que aprende) y qué parte está en JavaScript (la que solo muestra). No usamos YOLO, modelos preentrenados ni plantillas: solo lo que se vio en el curso.

```{=openxml}
<w:p><w:r><w:br w:type="page"/></w:r></w:p>
```

# 2. Objetivos {#s2}

## 2.1. Objetivo general {#s2-1}

Construir, entrenar y publicar una red neuronal convolucional en Keras que diagnostique hojas de tomate a partir de fotos reales de PlantVillage, y usarla para poner a prueba las cuatro conjeturas que planteamos en la Práctica Calificada 3.

## 2.2. Objetivos específicos {#s2-2}

- Documentar paso a paso de dónde se obtiene PlantVillage, cómo se descargó y bajo qué licencia se puede usar.
- Preparar los datos con las herramientas del curso: NumPy, Pandas, `train_test_split` y `OneHotEncoder` de scikit-learn, y normalización Min-Max.
- Diseñar y entrenar una CNN con `Sequential`, `Conv2D`, `MaxPooling2D`, `Flatten`, `Dropout` y `Dense`, y evaluarla con datos que nunca vio.
- Diseñar 13 experimentos para confirmar o rechazar cada una de las cuatro conjeturas de la PC3.
- Exportar el modelo a TensorFlow.js con los scripts del profesor y publicarlo en una página web en Vercel.
- Organizar el código con arquitectura limpia, separando Python y JavaScript.

# 3. Marco teórico {#s3}

## 3.1. De la red de la PC3 a una CNN real {#s3-1}

En la PC3 la red tenía 10 pesos y veía una imagen de 5×5 en escala de grises. Una CNN real hace exactamente las mismas operaciones, pero repetidas muchas veces: varias capas convolucionales, cada una con decenas de filtros, que trabajan sobre fotos a color (tres canales: rojo, verde y azul). Las fórmulas del *forward* y del *backpropagation* son las mismas que dedujimos a mano; la diferencia es que Keras las aplica automáticamente a cientos de miles de pesos (Goodfellow et al., 2016).

## 3.2. Las capas que usamos {#s3-2}

**Convolución (`Conv2D`).** Un filtro pequeño (por ejemplo, de 3×3) recorre la imagen y en cada posición multiplica sus pesos por los píxeles que tiene debajo, suma todo y le agrega un sesgo. Como el filtro usa **los mismos pesos en todas las posiciones**, la red necesita muy pocos pesos y reacciona igual ante una mancha esté donde esté (LeCun et al., 1998). Con `padding="same"` se rellena el borde para que la salida tenga el mismo alto y ancho que la entrada.

**ReLU.** Deja pasar los valores positivos y convierte en cero los negativos: $\mathrm{ReLU}(z) = \max(0, z)$. En la PC3 vimos que donde la ReLU da cero, la derivada también es cero, y esa parte de la imagen no aprende.

**Max pooling.** Divide el mapa en ventanas (de 2×2) y se queda con el máximo de cada una. Reduce el tamaño a la mitad y no tiene pesos.

**Pooling global (`GlobalMaxPooling2D`).** Se queda con un **solo máximo por filtro** de todo el mapa. La red sabe *cuánto* reaccionó el filtro, pero no *dónde*. Es la idea de la Conjetura 3.

**Aplanado y capa densa.** `Flatten` pone todos los valores en un vector y `Dense` es una capa de neuronas como las de la red simple del curso.

**Dropout.** Durante el entrenamiento apaga al azar una parte de las neuronas (40 % en nuestra red), para que la red no dependa de unas pocas y no memorice los datos (Srivastava et al., 2014).

**Softmax y entropía cruzada.** La capa de salida tiene 5 neuronas con Softmax, que convierte sus valores en probabilidades que suman 1. La pérdida es la entropía cruzada categórica, la misma que vimos en clase con SoftMax: $L = -\sum_k O_k \ln(Y_k)$, donde $O$ es la etiqueta en One-Hot.

## 3.3. Sobreajuste, aumento de datos y parada temprana {#s3-3}

Una red sobreajustada aprende de memoria los datos de entrenamiento y falla con datos nuevos (diapositiva IIA04). Usamos tres defensas:

- **Aumento de datos:** antes de cada época, cada foto de entrenamiento se voltea, se gira hasta 36°, se mueve hasta 15 % y se acerca hasta 10 % al azar. La red nunca ve dos veces exactamente la misma foto, así que no puede apoyarse en la posición de la mancha. Es la idea de la Conjetura 1.
- **Dropout**, explicado arriba.
- **EarlyStopping:** se detiene el entrenamiento cuando la pérdida de validación no mejora durante 8 épocas, y se recuperan los pesos de la mejor época.

## 3.4. Cómo se mide un clasificador {#s3-4}

- **Exactitud (*accuracy*):** fracción de fotos bien clasificadas.
- **Matriz de confusión:** tabla donde cada fila es la clase real y cada columna la clase que dijo la red. Lo ideal es que todo caiga en la diagonal.
- **Precisión:** de las fotos que la red llamó "clase k", cuántas lo eran de verdad.
- **Sensibilidad (*recall*):** de las fotos que eran "clase k", cuántas encontró la red.
- **F1:** media armónica de precisión y sensibilidad.

## 3.5. Arquitectura limpia {#s3-5}

La arquitectura limpia (*Clean Architecture*) ordena el código en capas concéntricas (Martin, 2017). En el centro está el **dominio** (las ideas del problema: las clases de hoja, qué es un diagnóstico); alrededor, la **aplicación** (los casos de uso: preparar datos, entrenar, probar conjeturas); afuera, la **infraestructura** (las librerías concretas: Keras, PIL, Matplotlib) y la **presentación** (lo que se ejecuta o se ve). La regla es que **una capa solo conoce a las de adentro**. Los casos de uso no importan Keras: reciben un "clasificador" que cumple un contrato (un *puerto*). Si mañana se cambiara Keras por otra librería, solo cambiaría un archivo.

## 3.6. TensorFlow.js y Vercel {#s3-6}

**TensorFlow.js** es la versión de TensorFlow que funciona en el navegador. Puede cargar un modelo entrenado en Python (un `model.json` con la arquitectura y un archivo `.bin` con los pesos) y hacer el *forward* en la computadora o el celular del visitante. Así lo hizo el profesor en `digitosweb`.

**Vercel** es un servicio de alojamiento web (*hosting*). Toma una carpeta con archivos HTML, CSS y JavaScript y la publica en internet con una dirección `https://…vercel.app` y con HTTPS. Para proyectos académicos es gratuito y no hace falta configurar un servidor. Como nuestra página no tiene base de datos (la red se ejecuta en el navegador), es justo el tipo de página que Vercel publica.

```{=openxml}
<w:p><w:r><w:br w:type="page"/></w:r></w:p>
```

# 4. El conjunto de datos PlantVillage {#s4}

## 4.1. ¿Qué es PlantVillage? {#s4-1}

PlantVillage es un repositorio abierto de fotos de hojas creado por Hughes y Salathé (2015) en la Universidad Estatal de Pensilvania. Tiene **54 306 fotos** de hojas sanas y enfermas de **14 cultivos**, separadas en **38 clases**. Cada foto muestra **una sola hoja sobre un fondo liso**, tomada en condiciones controladas. Mohanty et al. (2016) lo usaron para entrenar CNN y lograron más del 99 % de exactitud, aunque con fotos de campo la exactitud bajaba a cerca del 31 %, algo que ya comentamos en la PC3.

Lo elegimos porque es **abierto**, porque las fotos ya vienen **separadas por clase en carpetas** (no hay que etiquetar nada) y porque el tomate tiene justamente las enfermedades de "manchas" que estudiamos en la PC3.

## 4.2. Dónde se obtiene: paso a paso {#s4-2}

Las páginas de origen están en inglés. Para el informe las abrimos con **Google Traductor** (que traduce la página completa al español), y así lo indicamos en cada figura.

**Paso 1. Repositorio original en GitHub.** Los autores publicaron las fotos en el repositorio `spMohanty/PlantVillage-Dataset`. Allí está la carpeta `raw`, con tres versiones de las fotos: `color`, `grayscale` y `segmented`. Usamos `color`.

::: {custom-style="Rotulo"}
**Figura 1**
:::

::: {custom-style="RotuloTitulo"}
*Repositorio de PlantVillage en GitHub*
:::

![](img/cap_01_github_plantvillage.png){width=100%}

::: {custom-style="Nota"}
*Nota.* Captura de https://github.com/spMohanty/PlantVillage-Dataset. Página original en inglés, traducida al español con Google Traductor.
:::

**Paso 2. La carpeta `raw/color`.** Dentro hay una carpeta por clase, con el nombre `Cultivo___Enfermedad`. Las cinco que usamos son `Tomato___healthy`, `Tomato___Bacterial_spot`, `Tomato___Early_blight`, `Tomato___Late_blight` y `Tomato___Septoria_leaf_spot`.

::: {custom-style="Rotulo"}
**Figura 2**
:::

::: {custom-style="RotuloTitulo"}
*Carpetas de clases dentro de raw/color*
:::

![](img/cap_02_github_raw_color.png){width=100%}

::: {custom-style="Nota"}
*Nota.* Captura de https://github.com/spMohanty/PlantVillage-Dataset/tree/master/raw/color. Página original en inglés, traducida al español con Google Traductor.
:::

**Paso 3. Descarga solo de las carpetas de tomate.** El repositorio completo pesa cerca de 2 GB, pero solo necesitábamos 5 carpetas. Con Git se puede descargar solo una parte (*sparse checkout*): primero se clona sin bajar archivos y luego se indica qué carpetas se quieren. Así descargamos **152 MB** con **8398 fotos**.

::: {custom-style="Rotulo"}
**Figura 3**
:::

::: {custom-style="RotuloTitulo"}
*Comandos de descarga y cantidad de fotos por clase*
:::

![](img/ter_00_descarga.png){width=100%}

::: {custom-style="Nota"}
*Nota.* Elaboración propia, con los comandos que ejecutamos en Git Bash.
:::

> No funciona como YOLO o Roboflow: no hay que subir nada a Google Colab ni descargar un `.zip` con un modelo `.pt` ya entrenado. Se descargan las **fotos crudas**; nuestro script de Python las prepara y Keras genera el modelo (`.keras` y `.h5`).

**Paso 4. La publicación en Mendeley Data y su licencia.** El mismo conjunto, en la versión publicada por Pandian y Gopal (2019), está en Mendeley Data con DOI y con licencia **CC0 1.0**. Es la versión que usa el catálogo oficial de TensorFlow Datasets.

::: {custom-style="Rotulo"}
**Figura 4**
:::

::: {custom-style="RotuloTitulo"}
*Página del conjunto de datos en Mendeley Data*
:::

![](img/cap_03_mendeley_licencia.png){width=100%}

::: {custom-style="Nota"}
*Nota.* Captura de https://data.mendeley.com/datasets/tywbtsjrjv/1. Página original en inglés, traducida al español con Google Traductor. El fondo se ve gris porque la página muestra su aviso de cookies, que no aceptamos.
:::

::: {custom-style="Rotulo"}
**Figura 5**
:::

::: {custom-style="RotuloTitulo"}
*Licencia CC0 1.0 indicada en Mendeley Data*
:::

![](img/cap_03b_mendeley_cc0.png){width=80%}

::: {custom-style="Nota"}
*Nota.* Ampliación de la Figura 4, sección "licencia".
:::

**Paso 5. Otras copias del conjunto.** También revisamos la copia de los autores en Hugging Face, que indica la licencia **CC BY-SA 3.0**, y la ficha del catálogo de TensorFlow Datasets, que indica de dónde sacó las fotos.

::: {custom-style="Rotulo"}
**Figura 6**
:::

::: {custom-style="RotuloTitulo"}
*Copia de PlantVillage en Hugging Face, con licencia CC BY-SA 3.0*
:::

![](img/cap_04_huggingface.png){width=100%}

::: {custom-style="Nota"}
*Nota.* Captura de https://huggingface.co/datasets/mohanty/PlantVillage. Página original en inglés, traducida al español con Google Traductor.
:::

::: {custom-style="Rotulo"}
**Figura 7**
:::

::: {custom-style="RotuloTitulo"}
*Ficha de PlantVillage en el catálogo de TensorFlow Datasets*
:::

![](img/cap_06_tfds.png){width=100%}

::: {custom-style="Nota"}
*Nota.* Captura de https://www.tensorflow.org/datasets/catalog/plant_village. Página original en inglés, traducida al español con Google Traductor (el traductor también tradujo el nombre técnico `plant_village` como "aldea_de_plantas").
:::

::: {custom-style="Rotulo"}
**Figura 8**
:::

::: {custom-style="RotuloTitulo"}
*Artículo de Mohanty et al. (2016) que usó PlantVillage*
:::

![](img/cap_05_articulo_mohanty.png){width=100%}

::: {custom-style="Nota"}
*Nota.* Captura de https://doi.org/10.3389/fpls.2016.01419. Página original en inglés, traducida al español con Google Traductor.
:::

## 4.3. Licencia y uso que le damos {#s4-3}

::: {custom-style="Rotulo"}
**Tabla 1**
:::

::: {custom-style="RotuloTitulo"}
*Fuentes de PlantVillage revisadas y su licencia*
:::

| Fuente | Qué es | Licencia |
|---|---|---|
| GitHub `spMohanty/PlantVillage-Dataset` | Repositorio original de los autores; de aquí descargamos las fotos | No la indica en el repositorio |
| Mendeley Data (DOI 10.17632/tywbtsjrjv.1) | Publicación del conjunto, usada por TensorFlow Datasets | CC0 1.0 (dominio público) |
| Hugging Face `mohanty/PlantVillage` | Copia publicada por los autores | CC BY-SA 3.0 |

::: {custom-style="Nota"}
*Nota.* Elaboración propia a partir de las Figuras 1 a 7.
:::

Como las fuentes no dicen lo mismo, **respetamos la licencia más exigente (CC BY-SA 3.0)**:

- **Citamos a los autores** en el informe, en el README y en la página web (Hughes y Salathé, 2015; Mohanty et al., 2016; Pandian y Gopal, 2019).
- **Indicamos los cambios** que hicimos: elegimos 5 clases de tomate, tomamos 600 fotos por clase y las redujimos a 96×96 píxeles.
- **No redistribuimos el conjunto de datos.** El repositorio de GitHub no incluye las fotos (la carpeta `datos/` está excluida); quien quiera repetir el trabajo las descarga de la fuente original con los comandos de la Figura 3. Solo incluimos **10 fotos de ejemplo** para la página web, cada una con su archivo de origen anotado en `web/ejemplos/lista.json`.
- El uso es **académico y sin fines de lucro**.

## 4.4. Las cinco clases de tomate {#s4-4}

::: {custom-style="Rotulo"}
**Tabla 2**
:::

::: {custom-style="RotuloTitulo"}
*Clases usadas y fotos disponibles en PlantVillage*
:::

| Etiqueta | Carpeta en PlantVillage | En español | Fotos disponibles | Fotos usadas |
|---:|---|---|---:|---:|
| 0 | `Tomato___healthy` | Sana | 1591 | 600 |
| 1 | `Tomato___Bacterial_spot` | Mancha bacteriana | 2127 | 600 |
| 2 | `Tomato___Early_blight` | Tizón temprano | 1000 | 600 |
| 3 | `Tomato___Late_blight` | Tizón tardío | 1909 | 600 |
| 4 | `Tomato___Septoria_leaf_spot` | Septoriosis | 1771 | 600 |
| | | **Total** | **8398** | **3000** |

::: {custom-style="Nota"}
*Nota.* Elaboración propia. Tomamos 600 fotos al azar de cada clase (semilla 42) para que las clases queden balanceadas y el entrenamiento en una laptop sin GPU dure pocos minutos.
:::

::: {custom-style="Rotulo"}
**Figura 9**
:::

::: {custom-style="RotuloTitulo"}
*25 fotos al azar del conjunto preparado (96×96 píxeles)*
:::

![](../resultados/ejemplos_dataset.png){width=88%}

::: {custom-style="Nota"}
*Nota.* Generada por `01_preparar_datos.py`, igual que el ejemplo de MNIST de clase.
:::

```{=openxml}
<w:p><w:r><w:br w:type="page"/></w:r></w:p>
```

# 5. Metodología {#s5}

## 5.1. Herramientas {#s5-1}

::: {custom-style="Rotulo"}
**Tabla 3**
:::

::: {custom-style="RotuloTitulo"}
*Herramientas usadas y por qué*
:::

| Herramienta | Para qué | Por qué |
|---|---|---|
| Python 3 + TensorFlow/Keras | Crear y entrenar todas las redes | Es el framework de la diapositiva IIA04 y de `digitos.py` y `mnist.py` |
| NumPy y Pandas | Imágenes como matrices; tablas de índice, historial y conjeturas | Vistos en clase (`NUMPY.docx`, `Pandas.docx`) |
| scikit-learn | `train_test_split` (70/15/15) y `OneHotEncoder` | Diapositiva IIA04 |
| Matplotlib | Curvas, matriz de confusión, mapas de características | Como en los códigos de clase |
| Pillow (PIL) | Abrir y reducir las fotos | La usa `lienzo.py` del profesor |
| tkinter | Aplicación de escritorio | Como `digitos.py` y `lienzo.py` |
| h5py | Leer el `.h5` para exportarlo | Lo usa `Exp_tfjs.py` del profesor |
| TensorFlow.js + HTML/CSS/JS | Página web que usa la red | Como `digitosweb` del profesor |
| Git y GitHub | Descargar el dataset y publicar el código | Para que el profesor pueda descargarlo |
| Vercel | Publicar la página | Gratis, con HTTPS y sin servidor propio |
| Visual Studio Code | Editar el código | Editor que usamos siempre |
| Claude Code y la *skill* `impeccable` | Asistente de programación con IA; guía de diseño de la página | Apoyo para escribir, revisar y documentar; todo lo ejecutamos y revisamos nosotros |
| Google Chrome y Google Traductor | Probar la página, tomar capturas y traducir las páginas en inglés | Para que el informe quede todo en español |

::: {custom-style="Nota"}
*Nota.* Elaboración propia.
:::

## 5.2. Arquitectura del código {#s5-2}

El proyecto tiene dos partes que solo "conversan" por archivos:

- **Python** es el 100 % del aprendizaje: prepara los datos, entrena, evalúa, prueba las conjeturas y exporta. Está escrito con el mismo estilo de los códigos de clase.
- **JavaScript** no aprende nada: carga los pesos que Python entrenó y hace solo el *forward*.
- El **contrato** entre los dos es la carpeta `web/modelo/` (`model.json`, `group1-shard1of1.bin`, `clases.json` y `metricas.json`).

Las dos partes siguen la misma arquitectura limpia, con las carpetas `dominio`, `aplicacion`, `infraestructura` y `presentacion`.

::: {custom-style="Rotulo"}
**Figura 10**
:::

::: {custom-style="RotuloTitulo"}
*Estructura de carpetas del código en Python y en JavaScript*
:::

![](img/ter_04_arbol.png){width=85%}

::: {custom-style="Nota"}
*Nota.* Elaboración propia.
:::

En el dominio están los **puertos**: contratos que dicen *qué* debe hacer cada pieza sin decir *cómo*. Por ejemplo, el caso de uso de entrenamiento pide un `Clasificador` con los métodos `entrenar`, `evaluar` y `predecir`, y no sabe que por dentro hay Keras.

::: {custom-style="Rotulo"}
**Figura 11**
:::

::: {custom-style="RotuloTitulo"}
*Puertos (contratos) del dominio*
:::

![](img/cod_08_puertos.png){width=90%}

::: {custom-style="Nota"}
*Nota.* Archivo `python/dominio/puertos.py`.
:::

Los scripts que se ejecutan están en `python/presentacion/` y van numerados en orden:

::: {custom-style="Rotulo"}
**Tabla 4**
:::

::: {custom-style="RotuloTitulo"}
*Pasos del proyecto*
:::

| Script | Qué hace | Tiempo en CPU |
|---|---|---:|
| `01_preparar_datos.py` | Elige 600 fotos por clase, las reduce a 96×96 y las guarda en un `.npz` | ~1 min |
| `02_entrenar.py` | Entrena la CNN final y la evalúa | ~5 min |
| `02b_evaluar.py` | Vuelve a evaluar el modelo guardado, sin reentrenar | segundos |
| `03_conjeturas.py` | Ejecuta los 13 experimentos de las conjeturas | ~15 min |
| `04_mapas_caracteristicas.py` | Dibuja los mapas de características y los filtros | segundos |
| `05_exportar_web.py` | Exporta el modelo a TensorFlow.js y prepara la página | segundos |
| `app_escritorio.py` | Aplicación tkinter para diagnosticar cualquier foto | — |

::: {custom-style="Nota"}
*Nota.* Elaboración propia. Cada paso guarda su salida en `resultados/log_0X.txt`.
:::

## 5.3. Preparación de los datos {#s5-3}

El script `01` lee las fotos con PIL, las reduce de 256×256 a **96×96 píxeles** con interpolación bilineal y las guarda en una matriz $X$ de forma $(3000, 96, 96, 3)$ y un vector de etiquetas $y$. Elegimos 96×96 porque las manchas todavía se ven y cada foto tiene 7 veces menos píxeles que la original.

::: {custom-style="Rotulo"}
**Figura 12**
:::

::: {custom-style="RotuloTitulo"}
*Salida del paso 1*
:::

![](img/ter_01_preparar.png){width=95%}

::: {custom-style="Nota"}
*Nota.* Salida de `python 01_preparar_datos.py`.
:::

Luego, como en la diapositiva IIA04, los datos se dividen con `train_test_split` en **70 % entrenamiento (2100 fotos), 15 % validación (450) y 15 % prueba (450)**, de forma estratificada (cada parte tiene la misma cantidad de fotos de cada clase). Las etiquetas pasan a One-Hot con `OneHotEncoder` y los píxeles se normalizan con Min-Max dividiendo entre 255.

::: {custom-style="Rotulo"}
**Figura 13**
:::

::: {custom-style="RotuloTitulo"}
*División de los datos, One-Hot y normalización*
:::

![](img/cod_03_almacen_npz.png){width=100%}

::: {custom-style="Nota"}
*Nota.* Archivo `python/infraestructura/almacen_npz.py`.
:::

Para medir si la red aprendió la forma o la posición (la gran conclusión de la PC3), preparamos además una **prueba de robustez**: las mismas 450 fotos de prueba, pero **giradas ±35° y movidas 18 %** al azar. La red nunca ve estas fotos durante el entrenamiento.

## 5.4. La red neuronal {#s5-4}

::: {custom-style="Rotulo"}
**Tabla 5**
:::

::: {custom-style="RotuloTitulo"}
*Capas de la CNN final*
:::

| Capa | Operación | Salida | Pesos |
|---|---|---:|---:|
| Entrada | Foto RGB dividida entre 255 | 96×96×3 | 0 |
| conv1 | 16 filtros 3×3 + ReLU | 96×96×16 | 448 |
| pool1 | Max pooling 2×2 | 48×48×16 | 0 |
| conv2 | 32 filtros 3×3 + ReLU | 48×48×32 | 4 640 |
| pool2 | Max pooling 2×2 | 24×24×32 | 0 |
| conv3 | 64 filtros 3×3 + ReLU | 24×24×64 | 18 496 |
| pool3 | Max pooling 2×2 | 12×12×64 | 0 |
| aplanado | Flatten | 9 216 | 0 |
| dropout | Apaga el 40 % al entrenar | 9 216 | 0 |
| densa | 64 neuronas + ReLU | 64 | 589 888 |
| salida | 5 neuronas + Softmax | 5 | 325 |
| | | **Total** | **613 797** |

::: {custom-style="Nota"}
*Nota.* Elaboración propia. Los pesos de `conv1` son $3\times3\times3\times16 + 16 = 448$: cada uno de los 16 filtros tiene 3×3 pesos por cada uno de los 3 canales, más su sesgo. Es la misma cuenta de la PC3 ($2\times2 + 1 = 5$), pero con más filtros y canales.
:::

::: {custom-style="Rotulo"}
**Figura 14**
:::

::: {custom-style="RotuloTitulo"}
*Definición de las redes en Keras*
:::

![](img/cod_01_crear_cnn.png){width=100%}

::: {custom-style="Nota"}
*Nota.* Archivo `python/infraestructura/redes_keras.py`. `crear_aumento` es el aumento de datos, `crear_cnn` la red final y `crear_red_mini` la red de una sola convolución, parecida a la de la PC3, que usamos en las conjeturas 2, 3 y 4.
:::

::: {custom-style="Rotulo"}
**Figura 15**
:::

::: {custom-style="RotuloTitulo"}
*Resumen de la red que muestra Keras*
:::

![](img/ter_02a_resumen.png){width=95%}

::: {custom-style="Nota"}
*Nota.* Salida de `model.summary()` al ejecutar `python 02_entrenar.py`.
:::

## 5.5. Entrenamiento {#s5-5}

La red se compila con el optimizador **Adam** (tasa 0.001) y la pérdida **entropía cruzada categórica**, y se entrena con `fit` en lotes de 32 fotos, hasta 60 épocas, con aumento de datos y `EarlyStopping`. Fijamos la semilla 42 para que los resultados se puedan repetir.

::: {custom-style="Rotulo"}
**Figura 16**
:::

::: {custom-style="RotuloTitulo"}
*Clase que envuelve a Keras: compilar, entrenar, evaluar, predecir y guardar*
:::

![](img/cod_02_clasificador_keras.png){width=100%}

::: {custom-style="Nota"}
*Nota.* Archivo `python/infraestructura/redes_keras.py`. Es la única clase que usa Keras directamente; los casos de uso solo la conocen a través del puerto `Clasificador`.
:::

## 5.6. Diseño de los experimentos de las conjeturas {#s5-6}

Para cada conjetura entrenamos redes que solo se diferencian en lo que la conjetura dice que importa, con los mismos datos y la misma semilla. Las conjeturas 2, 3 y 4 usan una red "mini" de **una sola convolución**, como la de la PC3, entrenada 15 épocas; la Conjetura 1 usa la CNN completa, entrenada 30 épocas.

::: {custom-style="Rotulo"}
**Tabla 6**
:::

::: {custom-style="RotuloTitulo"}
*Experimentos diseñados para cada conjetura*
:::

| Conjetura | Qué se compara | Qué se mide |
|---|---|---|
| C1 | CNN sin aumento de datos contra CNN con aumento de datos | Exactitud con las hojas de prueba normales y con las giradas/movidas |
| C2 | Red de una convolución con 1, 8 y 32 filtros, de 2×2 y de 3×3 (6 redes) | Exactitud de entrenamiento y de prueba |
| C3 | `MaxPooling2D` 2×2 + `Flatten` contra `GlobalMaxPooling2D` | Exactitud normal y con hojas giradas/movidas |
| C4 | Sesgo inicial de la convolución $b_1 = 0$, $-0.5$ y $-3$ | % de ReLU en cero, % de filtros muertos y exactitud |

::: {custom-style="Nota"}
*Nota.* Elaboración propia. Un filtro está "muerto" si su ReLU da cero en **todas** las posiciones de **todas** las fotos de prueba: no deja pasar ninguna derivada y no puede aprender.
:::

::: {custom-style="Rotulo"}
**Figura 17**
:::

::: {custom-style="RotuloTitulo"}
*Caso de uso que ejecuta los experimentos*
:::

![](img/cod_06_conjeturas.png){width=100%}

::: {custom-style="Nota"}
*Nota.* Archivo `python/aplicacion/probar_conjeturas.py`. Las líneas 26 a 28 miden las ReLU en cero y los filtros muertos con las activaciones de `conv1`.
:::

```{=openxml}
<w:p><w:r><w:br w:type="page"/></w:r></w:p>
```

# 6. Resultados de la CNN {#s6}

## 6.1. Entrenamiento {#s6-1}

El entrenamiento se detuvo solo en la **época 45**, porque la pérdida de validación llevaba 8 épocas sin mejorar, y Keras recuperó los pesos de la **época 37**, la mejor.

::: {custom-style="Rotulo"}
**Figura 18**
:::

::: {custom-style="RotuloTitulo"}
*Primeras y últimas épocas del entrenamiento y evaluación final*
:::

![](img/ter_02b_entrenamiento.png){width=100%}

::: {custom-style="Nota"}
*Nota.* Salida de `python 02_entrenar.py` (se omiten las épocas 6 a 40).
:::

::: {custom-style="Rotulo"}
**Figura 19**
:::

::: {custom-style="RotuloTitulo"}
*Curvas de aprendizaje*
:::

![](../resultados/curvas_aprendizaje.png){width=100%}

::: {custom-style="Nota"}
*Nota.* Generada por `02_entrenar.py`. La exactitud de validación sigue de cerca a la de entrenamiento: gracias al aumento de datos y al *dropout* no hay sobreajuste fuerte. Al inicio la validación supera al entrenamiento porque el entrenamiento se mide con fotos aumentadas y con *dropout* activo, que son más difíciles.
:::

## 6.2. Evaluación con fotos que la red nunca vio {#s6-2}

Con las **450 fotos de prueba** la red acertó el **91.8 %** (pérdida 0.244). Con las **mismas fotos giradas y movidas** acertó el **90.7 %**: casi lo mismo. Es decir, a diferencia de la red de la PC3, **esta red no depende de la posición de la mancha**.

::: {custom-style="Rotulo"}
**Figura 20**
:::

::: {custom-style="RotuloTitulo"}
*Matriz de confusión con las 450 fotos de prueba*
:::

![](../resultados/matriz_confusion.png){width=75%}

::: {custom-style="Nota"}
*Nota.* Generada por `02b_evaluar.py`. Las filas son la clase real y las columnas la clase que predijo la red.
:::

::: {custom-style="Rotulo"}
**Tabla 7**
:::

::: {custom-style="RotuloTitulo"}
*Precisión, sensibilidad y F1 por clase*
:::

| Clase | Precisión | Sensibilidad | F1 | Fotos |
|---|---:|---:|---:|---:|
| Sana | 1.000 | 0.989 | 0.994 | 90 |
| Mancha bacteriana | 0.973 | 0.800 | 0.878 | 90 |
| Tizón temprano | 0.815 | 0.978 | 0.889 | 90 |
| Tizón tardío | 0.920 | 0.889 | 0.904 | 90 |
| Septoriosis | 0.913 | 0.933 | 0.923 | 90 |
| **Exactitud** | | | **0.918** | **450** |

::: {custom-style="Nota"}
*Nota.* Elaboración propia a partir de `resultados/reporte_clasificacion.txt`.
:::

Lo que muestra la matriz:

- **Las hojas sanas casi nunca se confunden** (89 de 90 bien; precisión 1.000): ninguna hoja enferma fue llamada sana en la prueba.
- **El error más común es mancha bacteriana → tizón temprano** (12 de 90). Las dos enfermedades producen manchas oscuras pequeñas con un halo amarillo, y a 96×96 píxeles se parecen mucho.
- **Tizón temprano tiene la precisión más baja (0.815)** porque recibe esos errores de las otras clases, aunque encuentra casi todos sus casos (sensibilidad 0.978).

## 6.3. Qué mira la red: mapas de características {#s6-3}

En la PC3 calculamos a mano el mapa que produce un filtro. Aquí le pedimos a Keras la salida de `conv1` (16 filtros) para una hoja con septoriosis.

::: {custom-style="Rotulo"}
**Figura 21**
:::

::: {custom-style="RotuloTitulo"}
*Mapas de características de conv1 para una hoja enferma*
:::

![](../resultados/mapas_conv1_enferma.png){width=100%}

::: {custom-style="Nota"}
*Nota.* Generada por `04_mapas_caracteristicas.py`. Los colores claros son valores altos después de la ReLU.
:::

Cada filtro aprendió algo distinto: unos marcan el **borde** de la hoja (filtros 1, 7, 13), otros el **fondo** (4 y 9), y otros se encienden justo en las **zonas amarillas y las manchas** (5, 8, 10 y 15). Los filtros 2 y 6 quedaron en cero para esta hoja: son como la "ventana muerta" de la PC3.

::: {custom-style="Rotulo"}
**Figura 22**
:::

::: {custom-style="RotuloTitulo"}
*Los 16 filtros de 3×3 que aprendió conv1*
:::

![](../resultados/filtros_conv1.png){width=90%}

::: {custom-style="Nota"}
*Nota.* Generada por `04_mapas_caracteristicas.py`. Cada filtro se dibuja como un pequeño parche de color de 3×3.
:::

```{=openxml}
<w:p><w:r><w:br w:type="page"/></w:r></w:p>
```

# 7. Las conjeturas de la PC3 puestas a prueba {#s7}

## 7.1. Conjetura 1: con aumento de datos la red aprende la forma {#s7-1}

*En la PC3:* "el problema no es el algoritmo, sino que faltan ejemplos variados […] si entrenáramos con manchas en distintas posiciones […] la red tendría que aprender la forma en el filtro".

::: {custom-style="Rotulo"}
**Tabla 8**
:::

::: {custom-style="RotuloTitulo"}
*Resultados de la Conjetura 1 (CNN completa, 30 épocas)*
:::

| Red | Entrenamiento | Prueba normal | Prueba girada/movida | Caída |
|---|---:|---:|---:|---:|
| Sin aumento de datos | 0.992 | 0.878 | 0.711 | −16.7 puntos |
| Con aumento de datos | 0.940 | 0.907 | 0.891 | −1.6 puntos |

::: {custom-style="Nota"}
*Nota.* Elaboración propia a partir de `resultados/conjeturas.csv`.
:::

::: {custom-style="Rotulo"}
**Figura 23**
:::

::: {custom-style="RotuloTitulo"}
*Efecto del aumento de datos*
:::

![](../resultados/conjetura1.png){width=85%}

::: {custom-style="Nota"}
*Nota.* Generada por `03_conjeturas.py`.
:::

Sin aumento de datos la red memoriza (99.2 % en entrenamiento) y, cuando giramos y movemos las hojas, **pierde casi 17 puntos**: le pasa lo mismo que a la red de la PC3. Con aumento de datos acierta menos en entrenamiento (porque las fotos siempre cambian), pero **acierta más en la prueba** y **casi no pierde nada** al mover las hojas.

**Veredicto: se confirma.** El algoritmo era el mismo; lo que cambió fueron los ejemplos.

## 7.2. Conjetura 2: un solo filtro de 2×2 no alcanza {#s7-2}

*En la PC3:* "un solo filtro de 2×2 no alcanza para diferenciar 'bloque' de 'línea' […] con dos filtros […] o con un filtro de 3×3, la red podría distinguir la forma".

::: {custom-style="Rotulo"}
**Tabla 9**
:::

::: {custom-style="RotuloTitulo"}
*Resultados de la Conjetura 2 (una sola convolución, 15 épocas)*
:::

| Filtros | Tamaño | Pesos | Entrenamiento | Prueba |
|---:|:---:|---:|---:|---:|
| 1 | 2×2 | 11 063 | 0.675 | 0.538 |
| 8 | 2×2 | 88 469 | 0.955 | 0.822 |
| 32 | 2×2 | 353 861 | 0.999 | 0.860 |
| 1 | 3×3 | 11 078 | 0.645 | 0.529 |
| 8 | 3×3 | 88 589 | 0.980 | 0.784 |
| 32 | 3×3 | 354 341 | 1.000 | 0.844 |

::: {custom-style="Nota"}
*Nota.* Elaboración propia a partir de `resultados/conjeturas.csv`. El azar con 5 clases sería 0.200.
:::

::: {custom-style="Rotulo"}
**Figura 24**
:::

::: {custom-style="RotuloTitulo"}
*Cantidad y tamaño de filtros*
:::

![](../resultados/conjetura2.png){width=100%}

::: {custom-style="Nota"}
*Nota.* Generada por `03_conjeturas.py`.
:::

Con **un solo filtro** la red no llega ni al 54 %, ni siquiera en entrenamiento (67 %): un filtro no alcanza para separar cinco clases. Con **8 filtros** la exactitud de prueba sube a 82 % y con **32 filtros** a 86 %. En cambio, **pasar de 2×2 a 3×3 no ayudó** en una red de una sola capa: con 8 y 32 filtros, el 3×3 quedó incluso un poco por debajo.

**Veredicto: se confirma en parte.** Más filtros sí ayudan mucho, como suponíamos. El tamaño del filtro, por sí solo, no: un filtro de 3×3 ve solo 1 píxel más por lado, y en fotos de 96×96 eso es poco. En la red final el "campo de visión" crece apilando tres capas de 3×3 con *pooling*, no agrandando el filtro.

## 7.3. Conjetura 3: el pooling global hace que la posición importe menos {#s7-3}

*En la PC3:* "si en vez de un max pooling de 2×2 usáramos un solo máximo de toda la matriz, la capa de salida ya no sabría en qué zona apareció la mancha […] aunque se pierda información de ubicación".

::: {custom-style="Rotulo"}
**Tabla 10**
:::

::: {custom-style="RotuloTitulo"}
*Resultados de la Conjetura 3 (8 filtros de 3×3, 15 épocas)*
:::

| Pooling | Pesos | Prueba normal | Prueba girada/movida | Diferencia |
|---|---:|---:|---:|---:|
| MaxPooling 2×2 + Flatten | 88 589 | 0.784 | 0.564 | −22.0 puntos |
| GlobalMaxPooling | 269 | 0.424 | 0.444 | +2.0 puntos |

::: {custom-style="Nota"}
*Nota.* Elaboración propia a partir de `resultados/conjeturas.csv`.
:::

::: {custom-style="Rotulo"}
**Figura 25**
:::

::: {custom-style="RotuloTitulo"}
*Max pooling 2×2 contra pooling global*
:::

![](../resultados/conjetura3.png){width=80%}

::: {custom-style="Nota"}
*Nota.* Generada por `03_conjeturas.py`.
:::

Con *max pooling* 2×2 la capa de salida recibe 47×47×8 valores, cada uno atado a una zona de la foto; cuando movemos la hoja, la exactitud **cae 22 puntos**. Con *pooling* global la capa de salida recibe solo **8 números** (el máximo de cada filtro) y ya no sabe dónde estaba nada: la exactitud **no cae** al mover la hoja (42.4 % → 44.4 %). Pero esos 8 números son muy poca información y la red se queda en 42 %.

**Veredicto: se confirma en parte.** La posición deja de importar, tal como dijimos; pero, con una sola capa, se pierde demasiada información. En la PC3 ya intuíamos este costo ("aunque se pierda información de ubicación").

## 7.4. Conjetura 4: un sesgo muy negativo mata las ReLU {#s7-4}

*En la PC3:* "si $b_1$ fuera muy negativo desde el inicio, todas las posiciones quedarían en cero, todas las $\delta$ serían cero y el filtro nunca aprendería".

::: {custom-style="Rotulo"}
**Tabla 11**
:::

::: {custom-style="RotuloTitulo"}
*Resultados de la Conjetura 4 (8 filtros de 3×3, 15 épocas)*
:::

| Sesgo inicial $b_1$ | ReLU en cero | Filtros muertos | Entrenamiento | Prueba |
|---:|---:|---:|---:|---:|
| 0 | 41.3 % | 0 de 8 (0 %) | 0.980 | 0.784 |
| −0.5 | 78.5 % | 4 de 8 (50 %) | 0.859 | 0.722 |
| −3 | 100.0 % | 8 de 8 (100 %) | 0.200 | 0.200 |

::: {custom-style="Nota"}
*Nota.* Elaboración propia a partir de `resultados/conjeturas.csv`. Las ReLU en cero se midieron después del entrenamiento.
:::

::: {custom-style="Rotulo"}
**Figura 26**
:::

::: {custom-style="RotuloTitulo"}
*Sesgo inicial y ReLU muertas*
:::

![](../resultados/conjetura4.png){width=80%}

::: {custom-style="Nota"}
*Nota.* Generada por `03_conjeturas.py`. La barra ocre es la fracción de ReLU en cero.
:::

Es exactamente lo que predijimos en la PC3. Con $b_1 = -3$ **todas** las ReLU quedan en cero desde el inicio, todas las derivadas que vuelven al filtro son cero y **la red nunca aprende**: se queda en 20 %, que es elegir al azar entre 5 clases. Con $b_1 = -0.5$ la mitad de los filtros muere y la exactitud baja a 72 %. Con $b_1 = 0$, el valor que Keras usa por defecto, no muere ningún filtro.

**Veredicto: se confirma.** Por eso los sesgos se inician en cero.

## 7.5. Resumen {#s7-5}

::: {custom-style="Rotulo"}
**Tabla 12**
:::

::: {custom-style="RotuloTitulo"}
*Veredicto de cada conjetura*
:::

| Conjetura de la PC3 | Veredicto | Evidencia principal |
|---|---|---|
| C1. Con aumento de datos la red aprende la forma | Se confirma | Al mover las hojas, cae 16.7 puntos sin aumento y solo 1.6 con aumento |
| C2. Un filtro de 2×2 no alcanza | Se confirma en parte | 1 filtro: 54 %; 32 filtros: 86 %. El 3×3 no superó al 2×2 |
| C3. El pooling global quita importancia a la posición | Se confirma en parte | No cae al mover la hoja (+2 puntos), pero la exactitud baja a 42 % |
| C4. Un sesgo muy negativo mata las ReLU | Se confirma | $b_1 = -3$: 100 % de ReLU en cero y 20 % de exactitud |

::: {custom-style="Nota"}
*Nota.* Elaboración propia.
:::

```{=openxml}
<w:p><w:r><w:br w:type="page"/></w:r></w:p>
```

# 8. La página web {#s8}

## 8.1. Exportación a TensorFlow.js {#s8-1}

El conversor oficial `tensorflowjs` no se instala bien con Keras 3. El profesor ya había resuelto ese problema con dos scripts: `Exp_tfjs.py`, que lee el `.h5` con `h5py` y escribe `model.json` y los pesos en un `.bin`, y `Fix_json.py`, que corrige el `model.json` para que TensorFlow.js lo acepte. Unimos su lógica en el adaptador `ExportadorTfjs`.

::: {custom-style="Rotulo"}
**Figura 27**
:::

::: {custom-style="RotuloTitulo"}
*Exportador basado en Exp_tfjs.py y Fix_json.py del profesor*
:::

![](img/cod_07_exportador.png){width=100%}

::: {custom-style="Nota"}
*Nota.* Archivo `python/infraestructura/exportador_tfjs.py`.
:::

Al exportar, el script también revisa las 10 fotos de ejemplo de la página y anota qué responde la red para cada una. Así la página puede avisar cuáles son errores reales.

::: {custom-style="Rotulo"}
**Figura 28**
:::

::: {custom-style="RotuloTitulo"}
*Salida del paso 5*
:::

![](img/ter_05_exportar.png){width=100%}

::: {custom-style="Nota"}
*Nota.* Salida de `python 05_exportar_web.py`. El modelo pesa 2398 KB.
:::

## 8.2. El código en JavaScript {#s8-2}

La parte web sigue las mismas capas. Solo un archivo usa TensorFlow.js (`clasificadorTfjs.js`) y solo uno toca el HTML (`vista.js`).

::: {custom-style="Rotulo"}
**Figura 29**
:::

::: {custom-style="RotuloTitulo"}
*Clasificador en el navegador con TensorFlow.js*
:::

![](img/cod_10_clasificador_tfjs.png){width=100%}

::: {custom-style="Nota"}
*Nota.* Archivo `web/src/infraestructura/clasificadorTfjs.js`. Carga `model.json`, convierte la foto en un tensor de 1×96×96×3 dividido entre 255 (igual que en Python) y llama a `predict`.
:::

## 8.3. Un problema que encontramos: la reducción de la foto {#s8-3}

Al probar la página, vimos que para la **misma foto** la web y Python daban **probabilidades distintas**, y a veces una clase distinta. La causa: el navegador reduce las imágenes de 256×256 a 96×96 con otro método que `PIL.Image.resize(..., BILINEAR)`, que usamos para entrenar. PIL, al reducir, promedia una zona de píxeles con un filtro triangular; el navegador no. Una red es sensible a esos detalles.

Lo resolvimos escribiendo en JavaScript **el mismo filtro de PIL** (`reducirComoPIL.js`). Después de eso, las 10 fotos de ejemplo dan el mismo resultado en Python y en la web.

::: {custom-style="Rotulo"}
**Figura 30**
:::

::: {custom-style="RotuloTitulo"}
*Reducción de la foto igual que PIL*
:::

![](img/cod_11_reducir_pil.png){width=100%}

::: {custom-style="Nota"}
*Nota.* Archivo `web/src/infraestructura/reducirComoPIL.js`.
:::

## 8.4. Diseño y uso de la página {#s8-4}

La página se diseñó como un **boletín técnico** de sanidad vegetal, con la *skill* de diseño `impeccable` para Claude Code. Arriba están el título, los integrantes, el docente y el enlace al código; luego la zona de análisis; y abajo, en **siete fichas (pestañas)**, la información: la red, los resultados, las conjeturas, las enfermedades, los datos y la licencia, el proceso y las herramientas, y el equipo. Así la página no se ve amontonada.

Para que el profesor pueda probarla rápido, **subimos nosotros 10 fotos de PlantVillage** que no se usaron para entrenar (dos por clase). También se puede subir cualquier foto, o tomarla con la cámara del celular.

::: {custom-style="Rotulo"}
**Figura 31**
:::

::: {custom-style="RotuloTitulo"}
*Página web con una muestra bien diagnosticada (PV-09, septoriosis)*
:::

![](img/cap_10_web_inicio.png){width=100%}

::: {custom-style="Nota"}
*Nota.* Captura de https://cnn-hojas-plantvillage.vercel.app/?muestra=9.
:::

La red se equivoca con **2 de las 10 fotos de ejemplo**: PV-03 (mancha bacteriana, la red dice "Sana" con 65.5 %) y PV-06 (tizón temprano, la red dice "Tizón tardío" con 88.1 %). Los mismos errores salen en Python. **No cambiamos esas fotos**: la página las marca con una ✕ y, al elegirlas, explica cuál es la clase real, para que se vea un error real de la red.

::: {custom-style="Rotulo"}
**Figura 32**
:::

::: {custom-style="RotuloTitulo"}
*Muestra con la que la red se equivoca (PV-03)*
:::

![](img/cap_18_web_error.png){width=100%}

::: {custom-style="Nota"}
*Nota.* Captura de https://cnn-hojas-plantvillage.vercel.app/?muestra=3. El aviso rojo indica la clase real según PlantVillage.
:::

::: {custom-style="Rotulo"}
**Figura 33**
:::

::: {custom-style="RotuloTitulo"}
*La página en un celular*
:::

![](img/cap_15_web_movil.png){width=45%}

::: {custom-style="Nota"}
*Nota.* Captura con una pantalla de 500 píxeles de ancho.
:::

::: {custom-style="Rotulo"}
**Figura 34**
:::

::: {custom-style="RotuloTitulo"}
*Ficha "Conjeturas de la PC3"*
:::

![](img/cap_12_web_conjeturas.png){width=100%}

::: {custom-style="Nota"}
*Nota.* Captura de https://cnn-hojas-plantvillage.vercel.app/#f-conjeturas (parte superior de la ficha).
:::

::: {custom-style="Rotulo"}
**Figura 35**
:::

::: {custom-style="RotuloTitulo"}
*Ficha "Datos y licencia"*
:::

![](img/cap_13_web_datos.png){width=100%}

::: {custom-style="Nota"}
*Nota.* Captura de https://cnn-hojas-plantvillage.vercel.app/#f-datos.
:::

::: {custom-style="Rotulo"}
**Figura 36**
:::

::: {custom-style="RotuloTitulo"}
*Ficha "Proceso y herramientas"*
:::

![](img/cap_14_web_proceso.png){width=100%}

::: {custom-style="Nota"}
*Nota.* Captura de https://cnn-hojas-plantvillage.vercel.app/#f-proceso.
:::

## 8.5. Publicación en GitHub y Vercel {#s8-5}

El código se subió a un repositorio público de GitHub con `git` y la herramienta `gh`. La página se publicó con la herramienta de línea de comandos de Vercel (`npx vercel --prod`). El archivo `vercel.json` le indica a Vercel que publique la carpeta `web/` tal cual, sin compilar nada. Cada vez que cambiamos algo, volvemos a ejecutar `npx vercel --prod` y en pocos segundos la página queda actualizada.

::: {custom-style="Rotulo"}
**Figura 37**
:::

::: {custom-style="RotuloTitulo"}
*Comandos de publicación en GitHub y Vercel*
:::

![](img/ter_06_publicar.png){width=100%}

::: {custom-style="Nota"}
*Nota.* Elaboración propia, con los comandos que ejecutamos y la dirección que devolvió Vercel.
:::

::: {custom-style="Rotulo"}
**Figura 38**
:::

::: {custom-style="RotuloTitulo"}
*Repositorio del proyecto en GitHub*
:::

![](img/cap_20_github_repo.png){width=100%}

::: {custom-style="Nota"}
*Nota.* Captura de https://github.com/luisfelixgs/cnn-hojas-plantvillage. El README explica cómo instalar y ejecutar el proyecto, qué es Vercel y por qué tomamos cada decisión.
:::

```{=openxml}
<w:p><w:r><w:br w:type="page"/></w:r></w:p>
```

# 9. Discusión y limitaciones {#s9}

**Los mismos problemas de la PC3, pero en grande.** Las cuatro conjeturas salieron de una red de 10 pesos y dos parches de 5×5. Con 3000 fotos reales y redes de hasta 600 000 pesos, dos se confirmaron por completo y dos en parte. Que una red tan pequeña nos haya llevado a predicciones correctas sobre una red real muestra que las fórmulas que dedujimos a mano son las mismas que usa Keras.

**Las conjeturas que se confirmaron en parte nos enseñaron más.** En la C2 suponíamos que el filtro de 3×3 sería mejor; no lo fue, porque lo que da "visión" a una CNN real es apilar capas. En la C3 suponíamos que el *pooling* global obligaría al filtro a diferenciar por sí mismo; lo hace, pero un solo filtro de una capa no puede. Por eso la red final combina las dos ideas: varias capas pequeñas con *max pooling* y aumento de datos.

**Limitaciones.**

- Las fotos de PlantVillage son de laboratorio: una hoja sobre fondo liso. Con fotos de campo (varias hojas, sombras, tierra) la red no es confiable, como también encontraron Mohanty et al. (2016). La página lo advierte.
- Usamos 5 clases y 600 fotos por clase para poder entrenar en una laptop sin GPU. Con las 38 clases y todas las fotos, la red necesitaría más capas y horas de entrenamiento.
- La confusión entre mancha bacteriana y tizón temprano sugiere que 96×96 píxeles es poco para separar manchas tan parecidas.
- Los experimentos se hicieron con una sola semilla; con varias semillas se podría saber cuánto varía cada resultado.
- El sello "Confiable" de la página solo indica que la probabilidad pasa del 60 %; no garantiza que la respuesta sea correcta (en PV-03 la red se equivoca con 65.5 %).

# 10. Conclusiones {#s10}

- Construimos una CNN de 613 797 pesos en Keras, solo con las herramientas del curso, que diagnostica hojas de tomate en 5 clases con **91.8 % de exactitud** en fotos que nunca vio, y **90.7 %** cuando esas fotos se giran y se mueven.
- Las cuatro conjeturas de la PC3 se pusieron a prueba con 13 experimentos: **C1 y C4 se confirmaron**, y **C2 y C3 se confirmaron en parte**.
- El aumento de datos resolvió el problema que encontramos en la PC3: sin él, la red pierde 16.7 puntos al mover las hojas; con él, solo 1.6. La red aprendió la forma de las manchas, no su posición.
- Un sesgo inicial muy negativo mata todas las ReLU y la red no aprende nada (20 %, el azar): las "ventanas muertas" que vimos a mano en la PC3 aparecen igual en una red real.
- Más filtros mejoran mucho la red (de 54 % a 86 %), pero agrandar el filtro de 2×2 a 3×3 no; y el *pooling* global quita importancia a la posición a costa de perder información.
- El modelo se exportó a TensorFlow.js con los scripts del profesor y se publicó en **https://cnn-hojas-plantvillage.vercel.app**, sin base de datos: la foto no sale del equipo del usuario. Para que la web y Python respondan igual, tuvimos que replicar en JavaScript la forma en que PIL reduce las fotos.
- Documentamos de dónde sale PlantVillage y respetamos su licencia más exigente (CC BY-SA 3.0): citamos a los autores, indicamos los cambios y no redistribuimos el conjunto.
- La arquitectura limpia dejó claro qué hace cada parte: Python aprende y JavaScript solo usa lo aprendido; se comunican únicamente por los archivos de `web/modelo/`.

```{=openxml}
<w:p><w:r><w:br w:type="page"/></w:r></w:p>
```

# Referencias {#ref}

::: {custom-style="Referencia"}
Criollo Gonzales, P. A. (2026). *Introducción a la inteligencia artificial* \[Diapositivas IIA01–IIA04 y códigos del curso: digitos.py, lienzo.py, digitosweb, Exp_tfjs.py, Fix_json.py\]. Universidad Nacional de Piura.

Goodfellow, I., Bengio, Y. y Courville, A. (2016). *Deep learning*. MIT Press. https://www.deeplearningbook.org

Hughes, D. P. y Salathé, M. (2015). *An open access repository of images on plant health to enable the development of mobile disease diagnostics*. arXiv. https://arxiv.org/abs/1511.08060

Hughes, D. P., Salathé, M. y Mohanty, S. P. (s. f.). *PlantVillage-Dataset* \[Repositorio de GitHub\]. Recuperado el 5 de diciembre de 2026, de https://github.com/spMohanty/PlantVillage-Dataset

LeCun, Y., Bottou, L., Bengio, Y. y Haffner, P. (1998). Gradient-based learning applied to document recognition. *Proceedings of the IEEE, 86*(11), 2278–2324. https://doi.org/10.1109/5.726791

Martin, R. C. (2017). *Clean architecture: A craftsman's guide to software structure and design*. Prentice Hall.

Mohanty, S. P. (s. f.). *PlantVillage* \[Conjunto de datos\]. Hugging Face. Licencia CC BY-SA 3.0. Recuperado el 5 de diciembre de 2026, de https://huggingface.co/datasets/mohanty/PlantVillage

Mohanty, S. P., Hughes, D. P. y Salathé, M. (2016). Using deep learning for image-based plant disease detection. *Frontiers in Plant Science, 7*, 1419. https://doi.org/10.3389/fpls.2016.01419

Pandian, J. A. y Gopal, G. (2019). *Data for: Identification of plant leaf diseases using a 9-layer deep convolutional neural network* (Versión 1) \[Conjunto de datos\]. Mendeley Data. Licencia CC0 1.0. https://doi.org/10.17632/tywbtsjrjv.1

Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I. y Salakhutdinov, R. (2014). Dropout: A simple way to prevent neural networks from overfitting. *Journal of Machine Learning Research, 15*, 1929–1958.

TensorFlow. (s. f.). *plant_village* \[Catálogo de TensorFlow Datasets\]. Recuperado el 5 de diciembre de 2026, de https://www.tensorflow.org/datasets/catalog/plant_village
:::
