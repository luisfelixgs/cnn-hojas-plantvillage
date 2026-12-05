# CAPA DE INFRAESTRUCTURA: las redes neuronales con Keras (igual que en clase:
# Sequential -> compile -> fit -> evaluate -> predict -> save / load_model).
import numpy as np
import tensorflow as tf
import keras
from keras.models import Sequential, Model, load_model                         # type: ignore
from keras.layers import Input, Conv2D, MaxPooling2D, Flatten, Dense, Dropout  # type: ignore
from keras.layers import GlobalMaxPooling2D                                    # type: ignore
from keras.layers import RandomFlip, RandomRotation, RandomTranslation, RandomZoom  # type: ignore
from keras.initializers import Constant                                        # type: ignore
from keras.callbacks import EarlyStopping                                      # type: ignore
from dominio.puertos import Clasificador
from dominio.hoja import CLASES


def crear_aumento():
    """Aumento de datos (Conjetura 1 de la PC3): voltear, girar, mover y acercar las hojas."""
    return Sequential([
        RandomFlip("horizontal_and_vertical"),
        RandomRotation(0.10),
        RandomTranslation(0.15, 0.15, fill_mode="reflect"),
        RandomZoom(0.10, fill_mode="reflect"),
    ], name="aumento")


def crear_cnn():
    """Red final: Conv -> ReLU -> MaxPool (x3) -> Flatten -> Dropout -> Dense -> Softmax."""
    return Sequential([
        Input(shape=(96, 96, 3)),
        Conv2D(16, (3, 3), activation="relu", padding="same", name="conv1"),
        MaxPooling2D((2, 2), name="pool1"),                  # 96 -> 48
        Conv2D(32, (3, 3), activation="relu", padding="same", name="conv2"),
        MaxPooling2D((2, 2), name="pool2"),                  # 48 -> 24
        Conv2D(64, (3, 3), activation="relu", padding="same", name="conv3"),
        MaxPooling2D((2, 2), name="pool3"),                  # 24 -> 12
        Flatten(name="aplanado"),                             # 12*12*64 = 9216
        Dropout(0.4, name="dropout"),
        Dense(64, activation="relu", name="densa"),
        Dense(len(CLASES), activation="softmax", name="salida"),
    ], name="cnn_hojas")


def crear_red_mini(filtros=8, k=3, pooling="max", sesgo=0.0):
    """Red parecida a la de la PC3: una sola convolución.
    Conv2D -> ReLU -> (MaxPool 2x2 + Flatten | GlobalMaxPooling) -> Dense(softmax)."""
    capas = [Input(shape=(96, 96, 3)),
             Conv2D(filtros, (k, k), activation="relu", bias_initializer=Constant(sesgo), name="conv1")]
    if pooling == "max":
        capas += [MaxPooling2D((2, 2)), Flatten()]
    else:
        capas += [GlobalMaxPooling2D()]     # un solo máximo por filtro (pooling global)
    capas += [Dense(len(CLASES), activation="softmax")]
    return Sequential(capas, name="red_mini")


class ClasificadorKeras(Clasificador):
    """Adaptador: envuelve un modelo de Keras para que los casos de uso no dependan de Keras."""

    def __init__(self, model, semilla=42, tasa=0.001):
        self.model = model
        self.semilla = semilla
        self.model.compile(optimizer=keras.optimizers.Adam(tasa),
                           loss="categorical_crossentropy", metrics=["accuracy"])

    @staticmethod
    def cargar(ruta):
        c = ClasificadorKeras.__new__(ClasificadorKeras)
        c.model = load_model(ruta)
        c.semilla = 42
        return c

    def entrenar(self, division, epocas, con_aumento=False, parar_temprano=False):
        keras.utils.set_random_seed(self.semilla)
        ds = (tf.data.Dataset.from_tensor_slices((division.X_ent, division.Y_ent))
              .shuffle(len(division.X_ent), seed=self.semilla).batch(32))
        if con_aumento:
            aumento = crear_aumento()
            ds = ds.map(lambda a, b: (aumento(a, training=True), b), num_parallel_calls=tf.data.AUTOTUNE)
        ds = ds.prefetch(tf.data.AUTOTUNE)
        callbacks = [EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)] if parar_temprano else []
        historial = self.model.fit(ds, validation_data=(division.X_val, division.Y_val),
                                   epochs=epocas, callbacks=callbacks, verbose=2 if parar_temprano else 0)
        return historial.history

    def evaluar(self, X, Y):
        perdida, exactitud = self.model.evaluate(X, Y, verbose=0)
        return float(perdida), float(exactitud)

    def predecir(self, X):
        return self.model.predict(X, verbose=0)

    def activaciones(self, nombre_capa, X):
        sub = Model(self.model.inputs, self.model.get_layer(nombre_capa).output)
        return sub.predict(X, verbose=0)

    def pesos(self, nombre_capa):
        return self.model.get_layer(nombre_capa).get_weights()

    def numero_parametros(self):
        return int(self.model.count_params())

    def resumen(self):
        self.model.summary()

    def guardar(self, ruta_sin_extension):
        self.model.save(ruta_sin_extension + ".keras")   # formato de clase
        self.model.save(ruta_sin_extension + ".h5")      # para el exportador a TF.js del profesor
