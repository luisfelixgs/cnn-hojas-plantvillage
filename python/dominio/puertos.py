# CAPA DE DOMINIO: "puertos" (contratos). Dicen QUÉ se necesita, no CÓMO se hace.
# La capa de infraestructura los implementa con PIL, NumPy, Keras, Matplotlib, etc.
# Así los casos de uso no dependen de ninguna librería concreta.
from abc import ABC, abstractmethod


class FuenteImagenes(ABC):
    """De dónde salen las fotos (en nuestro caso, las carpetas de PlantVillage)."""

    @abstractmethod
    def listar(self, carpeta): ...

    @abstractmethod
    def leer(self, archivo, tam): ...


class AlmacenDatos(ABC):
    """Dónde se guardan las imágenes ya reducidas y cómo se reparten."""

    @abstractmethod
    def guardar(self, X, y, indice): ...

    @abstractmethod
    def cargar_division(self): ...

    @abstractmethod
    def archivos_usados(self): ...


class Clasificador(ABC):
    """La red neuronal, vista desde afuera."""

    @abstractmethod
    def entrenar(self, division, epocas, con_aumento, parar_temprano): ...

    @abstractmethod
    def evaluar(self, X, Y): ...

    @abstractmethod
    def predecir(self, X): ...

    @abstractmethod
    def activaciones(self, nombre_capa, X): ...

    @abstractmethod
    def numero_parametros(self): ...

    @abstractmethod
    def guardar(self, ruta_sin_extension): ...


class Exportador(ABC):
    """Lleva el modelo entrenado a otro formato (TensorFlow.js para la web)."""

    @abstractmethod
    def exportar(self, ruta_modelo, carpeta_salida, clases, metricas): ...
