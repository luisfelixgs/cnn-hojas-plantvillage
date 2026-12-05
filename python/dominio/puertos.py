from abc import ABC, abstractmethod


class FuenteImagenes(ABC):
    @abstractmethod
    def listar(self, carpeta): ...

    @abstractmethod
    def leer(self, archivo, tam): ...


class AlmacenDatos(ABC):
    @abstractmethod
    def guardar(self, X, y, indice): ...

    @abstractmethod
    def cargar_division(self): ...

    @abstractmethod
    def archivos_usados(self): ...


class Clasificador(ABC):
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
    @abstractmethod
    def exportar(self, ruta_modelo, carpeta_salida, clases, metricas): ...
