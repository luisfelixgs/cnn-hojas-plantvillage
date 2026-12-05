// CAPA DE APLICACIÓN (JavaScript): casos de uso de la página.
// Reciben sus dependencias desde main.js (inyección de dependencias), igual que en Python.
// "clasificador" debe tener: cargar(), clases, predecir(imagen) y mapas(imagen, capa).
import { Diagnostico } from "../dominio/diagnostico.js";
import { CONJETURAS } from "../dominio/conjeturas.js";

export function crearCasosDeUso({ clasificador, repositorio }) {
   return {
      // Carga el modelo que exportó Python (web/modelo/model.json)
      async iniciar() {
         await clasificador.cargar();
      },

      // Caso de uso: diagnosticar una hoja (mismo nombre que python/aplicacion/diagnosticar_hoja.py)
      diagnosticarHoja(imagen) {
         return new Diagnostico(clasificador.predecir(imagen), clasificador.clases);
      },

      // Caso de uso: ver qué detecta cada filtro de la primera convolución
      verMapasConv1(imagen) {
         return clasificador.mapas(imagen, "conv1");
      },

      // Caso de uso: revisar las conjeturas de la PC3 junto con sus experimentos
      async revisarConjeturas() {
         const filas = await repositorio.conjeturas();
         return CONJETURAS.map((c) => ({ ...c, experimentos: filas.filter((f) => f.conjetura === c.id) }));
      },

      listarEjemplos: () => repositorio.ejemplos(),
      leerMetricas: () => repositorio.metricas(),
      leerReporte: () => repositorio.reporte(),
   };
}
