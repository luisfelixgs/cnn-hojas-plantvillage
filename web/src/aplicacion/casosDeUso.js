import { Diagnostico } from "../dominio/diagnostico.js";
import { CONJETURAS } from "../dominio/conjeturas.js";

export function crearCasosDeUso({ clasificador, repositorio }) {
   return {
      async iniciar() {
         await clasificador.cargar();
      },

      diagnosticarHoja(imagen) {
         return new Diagnostico(clasificador.predecir(imagen), clasificador.clases);
      },

      verMapasConv1(imagen) {
         return clasificador.mapas(imagen, "conv1");
      },

      async revisarConjeturas() {
         const filas = await repositorio.conjeturas();
         return CONJETURAS.map((c) => ({ ...c, experimentos: filas.filter((f) => f.conjetura === c.id) }));
      },

      listarEjemplos: () => repositorio.ejemplos(),
      leerMetricas: () => repositorio.metricas(),
      leerReporte: () => repositorio.reporte(),
   };
}
