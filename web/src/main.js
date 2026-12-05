// PUNTO DE ENTRADA (composition root): aquí se "conectan" las capas.
// Python entrenó el modelo y lo dejó en web/modelo/ ; JavaScript solo lo usa.
import { CLASES_POR_DEFECTO } from "./dominio/diagnostico.js";
import { crearCasosDeUso } from "./aplicacion/casosDeUso.js";
import { ClasificadorTfjs } from "./infraestructura/clasificadorTfjs.js";
import { RepositorioArchivos } from "./infraestructura/repositorioArchivos.js";
import { crearVista } from "./presentacion/vista.js";

const casos = crearCasosDeUso({
   clasificador: new ClasificadorTfjs("modelo"),
   repositorio: new RepositorioArchivos(),
});
crearVista(casos).iniciar(CLASES_POR_DEFECTO);
