// CAPA DE INFRAESTRUCTURA (JavaScript): lee los archivos que dejó Python en web/.
async function leerJson(ruta) {
   try { const r = await fetch(ruta); return r.ok ? await r.json() : null; } catch { return null; }
}

export class RepositorioArchivos {
   async ejemplos() { return (await leerJson("ejemplos/lista.json")) || []; }
   async metricas() { return leerJson("modelo/metricas.json"); }
   async conjeturas() { return (await leerJson("figuras/conjeturas.json")) || []; }
   async reporte() {
      try { const r = await fetch("figuras/reporte_clasificacion.txt"); return r.ok ? await r.text() : null; } catch { return null; }
   }
}
