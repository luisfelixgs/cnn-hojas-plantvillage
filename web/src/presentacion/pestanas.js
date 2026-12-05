// CAPA DE PRESENTACIÓN (JavaScript): fichas con pestaña accesibles (patrón WAI-ARIA "tabs").
export function activarPestanas(lista) {
   const pestanas = [...lista.querySelectorAll('[role="tab"]')];

   function elegir(p, enfocar = true) {
      for (const otra of pestanas) {
         const activa = otra === p;
         otra.setAttribute("aria-selected", String(activa));
         otra.tabIndex = activa ? 0 : -1;
         document.getElementById(otra.getAttribute("aria-controls")).hidden = !activa;
      }
      if (enfocar) p.focus();
      p.scrollIntoView({ block: "nearest", inline: "nearest" });
      history.replaceState(null, "", "#" + p.getAttribute("aria-controls"));
   }

   pestanas.forEach((p, i) => {
      p.addEventListener("click", () => elegir(p, false));
      p.addEventListener("keydown", (e) => {
         const mover = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
         if (mover) { e.preventDefault(); elegir(pestanas[(i + mover + pestanas.length) % pestanas.length]); }
         if (e.key === "Home") { e.preventDefault(); elegir(pestanas[0]); }
         if (e.key === "End") { e.preventDefault(); elegir(pestanas[pestanas.length - 1]); }
      });
   });

   // Abrir directamente una ficha con un enlace tipo #f-conjeturas
   const inicial = pestanas.find((p) => "#" + p.getAttribute("aria-controls") === location.hash);
   if (inicial) elegir(inicial, false);
}
