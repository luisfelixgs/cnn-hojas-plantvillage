// CAPA DE PRESENTACIÓN (JavaScript): todo lo que toca el HTML (DOM). No conoce TensorFlow.js.
import { activarPestanas } from "./pestanas.js";
import { TEXTO_VEREDICTO } from "../dominio/conjeturas.js";

const $ = (id) => document.getElementById(id);
const pct = (v, d = 1) => (v * 100).toFixed(d).replace(".", ",") + " %";
const esc = (t) => String(t).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);

export function crearVista(casos) {
   let listo = false;

   function estado(texto, tipo = "") {
      $("estado").textContent = texto;
      $("estado").className = "estado " + tipo;
   }

   function tabla(clases, probs, ganadora = -1) {
      $("barras").innerHTML = clases.map((c, i) => {
         const v = probs ? probs[i] : 0;
         const cls = i === ganadora ? `ganadora${i === 0 ? " sana" : ""}` : "";
         return `<tr class="${cls}"><td><div class="fila-clase"><span>${esc(c)}</span>` +
            `<span class="barra" aria-hidden="true"><i style="transform:scaleX(${v.toFixed(4)})"></i></span></div></td>` +
            `<td class="num">${probs ? pct(v) : "—"}</td></tr>`;
      }).join("");
   }

   function mapas(lista) {
      const cont = $("mapas");
      cont.innerHTML = "";
      lista.forEach((m, k) => {
         const c = document.createElement("canvas");
         c.width = m.ancho; c.height = m.alto;
         c.setAttribute("role", "img");
         c.setAttribute("aria-label", `Mapa de características del filtro ${k + 1}`);
         const ctx = c.getContext("2d");
         const img = ctx.createImageData(m.ancho, m.alto);
         for (let i = 0; i < m.datos.length; i++) {
            const v = m.datos[i];          // 0 = blanco papel, 1 = verde clorofila oscuro
            img.data[4 * i] = 255 - 235 * v;
            img.data[4 * i + 1] = 255 - 172 * v;
            img.data[4 * i + 2] = 255 - 210 * v;
            img.data[4 * i + 3] = 255;
         }
         ctx.putImageData(img, 0, 0);
         const fig = document.createElement("figure");
         fig.appendChild(c);
         fig.insertAdjacentHTML("beforeend", `<figcaption>F${String(k + 1).padStart(2, "0")}</figcaption>`);
         cont.appendChild(fig);
      });
   }

   function analizar(img) {
      const d = casos.diagnosticarHoja(img);
      const v = $("veredicto");
      v.textContent = d.clase;
      v.dataset.tipo = d.estaSana ? "sana" : "enferma";
      const s = $("sello");
      s.hidden = false;
      s.textContent = d.esConfiable ? "Confiable" : "Poco seguro";
      s.dataset.tipo = d.esConfiable ? "ok" : "duda";
      s.classList.remove("entra"); void s.offsetWidth; s.classList.add("entra");
      $("confianza").innerHTML = d.esConfiable
         ? `La red asigna <b>${pct(d.confianza)}</b> de probabilidad a esta clase.`
         : `La clase más probable solo llega a <b>${pct(d.confianza)}</b>: revise la tabla, la red duda entre varias.`;
      tabla(d.clases, d.probabilidades, d.indice);
      mapas(casos.verMapasConv1(img));
      // En celular el resultado puede quedar fuera de la pantalla: lo traemos a la vista
      const caja = $("resultado").getBoundingClientRect();
      if (matchMedia("(max-width: 860px)").matches && (caja.top < 0 || caja.top > innerHeight * 0.6)) {
         $("resultado").scrollIntoView({ block: "start" });
      }
   }

   // Clase real de la muestra elegida (null si el usuario subió su propia foto)
   function avisar(ej, codigo) {
      const a = $("aviso");
      if (!ej) { a.hidden = true; return; }
      const falla = ej.prediccion_python && ej.prediccion_python !== ej.clase;
      a.hidden = false;
      a.dataset.tipo = falla ? "falla" : "ok";
      a.innerHTML = falla
         ? `<b>${codigo}: la red se equivoca con esta foto.</b> Según PlantVillage es <b>${esc(ej.clase)}</b>, pero la red responde <b>${esc(ej.prediccion_python)}</b> (en Python da lo mismo). La dejamos a propósito para mostrar un error real.`
         : `${codigo}: según PlantVillage es <b>${esc(ej.clase)}</b>. La red acierta.`;
   }

   function mostrar(src, boton = null, ej = null) {
      document.querySelectorAll("#galeria button").forEach((b) => b.setAttribute("aria-pressed", String(b === boton)));
      avisar(ej, boton ? boton.querySelector(".codigo").textContent : "");
      const img = $("vista");
      img.onload = () => (listo ? analizar(img) : estado("Espere: el modelo aún se está cargando…"));
      img.src = src;
      img.hidden = false;
      $("zonaTexto").hidden = true;
   }

   async function galeria() {
      const lista = await casos.listarEjemplos();
      const fallas = [];
      lista.forEach((ej, i) => {
         const b = document.createElement("button");
         b.type = "button";
         b.setAttribute("aria-pressed", "false");
         const codigo = "PV-" + String(i + 1).padStart(2, "0");
         const falla = ej.prediccion_python && ej.prediccion_python !== ej.clase;
         if (falla) { b.classList.add("falla"); fallas.push(codigo); }
         b.innerHTML = `<img src="${esc(ej.archivo)}" alt="" loading="lazy">` +
            (falla ? `<span class="marca" aria-hidden="true">✕</span>` : "") +
            `<span class="codigo">${codigo}</span><span class="clase">${esc(ej.clase)}</span>`;
         b.setAttribute("aria-label", `Muestra ${codigo}: ${ej.clase}${falla ? ". La red se equivoca con esta foto" : ""}`);
         b.addEventListener("click", () => mostrar(ej.archivo, b, ej));
         $("galeria").appendChild(b);
      });
      if (fallas.length) {
         const m = await casos.leerMetricas();
         const nota = $("notaFallas");
         nota.hidden = false;
         nota.innerHTML = `<span class="marca-texto" aria-hidden="true">✕</span> <b>Ojo:</b> la red se equivoca con ${fallas.join(" y ")}. ` +
            `Acierta ${lista.length - fallas.length} de ${lista.length}; ` +
            (m ? `en las 450 fotos de prueba acierta el ${pct(m.exactitud_prueba)}.` : "");
      }
      // Enlace directo a una muestra, p. ej. ?muestra=7 (útil para exponer en clase)
      const n = Number(new URLSearchParams(location.search).get("muestra"));
      const boton = $("galeria").children[n - 1];
      if (boton) boton.click();
   }

   async function resultados() {
      const m = await casos.leerMetricas();
      if (m) {
         $("cifras").innerHTML = `
            <div><dt>Exactitud en prueba (450 hojas)</dt><dd>${pct(m.exactitud_prueba)}</dd></div>
            <div><dt>Con las mismas hojas giradas y movidas</dt><dd>${pct(m.exactitud_prueba_movida)}</dd></div>
            <div><dt>Pesos de la red</dt><dd>${m.parametros.toLocaleString("es-PE")}</dd></div>
            <div><dt>Épocas (mejor: ${m.mejor_epoca})</dt><dd>${m.epocas}</dd></div>`;
      }
      const r = await casos.leerReporte();
      $("reporte").textContent = r || "No disponible.";
   }

   async function conjeturas() {
      const lista = await casos.revisarConjeturas();
      $("conjeturas").innerHTML = lista.map((c) => {
         const filas = c.experimentos.map((e) => `<tr><td>${esc(e.experimento)}</td><td class="num">${pct(e.exactitud_prueba)}</td>` +
            `<td class="num">${pct(e.exactitud_prueba_movida)}</td><td class="num">${e.relu_en_cero.toFixed(1).replace(".", ",")} %</td></tr>`).join("");
         return `<section class="conjetura" aria-labelledby="t-${c.id}">
            <div>
               <h3 id="t-${c.id}">${esc(c.titulo)}</h3>
               <p class="hipotesis">${esc(c.hipotesis)}</p>
               <span class="veredicto-c ${c.veredicto}">${TEXTO_VEREDICTO[c.veredicto]}</span>
               <p>${esc(c.conclusion)}</p>
               ${filas ? `<div class="tabla-scroll"><table class="tabla"><thead><tr><th scope="col">Experimento</th><th scope="col" class="num">Prueba</th><th scope="col" class="num">Girada/movida</th><th scope="col" class="num">ReLU en 0</th></tr></thead><tbody>${filas}</tbody></table></div>` : ""}
            </div>
            <figure><img src="${c.figura}" alt="Gráfico de barras de la conjetura ${c.id}" loading="lazy"></figure>
         </section>`;
      }).join("");
   }

   function eventos() {
      $("archivo").addEventListener("change", (e) => {
         const f = e.target.files[0];
         if (f) mostrar(URL.createObjectURL(f));
      });
      const zona = $("zona");
      ["dragenter", "dragover"].forEach((ev) => zona.addEventListener(ev, (e) => { e.preventDefault(); zona.classList.add("encima"); }));
      ["dragleave", "drop"].forEach((ev) => zona.addEventListener(ev, (e) => { e.preventDefault(); zona.classList.remove("encima"); }));
      zona.addEventListener("drop", (e) => {
         const f = e.dataTransfer.files[0];
         if (f && f.type.startsWith("image/")) mostrar(URL.createObjectURL(f));
         else if (f) estado("Ese archivo no es una imagen. Use una foto JPG o PNG.", "error");
      });
      activarPestanas(document.querySelector('[role="tablist"]'));
   }

   return {
      async iniciar(clasesPorDefecto) {
         tabla(clasesPorDefecto, null);
         eventos();
         galeria();
         resultados();
         conjeturas();
         try {
            await casos.iniciar();
            listo = true;
            estado("Modelo cargado · listo para analizar", "ok");
            if (!$("vista").hidden && $("vista").complete) analizar($("vista"));
         } catch (e) {
            estado("No se pudo cargar el modelo: " + e.message, "error");
            console.error(e);
         }
      },
   };
}
