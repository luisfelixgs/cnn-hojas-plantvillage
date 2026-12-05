// CAPA DE INFRAESTRUCTURA (JavaScript): reducir una imagen EXACTAMENTE como lo hace Python.
// En Python usamos PIL: img.resize((96, 96), Image.BILINEAR). Al reducir, PIL aplica un filtro
// triangular cuyo ancho crece con la escala (antialiasing). tf.image.resizeBilinear no lo hace,
// y por eso las predicciones de la web no coincidían con las de Python. Aquí se replica PIL:
// primero se reduce a lo ancho, luego a lo alto, redondeando a enteros 0..255 en cada pasada.

function pesos(tamEntrada, tamSalida) {
   const escala = tamEntrada / tamSalida;
   const soporte = escala > 1 ? escala : 1;         // ancho del filtro triangular
   const filas = [];
   for (let x = 0; x < tamSalida; x++) {
      const centro = (x + 0.5) * escala;
      const ini = Math.max(0, Math.floor(centro - soporte + 0.5));
      const fin = Math.min(tamEntrada, Math.floor(centro + soporte + 0.5));
      const w = [];
      let suma = 0;
      for (let i = ini; i < fin; i++) {
         const t = Math.abs((i - centro + 0.5) / soporte);
         const v = t < 1 ? 1 - t : 0;
         w.push(v);
         suma += v;
      }
      filas.push({ ini, w: w.map((v) => (suma ? v / suma : 0)) });
   }
   return filas;
}

const recortar = (v) => (v < 0 ? 0 : v > 255 ? 255 : Math.round(v));

// imagen: <img> o <canvas>. Devuelve Float32Array (tam*tam*3) con valores 0..255.
export function reducirComoPIL(imagen, tam = 96) {
   const W = imagen.naturalWidth || imagen.width;
   const H = imagen.naturalHeight || imagen.height;
   const lienzo = document.createElement("canvas");
   lienzo.width = W; lienzo.height = H;
   const ctx = lienzo.getContext("2d");
   ctx.drawImage(imagen, 0, 0);
   const src = ctx.getImageData(0, 0, W, H).data;     // RGBA

   // 1) Horizontal: W -> tam
   const ph = pesos(W, tam);
   const temp = new Uint8ClampedArray(tam * H * 3);
   for (let y = 0; y < H; y++) {
      for (let x = 0; x < tam; x++) {
         const { ini, w } = ph[x];
         let r = 0, g = 0, b = 0;
         for (let k = 0; k < w.length; k++) {
            const o = (y * W + ini + k) * 4;
            r += src[o] * w[k]; g += src[o + 1] * w[k]; b += src[o + 2] * w[k];
         }
         const d = (y * tam + x) * 3;
         temp[d] = recortar(r); temp[d + 1] = recortar(g); temp[d + 2] = recortar(b);
      }
   }
   // 2) Vertical: H -> tam
   const pv = pesos(H, tam);
   const salida = new Float32Array(tam * tam * 3);
   for (let y = 0; y < tam; y++) {
      const { ini, w } = pv[y];
      for (let x = 0; x < tam; x++) {
         let r = 0, g = 0, b = 0;
         for (let k = 0; k < w.length; k++) {
            const o = ((ini + k) * tam + x) * 3;
            r += temp[o] * w[k]; g += temp[o + 1] * w[k]; b += temp[o + 2] * w[k];
         }
         const d = (y * tam + x) * 3;
         salida[d] = recortar(r); salida[d + 1] = recortar(g); salida[d + 2] = recortar(b);
      }
   }
   return salida;
}
