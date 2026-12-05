// CAPA DE INFRAESTRUCTURA (JavaScript): el modelo con TensorFlow.js.
// Este archivo es el ÚNICO que conoce TensorFlow.js (variable global "tf", cargada desde el CDN).
// No entrena nada: solo carga los pesos que entrenó Python con Keras y hace el forward.
import { reducirComoPIL } from "./reducirComoPIL.js";

const TAM = 96;

export class ClasificadorTfjs {
   constructor(carpeta = "modelo") {
      this.carpeta = carpeta;
      this.modelo = null;
      this.clases = [];
   }

   async cargar() {
      this.modelo = await tf.loadLayersModel(`${this.carpeta}/model.json`);
      this.clases = await (await fetch(`${this.carpeta}/clases.json`)).json();
   }

   // Igual que en Python: reducir a 96x96 (como PIL) y dividir entre 255 (normalización Min-Max)
   #aTensor(imagen) {
      const pixeles = reducirComoPIL(imagen, TAM);
      return tf.tidy(() => tf.tensor(pixeles, [1, TAM, TAM, 3]).div(255));
   }

   predecir(imagen) {
      return tf.tidy(() => Array.from(this.modelo.predict(this.#aTensor(imagen)).dataSync()));
   }

   // Mapas de características de una capa convolucional, normalizados a 0..1
   mapas(imagen, nombreCapa) {
      const sub = tf.model({ inputs: this.modelo.inputs, outputs: this.modelo.getLayer(nombreCapa).output });
      return tf.tidy(() => {
         const A = sub.predict(this.#aTensor(imagen)).squeeze();     // (alto, ancho, filtros)
         return tf.unstack(A, 2).map((m) => {
            const n = m.sub(m.min()).div(m.max().sub(m.min()).add(1e-6));
            return { datos: n.dataSync().slice(), alto: n.shape[0], ancho: n.shape[1] };
         });
      });
   }
}
