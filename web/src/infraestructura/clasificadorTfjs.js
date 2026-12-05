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

   #aTensor(imagen) {
      const pixeles = reducirComoPIL(imagen, TAM);
      return tf.tidy(() => tf.tensor(pixeles, [1, TAM, TAM, 3]).div(255));
   }

   predecir(imagen) {
      return tf.tidy(() => Array.from(this.modelo.predict(this.#aTensor(imagen)).dataSync()));
   }

   mapas(imagen, nombreCapa) {
      const sub = tf.model({ inputs: this.modelo.inputs, outputs: this.modelo.getLayer(nombreCapa).output });
      return tf.tidy(() => {
         const A = sub.predict(this.#aTensor(imagen)).squeeze();
         return tf.unstack(A, 2).map((m) => {
            const n = m.sub(m.min()).div(m.max().sub(m.min()).add(1e-6));
            return { datos: n.dataSync().slice(), alto: n.shape[0], ancho: n.shape[1] };
         });
      });
   }
}
