export const CLASES_POR_DEFECTO = ["Sana", "Mancha bacteriana", "Tizón temprano", "Tizón tardío", "Septoriosis"];
export const UMBRAL_CONFIANZA = 0.6;

export class Diagnostico {
   constructor(probabilidades, clases = CLASES_POR_DEFECTO) {
      this.probabilidades = probabilidades;
      this.clases = clases;
   }
   get indice() { return this.probabilidades.indexOf(Math.max(...this.probabilidades)); }
   get clase() { return this.clases[this.indice]; }
   get confianza() { return this.probabilidades[this.indice]; }
   get estaSana() { return this.indice === 0; }
   get esConfiable() { return this.confianza >= UMBRAL_CONFIANZA; }
}
