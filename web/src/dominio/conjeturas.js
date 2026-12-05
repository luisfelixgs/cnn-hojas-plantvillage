// CAPA DE DOMINIO (JavaScript): las cuatro conjeturas de la PC3 y lo que concluimos
// al revisar los resultados de python/presentacion/03_conjeturas.py (resultados/conjeturas.csv).
export const CONJETURAS = [
   {
      id: "C1",
      titulo: "C1 · Aumento de datos",
      hipotesis: "El problema no era el algoritmo sino la falta de ejemplos variados: con hojas giradas y movidas, la red aprendería la forma de la mancha y no su posición.",
      figura: "figuras/conjetura1.png",
      veredicto: "si",
      conclusion: "Sin aumento de datos, la misma red baja de 87,8 % a 71,1 % cuando las hojas de prueba se giran o se mueven: se apoyaba en la posición. Con aumento de datos solo baja de 90,7 % a 89,1 %: aprendió la forma.",
   },
   {
      id: "C2",
      titulo: "C2 · Cantidad y tamaño de filtros",
      hipotesis: "Un solo filtro de 2×2 no alcanza para distinguir un bloque de una línea; con más filtros o con filtros de 3×3 la red sí distinguiría la forma.",
      figura: "figuras/conjetura2.png",
      veredicto: "parcial",
      conclusion: "Con un solo filtro la red apenas llega a 53,8 %; con 8 sube a 82,2 % y con 32 a 86,0 %. La cantidad de filtros sí es decisiva. En cambio, con una sola capa, los filtros de 3×3 no superaron a los de 2×2 (84,4 % frente a 86,0 % con 32 filtros).",
   },
   {
      id: "C3",
      titulo: "C3 · Pooling global",
      hipotesis: "Si en vez de un max pooling de 2×2 se toma un solo máximo por filtro, la posición importaría menos.",
      figura: "figuras/conjetura3.png",
      veredicto: "parcial",
      conclusion: "La posición deja de importar: la exactitud casi no cambia al girar o mover las hojas (42,4 % y 44,4 %), mientras que con max pooling 2×2 cae de 78,4 % a 56,4 %. Pero quedarse con solo 8 números (uno por filtro) pierde demasiada información y la red rinde mucho menos.",
   },
   {
      id: "C4",
      titulo: "C4 · Sesgo inicial y ReLU muertas",
      hipotesis: "Un sesgo muy negativo en la convolución deja todas las ReLU en cero, todas las derivadas en cero, y el filtro nunca aprende.",
      figura: "figuras/conjetura4.png",
      veredicto: "si",
      conclusion: "Con b1 = −3 el 100 % de las activaciones y de los filtros quedaron muertos y la red se quedó en 20,0 %, que es adivinar al azar entre 5 clases. Con b1 = −0,5 murió la mitad de los filtros y la exactitud bajó a 72,2 %. Con b1 = 0, como hace Keras por defecto, ningún filtro murió.",
   },
];

export const TEXTO_VEREDICTO = { si: "Se confirma", parcial: "Se confirma en parte", no: "No se confirma", pendiente: "En revisión" };
