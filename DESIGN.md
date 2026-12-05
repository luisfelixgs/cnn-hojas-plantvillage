# DESIGN.md — Boletín técnico fitosanitario

Sistema visual de la página `web/`. Generado con la skill **impeccable** (dirección "Boletín Técnico").

## Idea
Una hoja de boletín técnico agrícola impresa en offset a dos tintas (verde clorofila + negro)
sobre papel couché blanco. Transmite **rigor académico**: tablas con filetes, cifras en
monoespaciada, sellos de veredicto como los de un informe de laboratorio.

## Color (tokens en `web/estilos.css`)
| Token | Valor | Uso |
|---|---|---|
| `--verde` | `#14532d` | Banda de cabecera, enlaces, barras de la clase ganadora |
| `--verde-tinta` | `#0e3d21` | Filete inferior de la cabecera, texto sobre verde claro |
| `--verde-claro` | `#e8f1ea` | Fondos de `code` y celdas resaltadas |
| `--tinta` / `--tinta-2` | `#111` / `#3d443f` | Texto principal / secundario |
| `--filete` | `#d5dad3` | Líneas de tablas |
| `--ocre` | `#c8a215` | Foco de teclado, segunda serie en gráficos, sello "en parte" |
| `--oxido` | `#9b3b22` | Hoja enferma / alertas / curva de validación |

Los gráficos de Matplotlib (`python/infraestructura/graficos.py`) usan la misma paleta.

## Tipografía
- **Archivo** (eje de ancho 62–125): titulares condensados en mayúsculas (`font-stretch: 72%`), cuerpo al 100 %.
- **JetBrains Mono**: porcentajes, parámetros, nombres de archivo.

## Composición
- Cabecera verde con serie (N.º, serie, lugar y fecha) en recuadros con filete.
- Rejilla de análisis: `muestra | referencia | resultado`; en móvil: `muestra → resultado → referencia`.
- Información secundaria en **7 fichas (pestañas)** accesibles con flechas, Inicio/Fin y enlace `#f-…`.

## Reglas
- Sin sombras, sin degradados, sin esquinas redondeadas: todo es filete y tinta plana.
- Las barras de probabilidad animan con `transform: scaleX()` (nunca `width`).
- Contraste AA mínimo; foco visible ocre de 3 px.
