# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

- **Primary:** the course professor (Pedro A. Criollo Gonzales, Introducción a la IA, UNP) evaluating the final project. He uses the page projected in class, on his own laptop, and on his phone, all equally.
- **Secondary:** classmates watching the presentation.
- Language: Spanish (Peru) throughout; source pages in English are shown translated and labeled as such.

## Product Purpose

A web demo of a convolutional neural network, trained in Python/Keras on PlantVillage, that classifies a tomato leaf photo into 5 classes (Sana, Mancha bacteriana, Tizón temprano, Tizón tardío, Septoriosis). It exists to prove the team understands the CNN, continuing Práctica Calificada 3 (a hand-computed minimal CNN) and testing its four conjectures. Success: the professor can test a photo in seconds and see evidence of understanding (layers, feature maps, metrics, conjectures).

## Positioning

The model is built layer by layer with what the course taught (Keras Sequential, the professor's own Exp_tfjs/Fix_json exporter, TF.js like his "digitosweb"); no YOLO, no pretrained templates. Inference runs in the browser; preprocessing replicates PIL exactly so web and Python predictions match.

## Operating Context

- Static site deployed on Vercel; no backend, no database; photos never leave the browser.
- Contract with Python: `web/modelo/` (model.json, weights .bin, clases.json, metricas.json) and `resultados/` figures.
- Element ids used by `web/src/presentacion/vista.js` are the integration surface.

## Capabilities and Constraints

- Upload/drag a photo, or pick from a sample gallery; shows class, confidence, 5 probabilities, and 16 feature maps of conv1.
- The sample gallery must state these are PlantVillage photos uploaded by the team to speed up testing (not used for training).
- Informational content (network, classes, metrics, conjectures, dataset & license, team) goes in tabs so the page is not crowded.
- Model trained on lab photos (single leaf, plain background): field photos are unreliable; academic work, not agronomic diagnosis.

## Brand Commitments

- Academic identity: Universidad Nacional de Piura, Facultad de Ingeniería Industrial, Escuela de Ingeniería Informática; team of 3 (Gonzales Sandoval, Luis Felix; Castro Villegas, Pedro Ignacio; Huarache Arrieta, Walter Hugo).
- Feeling: academic rigor, sober but crafted.

## Evidence on Hand

- Real metrics: `resultados/metricas.json` (test accuracy 91.8 %, 90.7 % on rotated/shifted leaves, 613 797 parameters, 3000 photos).
- Real figures: `resultados/*.png` (learning curves, confusion matrix, conjectures, feature maps, filters).
- Conjecture results: `resultados/conjeturas.csv`.
- Dataset citation and license: PlantVillage (Hughes & Salathé 2015; Mohanty et al. 2016), CC0 1.0 (Mendeley) / CC BY-SA 3.0 (Hugging Face).
- No testimonials, users or claims beyond these must be invented.

## Product Principles

1. Test first: diagnosing a leaf is reachable in one action from the first viewport.
2. Show the mechanism, not just the answer: probabilities and feature maps accompany every verdict.
3. Honesty over polish: real numbers, visible limitations, uncertain results labeled as such.
4. Faithful to the course: vocabulary and structure mirror what the class taught.

## Accessibility & Inclusion

Must be legible when projected (large type, high contrast) and usable on phones (touch, camera upload).
