# Diagnóstico de la carga de PDF (arXiv:2012.13427)

Pregunta: ¿se cargó el documento completo y los saltos de página rompieron referencias? Reproducible con
`python scripts/diagnose_pdf.py data/samples/2012.13427.pdf --refs`.

## Cifras (7 páginas, `pypdf`)

| Medida | Antes | Después |
|---|---|---|
| Páginas con texto extraído | 7 / 7 (422-533 palabras; 243 la última) | 7 / 7 |
| Caracteres del texto útil que llegan a segmentos | 21 873 / 22 711 (96 %) | 22 272 / 22 711 (98 %) |
| Imágenes embebidas / tablas / gráficos vectoriales | 0 / 0 / 0 (el artículo es solo texto) | 0 / 0 / 0 (inventario: ver abajo) |
| Segmentos (prosa + referencias) | 59 (25 + 34) | 59 (26 + 33) |
| Encabezados detectados | 13 (≥ 6 falsos) | 7 |
| Elementos de listas numeradas presentes en el cuerpo | 4 de 7 pruebas (se perdían 3) | 7 de 7 |
| Entradas de referencia | 34 (una es un fragmento) | 33 |
| Referencias bien formadas (autor + año + título) | 33 / 34 | 33 / 33 |

**Conclusión: el documento se cargó casi completo, pero con tres defectos reales.** El texto de las 7 páginas se
extrajo; lo que se perdía o se rompía era estructura:

1. **Listas numeradas leídas como encabezados.** `1. Same Team, Same Experimental Setup (STSE)` y
   `2. Different Team, Same Experimental Setup (DTSE)` (categorías del ACM) y `1. Publication + Code` (espectro de Peng)
   cumplían el patrón de «encabezado numerado» y salían del cuerpo del texto; por eso el LLM veía listas «truncadas»
   (`DTDE` sola) y no podía contrastar la afirmación «las R siempre caen en una de las 3 categorías».
2. **Una referencia partida por el salto de página** (Chard et al., 2020): su última línea, `778. https://doi.org/10.3233/APC200107`,
   empezaba con `778.` y se interpretaba como una referencia numerada nueva. Resultado: una entrada fantasma y la de Chard
   sin DOI ni páginas.
3. **Párrafos y entradas cortados en el salto de página** (la página termina sin puntuación y la siguiente continúa),
   con riesgo para URL/DOI partidos entre líneas.

Lo que **no** era un problema: cabeceras repetidas (`Prabhu and Fox (2020) submitted to…`, ya se quitaban), y los `�` que
se ven en consola son viñetas privadas (`U+F0B7`) y guiones largos que la consola de Windows no pinta; en los datos son
caracteres válidos. La URL de Stodden (2013) pierde un guion (`computational-research` → `computationalresearch`) **en el propio
PDF** (se perdió al maquetar el enlace): no es recuperable.

## Arreglos (`adapters/parsers/pdf.py`, `ingestion/`)

- Cabeceras/pies repetidos y números de página fuera; unión de párrafos entre páginas; des-guionado con el vocabulario del propio
  documento (`repro-` + `ducibility` → `reproducibility`; `non-functional` conserva el guion).
- Listas numeradas: un `n.` es elemento de lista si hay otro número consecutivo cerca o la línea anterior termina en `:`.
- Referencias: el estilo se detecta (viñeta, `[n]`, `n.` secuencial, autor-año) y solo ahí empieza una entrada; las continuaciones se
  pegan a la anterior, y las URL/DOI/rangos de páginas partidos se reparan sin espacios.
- **Informe de carga** (`ingestion/load_report.py`) al inicio de la corrida y en `report.md`: páginas, palabras, % de páginas con
  texto, cobertura de texto, segmentos, referencias bien formadas y sospechosas. Si la cobertura es < 90 % o > 20 % de las referencias
  (con ≥ 5) son sospechosas, advierte y baja `structure_confidence` a 0.44, lo que activa el segundo lector y, si persiste, limita la etiqueta.
- Pruebas: `tests/unit/test_pdf_load.py` con PDFs sintéticos (cabecera repetida, lista numérica, párrafo partido, palabras con
  guion, referencia partida en tres páginas). Con el código anterior daban 2 referencias en vez de 3, sin los elementos de lista y
  con el párrafo sin unir.

## Tablas, gráficos e imágenes (`ingestion/figures.py`)

Solo con `pypdf` (BSD; sin PyMuPDF/AGPL): se recorre el flujo de contenido de cada página (imágenes con su caja, rutas vectoriales
agrupadas) y las posiciones del texto (tablas con rejilla dibujada o con columnas alineadas, y pies `Figure|Fig.|Figura|Table|Tabla N`).
Relevancia determinista: **relevante** (pie numerado), **descartada** (repetida en ≥ 2 páginas = logo/cabecera; < 2 % del área sin pie;
foto en la primera página junto al bloque de autores sin pie) o **ambigua** (se conserva como `unreviewed`). Lo descartado no genera
segmentos; las tablas relevantes entran como `table` (Markdown) y los pies como `figure_caption`. La revisión de las ambiguas con
LLM es opcional (`--analyze-figures`, requiere `--allow-external-llm`, solo imágenes ráster, imagen reducida, respeta el techo de coste).

**Inventario de `2012.13427.pdf`: 0 imágenes, 0 tablas, 0 gráficos, 0 descartes** (el artículo es texto y listas). El PDF sintético de
pruebas da 6 elementos: 1 tabla y 1 gráfico relevantes, 3 logos repetidos y 1 foto de autor descartados, y `Figure 9` como referencia colgante.

## Pendiente / límites

- Encabezados largos que se parten en dos líneas (`2. Reproducibility vs Replicability: …`) no se detectan: las secciones del
  perfil siguen siendo imprecisas (`structure_confidence` ≈ 0.4 en este artículo de enciclopedia).
- Los gráficos vectoriales no se pueden renderizar sin un motor gráfico, así que `--analyze-figures` solo revisa imágenes ráster;
  las vectoriales ambiguas quedan `unreviewed`. Las tablas se duplican (en la prosa y como segmento `table`).
- Si la extracción con `pypdf` es pobre, la mejor opción sigue siendo la fuente LaTeX de arXiv o el segundo lector (`pip install -e ".[readers]"`).
