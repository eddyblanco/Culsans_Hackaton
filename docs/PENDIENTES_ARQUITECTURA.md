# Estado de la arquitectura y pendientes (v3.1.1)

Base: `Arquitectura_Culsans_v3_1_1.docx` (la §11 y la §12 prevalecen sobre las §1-10), el código de la rama
`feat/arquitectura-v3-1` y [`DECISIONES_v3_1.md`](DECISIONES_v3_1.md). La primera versión de este documento listaba lo que el
diseño no definía; la v3.1 cerró casi todo. Aquí queda lo que **sigue abierto**.

> **Estado (versión 3.1).** Este documento nació como la lista de huecos de la v3. La sección 11 de la v3.1 cerró casi
> todos los puntos de la sección A (fuentes, matriz de priors, subpreguntas, credibilidad observable, umbrales de estado,
> reglas del Crítico, literatura gris, privacidad, evaluación), y la sección B quedó como requisitos obligatorios. Se
> conserva como registro de qué se preguntó y por qué. Lo que sigue **abierto o sin verificar** tras la v3.1:
>
> - **Ninguna corrida real con red** de la v3.1; los adaptadores solo se probaron con servicios simulados.
> - Los **Documentos 1 y 2** de la evaluación real no se han elegido; la golden suite actual usa un documento sintético.
>   Los umbrales (precisión, recall, ECE) no están calibrados con datos reales.
> - **Discrepancia a resolver:** los pesos de prioridad del código (0.50 / 0.30 / 0.20 y penalización 0.70) difieren de la
>   §3.1 de la arquitectura (0.45 / 0.35 / 0.20 y 0.65). La v3.1 no los menciona; falta decidir cuál manda.
> - Decisiones marcadas «confirmar con Eddy» en [`DECISIONES_v3_1.md`](DECISIONES_v3_1.md) (p. ej., credibilidad interna para
>   preguntas `conceptual`).
> - Aplazado a la Fase 3: PostgreSQL/pgvector, API y OpenTelemetry; lectores de Word/LaTeX; búsqueda web sin clave.

## A. Qué falta definir en el documento de arquitectura

| Hueco original | Cómo se resolvió |
|---|---|
| Dos motores de confianza (bayesiano y Dempster-Shafer) | Un solo motor (Dempster-Shafer); estado inicial de total ignorancia; confianza = 1 − duda |
| Umbrales de estado de cada afirmación y reglas de la etiqueta global | Partición determinista de cinco estados y cuatro reglas del Árbitro, con métricas de cobertura en el informe |
| "Pasada completa" para parar por novedad | Definida y aplicada; más la parada prematura por inanición |
| Fuente y consulta para contrastar literatura; verificación circular | Matriz de fuentes permitidas/prohibidas por tipo de pregunta; adaptadores OpenAlex, Semantic Scholar, Crossref, Tavily (opcional) y texto completo (Unpaywall, arXiv, Europe PMC) |
| Qué hacer con 0 resultados | Política de relajar, avisar y cambiar de fuente sin gastar paso |
| Literatura gris y citas fantasma | Clasificación con comprobación de URL y archivo de internet |
| Credibilidad con datos no observables | Fórmula con campos públicos de OpenAlex/Crossref |
| Modelo único, techo de costo, privacidad, formato de salida | Sonnet 5.5 único; techo $1,50 con reserva del 20 %; `--allow-external-llm`, modelo local y `--internal-only`; informes `.json` y `.md`; CLI `culsans` |
| Conjunto de prueba | Golden suite inicial con errores sembrados y métricas (un documento sintético) |
| Precio vigente (D1) | Verificado el 2026-12-08: Sonnet 5.5 a $2 / $10 por millón; `pricing.yaml` actualizado |
| Medición de costo y tiempo | Dos corridas reales: $0,26 a $0,43 y 12 a 23 min por paper de 7 páginas |

## B. Lo que sigue abierto

| # | Pendiente | Quién / qué hace falta |
|---|---|---|
| 1 | **Mejorar la cobertura de verificación.** La corrida real con la v3.1 (arXiv 2012.13427, 18 pasos) dejó 14 de 15 afirmaciones en "evidencia insuficiente": la evidencia hallada son sobre todo resúmenes, de poco peso. Ver [`CASO_DE_FALLO.md`](CASO_DE_FALLO.md). | Decidir entre: más pasos o más presupuesto, texto completo de más trabajos, recalibrar la fórmula para resúmenes, o probar con un artículo empírico |
| 2 | **Licencia del repositorio (D2).** No existe `LICENSE`; sin ella nadie puede reutilizar el código. | Eddy: elegir MIT o Apache-2.0 |
| 3 | **Hacer público el repositorio** | Eddy, en Settings → Danger Zone |
| 4 | **Documentos 1 y 2 de la evaluación** (uno de aprendizaje automático con licencia CC BY, otro de Europe PMC en acceso abierto) y el micro-benchmark de 6 documentos | Eddy: elegirlos; luego un hilo los descarga y siembra errores |
| 5 | **Calibración** de umbrales (partición de estados, entropía, pesos de prioridad) | Requiere el punto 4 con respuestas conocidas |
| 6 | **Revisión humana (D3, D4):** quién confirma una cita fantasma o una contradicción crítica antes de publicar el dictamen, y a quién va dirigido el informe | Eddy: decidir; luego diseñar el flujo |
| 7 | **Vector de credibilidad interna para preguntas conceptuales (D7)** y **umbral de entropía de conflicto: 1,2 o 1,3 bits (D8)** | Eddy: confirmar |
| 8 | **Tiempo de ejecución** (12 a 23 min para 7 páginas): medir qué parte consume (IA, catálogos, embeddings en CPU) y decidir si es aceptable | Una corrida con trazas de tiempo por etapa |
| 9 | Lectores de **LaTeX y Word**, base de datos permanente, reanudación tras caída, API (Fase 4) | Aplazado; solo si hay demanda |
| 10 | Limpieza: ruff avisa 28 puntos de estilo (sin errores de corrección) | Menor |

## C. Qué se necesita para auditar otro documento como corrida real

### Mínimo (ya implementado)

| Requisito | Detalle |
|---|---|
| Documento | PDF con texto seleccionable (no escaneado), idealmente de una columna y hasta ~30 páginas; o Markdown / TXT. El programa rechaza PDF escaneados. Con referencias que incluyan título y año (el DOI ayuda) |
| Equipo | Python 3.11 o superior; `pip install -e ".[dev,llm,pdf,sources]"` |
| IA | `CULSANS_LLM_MODEL` y `CULSANS_LLM_API_KEY` en `~/.culsans/.env`; cuenta con saldo y, recomendable, un límite de gasto |
| Internet | Salida a OpenAlex, Crossref, Semantic Scholar, arXiv, Europe PMC y PubMed (gratuitos, sin clave) |
| Correo de contacto | `CULSANS_CONTACT_EMAIL`: sin él, Unpaywall se omite y no se leen textos completos |
| Permiso | Para documentos fuera de `data/samples/`, `--allow-external-llm` confirma que el texto viaja al proveedor de la IA |

### Opcional, mejora la calidad

| Qué | Para qué | Costo |
|---|---|---|
| `TAVILY_API_KEY` | Búsqueda web (verificar datos y literatura gris) | Plan gratuito disponible |
| Extra `embeddings` (BAAI/bge-m3) | Similitud de significado real; sin él se usa un reemplazo por hash y el informe lo avisa | Descarga de varios GB; funciona en CPU |
| Extra `readers` (PyMuPDF4LLM / Docling) | Segundo lector para PDF de dos columnas y tablas | Instalación |
| Modelo local compatible con OpenAI (Ollama, vLLM) | Que ningún texto salga de la máquina | Equipo propio |

### Para poder medir si acierta

Una **verdad conocida** del documento: una lista, hecha por una persona, de sus errores o referencias dudosas. Sin ella solo se
puede describir lo que hizo el sistema, no decir si acertó. Para eso existe el script que siembra errores
(`scripts/make_golden.py`).

## D. Decisiones que le pido a Eddy

1. **Licencia** (MIT, sencilla; o Apache-2.0, con concesión de patentes).
2. **Qué documentos usar** como Documento 1 y 2, y para las demostraciones.
3. **Quién revisa los dictámenes críticos** y para quién se escribe el informe (revisores, editores o autores).
4. **Confirmar** D7 y D8.
5. Decidir qué hacer con la **baja cobertura** de la corrida real (ver punto 1 de la sección B).
6. Volver **público** el repositorio una vez fusionados los cambios.
