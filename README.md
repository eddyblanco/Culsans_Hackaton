# Culsans (`culsans-research`)

Sistema multi-agente que **audita documentos científicos**: extrae sus afirmaciones, comprueba si las referencias existen,
si están retractadas y si respaldan lo que el paper les atribuye, contrasta cada afirmación con evidencia, y emite un
dictamen (`ScientificVerdict`) con **trazabilidad causal completa** de cómo se llegó a cada conclusión.

> Estado: prototipo funcional de investigación (implementa la Arquitectura **v3.1** con los ajustes del MVP). Funciona de punta a punta con un LLM
> real (Anthropic) y con un modo de demostración sin red. En la corrida final sobre un paper de control con 3 errores sembrados
> (Sentence-BERT, `--profile final`, Claude Sonnet 5.5) detectó los **3 de 3**, con un costo de **≈ $0.73** y **≈ 12.7 min** de pasos del ciclo; es **una sola
> corrida** y solo el 12 % de las afirmaciones quedó verificado. Es una herramienta de triaje que exige revisión humana.
> Detalles de la corrida: [`docs/DETALLES_EJECUCION.md`](docs/DETALLES_EJECUCION.md). Caso de fallo: [`docs/CASO_DE_FALLO.md`](docs/CASO_DE_FALLO.md).

## Documentación

| Documento | Contenido |
|---|---|
| [`docs/COMO_FUNCIONA.md`](docs/COMO_FUNCIONA.md) | Cómo funciona el sistema, explicado sin jerga técnica |
| [`docs/PENDIENTES_ARQUITECTURA.md`](docs/PENDIENTES_ARQUITECTURA.md) | Lo que falta definir en la arquitectura y qué se necesita para una corrida real con otro documento |
| [`docs/CASO_DE_FALLO.md`](docs/CASO_DE_FALLO.md) | El caso de fallo (paper arXiv 2012.13427): qué pasó, por qué, qué se arregló y qué sigue abierto |
| [`docs/DETALLES_EJECUCION.md`](docs/DETALLES_EJECUCION.md) | Modelos, tiempo, costo y ficha de la corrida final |
| [`docs/DEMO.md`](docs/DEMO.md) | Guía paso a paso de la demo y de la configuración del LLM |
| [`docs/GUION_VIDEO.md`](docs/GUION_VIDEO.md) | Guion del video explicativo |
| [`docs/Arquitectura_Culsans_v3_1_1.docx`](docs/Arquitectura_Culsans_v3_1_1.docx) | Especificación de diseño vigente (las §11 y §12 prevalecen sobre las §1-10) |
| [`docs/DIAGNOSTICO_PDF.md`](docs/DIAGNOSTICO_PDF.md) | Diagnóstico de la carga de PDF: qué se perdía, cifras antes/después, tablas y figuras |
| [`docs/DECISIONES_v3_1.md`](docs/DECISIONES_v3_1.md) | Qué se implementó de la v3.1, qué se aplazó y las decisiones ambiguas |
| [`docs/EVIDENCIAS.md`](docs/EVIDENCIAS.md) | Índice de la evidencia: qué archivo prueba qué, qué cifras aún no tienen archivo y qué no está demostrado |
| [`docs/evidence/`](docs/evidence) | Salidas reales de las corridas del caso de fallo (v0.1 y dos corridas de la v3.1) |

## Instalación y configuración

### 1. Instalación

Requisitos: **Python 3.11 o superior** y git. Para el modo real, una API key de Anthropic (u otro LLM, ver abajo).

```bash
git clone https://github.com/eddyblanco/Culsans_Hackaton.git
cd Culsans_Hackaton
python -m venv .venv
```

Active el entorno virtual:

```powershell
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
```
```bash
# Linux / macOS
source .venv/bin/activate
```

```bash
pip install -e ".[dev,llm,pdf,sources]"
pip install -e ".[embeddings]"   # opcional: embeddings reales BAAI/bge-m3 (descarga un modelo grande la primera vez)
pytest                           # las pruebas usan LLM y fuentes simulados: no necesitan red ni clave
```

Sin el extra `embeddings` Culsans funciona, pero con embeddings degradados (hash) y lo avisa en el informe.
Otros extras: `readers` (segundo lector de PDF: PyMuPDF4LLM/Docling), `db` (SQLAlchemy, aún sin adaptador).

### 2. Configuración (fuera del repositorio)

Cree el archivo **`%USERPROFILE%\.culsans\.env`** (Windows) o **`~/.culsans/.env`** (Linux/macOS). Está fuera del repo; además
`.env`, `.env.*` y `*.key` están en `.gitignore`, así que **nunca se sube a GitHub**. Las claves **no se pasan por línea de comandos**.

```powershell
# Windows
New-Item -ItemType Directory -Force "$env:USERPROFILE\.culsans" | Out-Null
Copy-Item .env.example "$env:USERPROFILE\.culsans\.env"
notepad "$env:USERPROFILE\.culsans\.env"
```
```bash
# Linux / macOS
mkdir -p ~/.culsans && cp .env.example ~/.culsans/.env && $EDITOR ~/.culsans/.env
```

| Variable | ¿Necesaria? | Descripción |
|---|---|---|
| `CULSANS_LLM_MODEL` | **Obligatoria** | `proveedor/modelo`, p. ej. `anthropic/claude-sonnet-5-5` |
| `CULSANS_LLM_API_KEY` | **Obligatoria** (salvo modelo local) | Clave del proveedor del LLM |
| `CULSANS_CONTACT_EMAIL` | Recomendada | Correo real de contacto. Unpaywall, OpenAlex y Crossref **no requieren registro ni clave**: solo un correo para el *polite pool* / User-Agent (Unpaywall se omite sin él) |
| `OPENALEX_API_KEY` | Recomendada si ve errores 429 | OpenAlex exige clave cuando se agota su presupuesto diario gratuito (compartido por IP); gratis en https://openalex.org. Sin ella, las referencias que no se puedan comprobar quedan `lookup_failed` |
| `SEMANTIC_SCHOLAR_API_KEY` | Opcional | Semantic Scholar es la 3.ª fuente al resolver referencias (tras Crossref y OpenAlex); la clave sube su límite |
| `TAVILY_API_KEY` | Opcional | Activa el brazo de búsqueda web. Gratis en https://app.tavily.com. Sin ella el brazo se desactiva y **nunca se simula** |
| `CULSANS_LLM_MAX_TOKENS` | Opcional | Tope de tokens de salida por llamada (32000 por defecto; el dictamen empieza en 16000 y sube solo si se trunca) |
| `CULSANS_LLM_BASE_URL` | Opcional | Solo para un modelo local compatible con OpenAI (Ollama, vLLM): p. ej. `http://localhost:11434/v1`; ningún segmento sale de la máquina |

Ejemplo de `.env` (con marcadores de posición; sustitúyalos):

```dotenv
CULSANS_LLM_MODEL=anthropic/claude-sonnet-5-5
CULSANS_LLM_API_KEY=<su-clave-de-anthropic>
CULSANS_CONTACT_EMAIL=<su-correo@ejemplo.org>
TAVILY_API_KEY=<su-clave-de-tavily>        # opcional
# CULSANS_LLM_MAX_TOKENS=32000
# CULSANS_LLM_BASE_URL=http://localhost:11434/v1
```

Precedencia: argumentos > variables de entorno > `.env` de la raíz del repo > `~/.culsans/.env`.

### 3. Skills y CLI de Tavily (opcional; no necesario para Culsans)

Culsans usa su **propio adaptador HTTP** y solo necesita `TAVILY_API_KEY`. Si además quiere el CLI y las skills de Tavily en Claude Code:

```bash
npm i -g @tavily/cli
tvly login
npx skills add tavily-ai/skills --skill '*' --agent claude-code --global --yes
```

Reinicie Claude Code para que aparezcan las skills. La `TAVILY_API_KEY` del `.env` es independiente de este login.

### 4. Primer uso

```powershell
culsans audit data/samples/<archivo>.pdf --max-steps 18 --max-cost-usd 1.5
```

- `--allow-external-llm` es **obligatoria** para archivos fuera de `data/samples/` (confirma que los segmentos viajan al proveedor del LLM; no hace falta con un modelo local).
- `--internal-only` evita toda consulta externa (el veredicto no pasa de `inconclusive`); `--lang es|en|same` fija el idioma del dictamen.
- Los resultados quedan en `runs/` (ignorada por git): `<run_id>_verdict.json` y `<run_id>_report.md`.

Todas las banderas y qué esperar de la salida: [`docs/DEMO.md`](docs/DEMO.md) y la sección siguiente.

## Uso rápido sin API key (demo)

```bash
python examples/run_demo.py            # resumen
python examples/run_demo.py --trace    # + DAG de trazabilidad
```

Corre el ciclo completo sobre un paper de ejemplo con fallos plantados (N inconsistente, cita inexistente, cita
retractada, cita tergiversada, conclusión causal sobre diseño correlacional). El LLM y las fuentes son dobles de
prueba deterministas: sirve para entender el flujo, **no** para medir calidad. Detalle en [`docs/DEMO.md`](docs/DEMO.md).

## Uso con un documento real

1. Configure el LLM y las claves siguiendo [Instalación y configuración](#instalación-y-configuración) (archivo `.culsans/.env` fuera del repo).

2. Descargue un PDF (el de ejemplo es CC BY 4.0, 7 páginas) y audítelo con el CLI `culsans`:

   ```bash
   mkdir -p data/samples
   curl -L https://arxiv.org/pdf/2012.13427 -o data/samples/2012.13427.pdf
   culsans audit data/samples/2012.13427.pdf --trace
   # equivalente sin instalar el script:  python -m culsans_research audit ...   |   python examples/run_real.py ...
   ```

   Banderas de `culsans audit` (lista completa con `culsans audit --help`):

   | Bandera | Efecto |
   |---|---|
   | `document` | Ruta del archivo (`.pdf`, `.md`, `.txt`). Los PDF escaneados (< 150 palabras/página) se rechazan |
   | `--profile dev\|standard\|final` | Preajuste de pasos, afirmaciones, costo y tiempo (tabla siguiente). Defecto: `standard` |
   | `--max-steps N` | Pasos del bucle. Pisa al perfil |
   | `--max-claims N` | Máximo de afirmaciones a extraer. Pisa al perfil. Con `--max-steps` menor, no alcanza a evaluar todas (avisa) |
   | `--max-cost-usd X` | Techo duro de costo en USD (se reserva 20 % para el cierre). Pisa al perfil |
   | `--max-time-sec S` | Techo de tiempo de pared. Pisa al perfil |
   | `--citation-sweep N` | Frases con cita que ninguna afirmación cubre y que se comprueban contra la obra citada (para atribuciones invertidas fuera de las afirmaciones principales). `0` = apagado. Por defecto: `dev` 0, `standard` 3, `final` 6. Cada frase añade ≈ una llamada pequeña de fidelidad |
   | `--no-coverage-first` | Quita la evaluación mínima por afirmación (prioriza solo por criticidad; ahorra pasos) |
   | `--llm proveedor/modelo` | Por defecto `CULSANS_LLM_MODEL`, p. ej. `anthropic/claude-haiku-5-5` o `anthropic/claude-sonnet-5-5` |
   | `--api-key-env NOMBRE` | Nombre de la variable de entorno con la clave (no la clave) |
   | `--base-url URL` | Endpoint OpenAI-compatible (modelo local) |
   | `--allow-external-llm` | **Obligatoria** para archivos fuera de `data/samples/` (salvo modelo local): confirma que los segmentos viajan al proveedor del LLM |
   | `--internal-only` | Sin consultas externas (ni Crossref/OpenAlex/Tavily): solo consistencia interna; el veredicto no pasa de `inconclusive` |
   | `--lang es\|en\|same` | Idioma del dictamen (por defecto `es`; `same` = el del documento). Las consultas externas son siempre en inglés |
   | `--analyze-figures` | El LLM (imagen reducida) revisa **solo** las imágenes ambiguas; requiere `--allow-external-llm` (salvo modelo local). Apagado por defecto |
   | `--out-dir DIR` | Carpeta de salida (defecto `runs/`) |
   | `--trace` | Imprime también el DAG de trazabilidad |
   | `--no-cache` | Sin la caché SQLite de consultas bibliográficas |
   | `--seed N` | Semilla del bandit (defecto 0) |

   Perfiles (`--profile`):

   | Perfil | Pasos | Afirmaciones | Costo máx. | Tiempo máx. | Úselo para |
   |---|---|---|---|---|---|
   | `dev` | 8 | 6 (+0 frases con cita) | $0.50 | 15 min | Pruebas diarias, barato y rápido (con Haiku cuesta una fracción) |
   | `standard` | 16 | 12 (+3) | $1.50 | 30 min | Auditoría normal |
   | `final` | 30 | 20 (+6) | $3.00 | 60 min | Entrega: evalúa toda afirmación al menos una vez y barre frases con cita |

   Otros comandos:

   | Comando | Efecto |
   |---|---|
   | `culsans doctor` | Revisa Python, módulos, modelo, clave (nunca la muestra), correo, Tavily y caché, sin gastar tokens. `--online` prueba además Crossref, OpenAlex y Semantic Scholar; `--llm` comprueba otro modelo |

   Variables de entorno (en `~/.culsans/.env` o en la sesión): `CULSANS_LLM_MODEL`, `CULSANS_LLM_API_KEY`, `CULSANS_LLM_BASE_URL`,
   `CULSANS_CONTACT_EMAIL`, `TAVILY_API_KEY`, `OPENALEX_API_KEY`, `SEMANTIC_SCHOLAR_API_KEY`. Precedencia: bandera > entorno > `.env` del repo > `~/.culsans/.env`.
   Para abaratar las pruebas: `CULSANS_LLM_MODEL=anthropic/claude-haiku-5-5` y `--profile dev`; para la entrega, Sonnet y `--profile final`.

   Cada corrida escribe en `runs/` (ignorada por git) `<run_id>_verdict.json` (el `ScientificVerdict` completo) y
   `<run_id>_report.md` (semáforo de etiqueta, barras de cobertura, tablas de afirmaciones y bibliografía, costo y tiempo por tarea y por paso, anexo del DAG)
   y `<run_id>_usage.json` (tokens, costo y segundos por tarea y por paso, para comparar corridas; se calcula con datos que ya devuelve el LLM, sin tiempo extra).
   Al final se imprime tiempo, llamadas al LLM, tokens y coste. El dictamen incluye `publication_status` (`automated_draft` hasta que una persona lo confirme),
   `human_review_required` y `stopping_reason`.

   Variables opcionales: `TAVILY_API_KEY` (activa el brazo `web_search`; sin ella no se simula), `CULSANS_CONTACT_EMAIL`
   (correo de cortesía para OpenAlex/Crossref/Unpaywall; Unpaywall se omite sin él), `CULSANS_LLM_BASE_URL`.

Qué esperar de la salida (etiqueta global, afirmaciones, contradicciones, auditoría bibliográfica, decisión de
parada, DAG de trazabilidad): [`docs/DEMO.md`](docs/DEMO.md#como-leer-el-resultado).

## Estructura del código

```
src/culsans_research/
  domain/         modelos Pydantic estrictos (documento, afirmaciones, evidencia, dictamen, trazas)
  ports/          contratos (typing.Protocol): LLM, fuentes, parsers, almacenamiento, bandits
  math_core/      algoritmos puros y deterministas: bandits, ranking (BM25/RRF/MMR), Dempster-Shafer, credibilidad, parada
  ingestion/      segmentación, perfil del documento, registro de formatos
  bibliography/   extracción de referencias, existencia (Crossref/OpenAlex), retractación, fidelidad de cita
  agents/         Planner/Router, Retriever/Ranker, Verifier/Synthesizer, Stopper/Critic
  orchestration/  motor del ciclo y recompensas
  evaluation/     golden suite: perturbaciones sembradas y métricas (precisión, recall, falsos fantasma, ECE)
  cli.py, reporting.py   CLI `culsans` e informes de corrida
  tracing/        eventos causales (DAG) y su validación
  adapters/       Anthropic, parser PDF, Crossref/OpenAlex, índice vectorial en memoria, dobles de prueba
  prompts/v1/     prompts versionados (YAML)
examples/         run_demo.py, run_real.py
scripts/          make_golden.py (documentos golden con errores sembrados)
tests/            unit / integration / evaluation
```

## Estado y límites conocidos

Estado: **prueba de concepto funcional** (prototipo de investigación) que implementa la Arquitectura v3.1 con los ajustes del MVP.
**No está validado como evaluador de veracidad**: la evidencia disponible es un solo paper de control (Sentence-BERT, ACL Anthology
D19-1410, CC BY 4.0) con una copia de 3 errores sembrados, auditada con Claude Sonnet 5.5 (detalle y cronología en
[`docs/DECISIONES_v3_1.md`](docs/DECISIONES_v3_1.md), §6-11).

**Resultados medidos** (copia perturbada de D19-1410, `--profile final`, Sonnet 5.5; el LLM no es determinista y son pocas corridas; la corrida 1 con Haiku no se incluye):

| Medida | Corrida 2 | Corrida 3 | Corrida 4 | Corrida 5 (final, con chequeo E1 y barrido E3) |
|---|---|---|---|---|
| E1 cifra alterada entre secciones (55 % → 69 %) | detectada (contradicción formal) | detectada (contradicción formal) | **señalada en el texto del dictamen**, sin contradicción formal registrada | **detectada** (chequeo numérico determinista, severidad media) |
| E2 cita retractada (Wakefield et al., 1998) | detectada | detectada | detectada | detectada (severidad alta) |
| E3 verbo invertido en una atribución (Liu et al., 2019) | **no detectada** | **no detectada** | **no detectada** | **detectada** (afirmación del barrido `contradicted`, confianza 0.69; cita `misrepresented_contradicts`) |
| Pasos / afirmaciones extraídas | 15 / 20 | 30 / 20 | 30 / 20 | 30 / 22 (20 + 2 del barrido) |
| Afirmaciones sin evaluar | 7 | 0 | 2 | 3 |
| Cobertura de afirmaciones con veredicto útil | 10 % | 30 % | 30 % (2 `supported`, 4 `partially_supported`) | 12 % verificadas (0 `supported`, 2 `partially_supported`, 1 `contradicted`) |
| Costo | $0.62 | $0.90 | $0.77 | $0.73 (26 llamadas, 181k tokens) |
| Tiempo en pasos (suma) | ~12 min en total | ~18 min en total | ~10 min en pasos (+ ~3 min de perfil, extracción y dictamen) | ~12.7 min en pasos (suma de `step_timing`; parada por tope de 30 pasos) |

Criterio del MVP: detectar 2 de 3 errores sembrados. Se cumple en las corridas 2 y 3 (E1, E2) y en la 4 solo parcialmente; la corrida 5, con el chequeo numérico determinista (E1) y el barrido de fidelidad de citas (E3), detecta **los 3 de 3**. Es una sola corrida con esas mejoras y el LLM no es determinista, así que **la repetibilidad de E3 aún no está medida**. La corrida 4 añadió además una contradicción `high` dudosa (cita de Cer et al. juzgada como tergiversada; el propio dictamen la califica como probable línea base). El dictamen sale como `major_contradictions_or_gaps`
por la cita retractada y la cita «fantasma» (esta última, un artefacto de extracción de la lista de referencias), con `publication_status=automated_draft`
y `human_review_required=true`: **es una herramienta de triaje que exige revisión humana**.

- **Qué funciona:** carga y parseo de PDF (texto, listas, referencias de varios estilos, posiciones de celdas de tabla), inventario de
  figuras/tablas, resolución de referencias (Crossref, OpenAlex, Semantic Scholar; un fallo de red es `lookup_failed`, no cita fantasma),
  detección de citas retractadas, inconsistencias entre secciones, evaluación de toda afirmación al menos una vez (`coverage_first`),
  informes en `runs/` con costo y tiempo por tarea, y costes acotados por perfil (`dev`, `standard`, `final`).
- **Qué no:**
  - **E3** (atribución invertida) se detectó en la corrida 5 gracias al barrido de fidelidad (una frase por referencia); falta repetirlo para medir su estabilidad.
  - **Cobertura baja (12–30 %):** ninguna afirmación llegó a `supported` en la última corrida (varias quedan en 0.5–0.6); la mayoría
    queda en `insufficient_evidence` por abstracts de poco peso, tablas imperfectas y referencias de las que solo hay metadatos.
  - **Pesos sin calibrar** con datos reales: credibilidad interna 0.70, descuento interno ×0.7, relevancia ρ = (cos−0.20)/0.55
    (`math_core/credibility.py`, `agents/ledger.py`, `agents/retriever_ranker.py`).
  - **Ruido del LLM:** las afirmaciones extraídas y los juicios de fidelidad de cita cambian entre corridas; una misma referencia llegó a salir
    `unrelated_padding`, `faithful` y `comparative_reference`.
  - **Tablas y estructura:** las etiquetas de sección y algunas tablas siguen mal (`structure_confidence` ~0.6).
- Falta: modo de varias corridas con mediana, calibración con decenas de documentos, LaTeX/DOCX/OCR.
- Aplazado (Fase 3): PostgreSQL/pgvector, API FastAPI y OpenTelemetry; el estado y el índice viven en memoria.
- Los PDF **escaneados** se rechazan (< 150 palabras/página) antes de gastar tokens: aplique OCR o aporte LaTeX/DOCX/Markdown.
- Texto completo de los trabajos citados solo si es abierto (Unpaywall con correo, arXiv, Europe PMC); si no, `abstract_only`.
- La golden suite incluida es **inicial** (documento sintético + el control D19-1410); los umbrales no están calibrados con datos reales.

## Seguridad y datos

No hay claves en el repositorio. Las consultas externas usan un User-Agent genérico (correo solo si define
`CULSANS_CONTACT_EMAIL`). **Privacidad:** los segmentos del documento se envían al proveedor del LLM y las palabras clave
técnicas de las afirmaciones a OpenAlex/Crossref/Semantic Scholar (y Tavily si hay clave); por eso `culsans audit` exige
`--allow-external-llm` fuera de `data/samples/`. Con un modelo local OpenAI-compatible (`CULSANS_LLM_BASE_URL=http://localhost:11434/v1`)
ningún segmento sale de la máquina, y con `--internal-only` tampoco las palabras clave. Cache local: `~/.cache/culsans/bib_cache.sqlite`
(TTL 30 días, tope 500 MB).

## Licencia

Código y documentación bajo licencia [Apache-2.0](LICENSE). El PDF de ejemplo (arXiv:2012.13427) es CC BY 4.0 y no se distribuye en este repositorio.
