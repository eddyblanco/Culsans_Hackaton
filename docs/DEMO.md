# Demo y guía de uso de Culsans

Dos formas de probarlo: la **demo sin red** (no gasta nada, sirve para entender el flujo) y una **auditoría real** con IA y bases públicas
(cuesta dinero y tarda minutos). Las banderas completas del CLI y los perfiles están en el [README](../README.md#uso-con-un-documento-real).

## 1. Demo sin red ni clave (2 minutos)

Corre el ciclo completo de 4 agentes sobre un paper de ejemplo con fallos plantados. La IA, la bibliografía y el texto de los trabajos citados
son dobles de prueba deterministas: el resultado está guionado, así que **no mide calidad real**.

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\Activate.ps1
pip install -e ".[dev,pdf,sources]"                   # solo la primera vez
python examples/run_demo.py            # resumen
python examples/run_demo.py --trace    # + DAG de trazabilidad
python examples/run_demo.py --json salida.json
pytest -q                              # 245 pruebas, unos 6 s, sin red (comprobado el 10-dic-2026)
```

En VS Code: Run and Debug > "Culsans: demo" (F5); `.vscode/settings.json` activa pytest y el entorno virtual.

### Qué debe detectar la demo

| Fallo plantado | Dónde aparece en la salida |
|---|---|
| Resumen dice N=120, Tabla 2 dice N=200 | Contradicción `internal_inconsistency`, severidad `high` |
| Referencia [2] no existe | `ghost_citations_count=1`, contradicción `external_conflict` `critical` |
| Referencia [3] retractada | `retracted_citations_count=1`, integridad `retracted`, contradicción `high` |
| Smith 2021 reporta p=0.14 y el paper dice "demostrado" | `misrepresented_citations_count=1`, fidelidad `misrepresented_contradicts` |
| Diseño correlacional pero conclusión causal | Contradicción `method_vs_claim`, `medium` |

Salida real de la demo (10-dic-2026, `main`): etiqueta **🔴 `major_contradictions_or_gaps`**, confianza 0.35, cobertura de críticas 50 %,
de verificadas 25 %, 4 afirmaciones (1 `contradicted`, 3 `insufficient_evidence`), 7 contradicciones, parada `novelty_decay`, 5 pasos, $0.0078 simulados.
El LLM simulado propone `solid_and_consistent` y las reglas lo corrigen: una nota "Etiqueta ajustada por reglas deterministas" lo deja dicho.

## 2. Cómo leer el resultado

- **Etiqueta global** (`overall_verdict_label`): semáforo 🟢 sólido / 🟡 prometedor con reservas / 🔴 contradicciones o vacíos mayores / ⚪ no concluyente.
  La IA propone y las reglas fijas del Árbitro tienen la última palabra.
- **Confianza**: de 0 a 1; sale de las cuentas de creencia y duda (Dempster-Shafer), no de la IA. Es cuánto se *sabe*, no cuánto es *verdad*.
- **Cobertura**: qué porción de las afirmaciones (y de las críticas) se verificó de verdad y cuántas se contrastaron con fuentes externas.
  Una etiqueta sin cobertura no significa nada: mire siempre las barras.
- **Estado / revisión humana**: `publication_status = automated_draft` y `human_review_required`. Es una herramienta de triaje.
- **Afirmaciones**: estado (`supported`, `partially_supported`, `contradicted`, `insufficient_evidence`, `unverified`) y confianza.
- **Contradicciones**: `scope` es el tipo (interna, contra fuente externa, método contra conclusión); `side_a`/`side_b` son ids para volver al texto exacto.
- **Bibliografía**: una fila por referencia: existencia, retractación, fidelidad con lo que dice el trabajo citado y nivel de acceso
  (texto completo, solo resumen, nada). Con menos acceso, menos certeza.
- **Decisión de parada**: por qué terminó (presupuesto, saturación de evidencia, umbral alcanzado).
- **`--trace`**: cada línea es un evento (paso, agente, subetapa y de qué evento depende). Es un grafo con raíz única que va de la lectura al dictamen.

## 3. Cómo trabajan los agentes (orden del ciclo)

1. **Ingesta:** segmenta el documento; perfil, afirmaciones y referencias (IA); chequeo numérico determinista entre secciones.
2. **Auditoría bibliográfica:** existencia y retractación (Crossref, OpenAlex, Semantic Scholar), literatura gris.
3. **Planificador/Router:** convierte afirmaciones en subpreguntas y elige la fuente con un bandit (Thompson Sampling con olvido).
4. **Buscador/Ranker:** pasajes por BM25 + embeddings, fusión RRF y diversidad MMR.
5. **Verificador/Sintetizador:** la IA juzga cada pasaje; las cuentas fijas agregan la evidencia.
6. **Parador/Crítico:** decide seguir o parar, devuelve la recompensa al bandit y emite el `ScientificVerdict`.

## 4. Configurar la IA y la clave

La clave **nunca** va en el código ni en la línea de comandos, y no se sube a GitHub (`.env`, `.env.*` y `*.key` están en `.gitignore`; solo se versiona `.env.example`, sin valores).

```powershell
# Windows (fuera del repositorio)
New-Item -ItemType Directory -Force "$env:USERPROFILE\.culsans" | Out-Null
Copy-Item .env.example "$env:USERPROFILE\.culsans\.env"
notepad "$env:USERPROFILE\.culsans\.env"   # escriba su clave en CULSANS_LLM_API_KEY y guarde
```
```bash
# Linux / macOS
mkdir -p ~/.culsans && cp .env.example ~/.culsans/.env && $EDITOR ~/.culsans/.env
```

Variables: `CULSANS_LLM_MODEL` (por ejemplo `anthropic/claude-sonnet-5-5`; también `openai/…`, `ollama/…`, `local/…` para endpoints OpenAI-compatibles),
`CULSANS_LLM_API_KEY`, `CULSANS_LLM_BASE_URL` (modelo local), `CULSANS_CONTACT_EMAIL` (correo de cortesía; habilita Unpaywall), `TAVILY_API_KEY` (opcional),
`HF_TOKEN` y `HF_HUB_OFFLINE` (descarga de embeddings). Precedencia: bandera > entorno > `.env` del repo > `~/.culsans/.env`.

Comprobar el entorno sin gastar tokens y sin mostrar la clave:

```bash
culsans doctor            # Python, módulos, modelo, clave, correo, caché
culsans doctor --online   # además prueba Crossref, OpenAlex y Semantic Scholar
```

Ejemplo de la salida de `doctor` en un entorno sin configurar (10-dic-2026): `OK` para Python y módulos instalados, `AVISO` para correo, Tavily y
embeddings opcionales, `FALLO modelo LLM: sin CULSANS_LLM_MODEL`, y al final "1 problema(s) por resolver antes de auditar".

## 5. Auditar un documento real

Requisitos: `pip install -e ".[dev,llm,pdf,sources]"` (opcionales: `embeddings` para bge-m3, `readers` para un segundo lector de PDF) y la clave configurada.

Documento de ejemplo (no se versiona; `data/samples/` está en `.gitignore`): *Reproducible Workflow* (Prabhu y Fox, 2020), arXiv:2012.13427, CC BY 4.0, 7 páginas.

```bash
mkdir -p data/samples
curl -L https://arxiv.org/pdf/2012.13427 -o data/samples/2012.13427.pdf
culsans audit data/samples/2012.13427.pdf --profile standard --trace
```

Para un documento fuera de `data/samples/` hay que añadir `--allow-external-llm` (confirma que los segmentos viajan al proveedor de la IA).
Con `--internal-only` no sale ninguna consulta externa (el veredicto no pasa de `inconclusive`).

**Costo y tiempo esperados.** Con Sonnet 5.5 las corridas medidas fueron de **$0,26 a $0,90** y de **12 a 31 minutos** por artículo de 7 a 11 páginas
(tabla completa en [`DETALLES_EJECUCION.md`](DETALLES_EJECUCION.md)). Los perfiles ponen un techo duro; empiece con `--profile dev` y el modelo Haiku para pruebas baratas.

**Salida.** Se imprime el informe y se guardan en `runs/` (ignorada por git): `<run_id>_verdict.json` (el `ScientificVerdict` completo), `<run_id>_report.md`
(semáforo, barras de cobertura, tablas de afirmaciones y bibliografía, anexo del DAG) y `<run_id>_usage.json` (tokens, costo y segundos por tarea y por paso).
Al inicio de la corrida se muestra cuánto del PDF se leyó y un inventario de tablas y figuras (ver [`DIAGNOSTICO_PDF.md`](DIAGNOSTICO_PDF.md)).

**Fuentes que usa:** parser PDF (`pypdf`); brazos `document_segments`, `dataset_tables`, `cited_work_fulltext` (Unpaywall → arXiv → Europe PMC → resumen),
`academic_corpus` (OpenAlex → Semantic Scholar → Crossref) y `web_search` (Tavily, solo con clave; sin ella nunca se simula). Los PDF escaneados se rechazan antes de gastar tokens.

**Privacidad.** Los segmentos viajan al proveedor de la IA y las palabras clave técnicas (en inglés) a OpenAlex, Crossref, Semantic Scholar y Tavily. Un modelo local
(`CULSANS_LLM_BASE_URL=http://localhost:11434/v1`) evita el primer envío; `--internal-only` evita el segundo.

## 6. Reproducir la prueba de errores sembrados

El artículo de control (Sentence-BERT, ACL D19-1410, CC BY 4.0) y su copia con 3 errores sembrados ya están en `data/golden/` con su manifiesto y las sumas SHA-256.
Para regenerar una copia perturbada de otro documento limpio:

```bash
python scripts/make_golden.py tests/evaluation/fixtures/clean_paper.md --out data/golden   # 3 errores sembrados + manifiesto
pytest tests/evaluation                                                                   # contra la IA simulada (sin red)
pytest -m real_llm tests/evaluation                                                       # con IA real (desactivado por defecto)
```

Para repetir la corrida final: `culsans audit data/golden/D19-1410_sentence-bert_perturbed.md --profile final --allow-external-llm --trace`
(≈ $0,75 y ≈ 15 min con Sonnet 5.5; el resultado puede variar entre corridas). Lo medido está en [`EVIDENCIAS.md`](EVIDENCIAS.md).
