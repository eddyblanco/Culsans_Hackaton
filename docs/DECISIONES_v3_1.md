# Decisiones de implementación — Arquitectura Culsans v3.1

La §11 de la v3.1 **prevalece** sobre las §1-10. Este documento resume qué se implementó (por paquete/sección), qué se
aplazó y qué decisiones ambiguas se tomaron «lo más simple» sin detener el trabajo. Las marcadas **(confirmar con Eddy)**
merecen revisión.

Rama: `feat/arquitectura-v3-1`, creada desde `docs/entrega-publica` (que ya contiene `feat/documento-real` y la
documentación pública, por lo que es un superconjunto de la base pedida).

## 1. Qué se implementó

| Paquete | Spec | Implementación (archivos principales) |
|---|---|---|
| **P1** Ignorancia pura / un motor | A1 | `math_core/epistemics.py` (Dempster-Shafer es el único motor; eliminados `bayes_update`, `log_likelihood_ratio`, `logit`, `sigmoid`), `status_from_mass` con la partición determinista en orden estricto, `agents/ledger.py` (libro mayor `evidence_ledger_by_source`, independencia por `source_document_key`), constantes `CRITICAL_CLAIM_THRESHOLD=0.75` y `CITATION_AUDIT_THRESHOLD=0.65`, γ=0.93 (H_eff=14.29). Estado inicial m(Ω)=1 y `current_confidence=0.0`. Ningún esquema LLM emite confianza (prueba `test_no_llm_output_schema_emits_confidence_fields`). |
| **P2** Recuperación | A2 | `math_core/priors.py` (matriz Beta por `inquiry_kind × fuente`, `None` = prohibido y se excluye de las fuentes disponibles), bono de exploración +0.50 en `ThompsonBandit`, `L_max=T_max=12000`, subpreguntas deterministas (≤2 críticas, 1 no crítica) y cuota 1 de cada 4 para `citation_verification` en `planner_router.py`, `critical_pass_complete` en `math_core/stopping.py`, política de 0 candidatos (relajar a 3 términos IDF → warning → `r_t=0` → siguiente brazo sin consumir paso, cortafuegos 6) en `retriever_ranker.py` + `engine.py`, `ingestion/chunker.py` (1200/200; tablas ≤4000), máx. 5 `EvidenceItem` por llamada al verificador. Brazos: `adapters/sources/internal.py` (`document_segments` solo prosa; `dataset_tables` + extractor numérico regex), `adapters/sources/corpus.py` (`OpenAlexCorpusSource` → Semantic Scholar → Crossref, `WebSearchSource` Tavily solo con `TAVILY_API_KEY`), `adapters/sources/cited_work.py` (cascada Unpaywall → arXiv → Europe PMC XML → abstract), `adapters/http.py` (httpx + tenacity) y `adapters/cache.py` (SQLite `~/.cache/culsans/bib_cache.sqlite`, TTL 30 d, 500 MB LRU). `ExternalCorpusUnavailableError` degrada la corrida (nunca se simula contraste). |
| **P3** Literatura gris y bibliografía | §11.5, A5 | `bibliography/gray.py` (marcadores, verificador HTTP HEAD/GET + Wayback), `unindexed_gray_literature` (low, sin `ContradictionRecord`), `unverified_gray_source` (medium), `unresolved_ghost` solo con metadatos formales; rescate con `query.bibliographic` del texto completo (caso Chard); retractaciones OpenAlex + Crossref `update-to` + PubMed `esummary`; enlace cita-afirmación en dos fases (`[n]` con rangos y autor-año a ±1 oración del `verbatim_anchor`, respaldo `cited_ref_markers`); guardia `abstract_only` como validador Pydantic de `CitationAuditRecord`; una sola nota agrupada para `metadata_only`/`abstract_only`. |
| **P4** Credibilidad observable | §11.6 | `math_core/credibility.py`: 0.35·S_tier + 0.25·S_peer + 0.20·S_impact + 0.20·S_evid con tablas del spec, `source_metadata_from_openalex` (solo campos públicos), vector interno 0.70/0.70/0.50/0.70 (C=0.660), relevancia ρ=clip((cos−0.25)/0.60) calculada contra el vector de la afirmación; `adapters/embeddings/bge.py` (BAAI/bge-m3 vía extra `embeddings`; `HashEmbedder` solo tests/demo). |
| **P5** Métricas y reglas | A4 | `domain/schemas.py` (`claim_verification_coverage`, `critical_claim_coverage`, `external_contrast_ratio`, `audit_complete`, `bibliography_verification_sufficient`), `agents/critic_rules.py` (reglas 1-4, precedencia 2>1>3/4), `premature_starvation` (<$0.25), techo `max_cost_usd=1.50` con reserva 20 %, `pricing.yaml` único, `VerdictLabel` ya incluía `inconclusive`. Prueba del caso arXiv:2012.13427 (muchas grises + cobertura baja ⇒ `inconclusive`). |
| **P6** Entrada, CLI, privacidad | A6/A8 | `ScannedPDFUnsupportedError` (<150 palabras/página), segundo lector (`adapters/parsers/alt_pdf.py`, extra `readers`) + tope `promising_with_caveats` si `structure_confidence<0.45` persiste, `theoretical_paper` prioriza consistencia lógica interna, consultas externas siempre en inglés (heurística o tarea LLM `query_keywords_v1`), veredicto en `--lang`, `culsans audit` con `--allow-external-llm`, `--internal-only`, `--lang`, `--max-steps`, `--max-cost-usd`, endpoint OpenAI-compatible local, `reporting.py` (`runs/<run_id>_verdict.json` y `_report.md`, UTF-8 forzado, notas sin duplicados), `runs/` en `.gitignore`. |
| **P7** Golden suite | A7 | `scripts/make_golden.py` + `evaluation/golden.py` (3 errores sembrados + manifest), `evaluation/metrics.py` (precisión, recall, falsos fantasma en gris, ECE y umbrales 0.80/0.75/0.05/0.15), `tests/evaluation/` contra LLM simulado, marker `real_llm` desactivado por defecto (`addopts = -m 'not real_llm'`). |

## 2. Aplazado

- **Fase 3**: PostgreSQL/pgvector, API FastAPI y OpenTelemetry (el estado y el índice siguen en memoria; `adapters/db` vacío).
- `bm25s`: se conserva el BM25 propio (`math_core/ranking.py`), que cumple el contrato; no se añadió dependencia.
- **Documentos 1 y 2 de la golden suite quedan por elegir**: Documento 1 (ML/ACL o arXiv >2022, licencia CC BY) y Documento 2
  (Europe PMC, acceso abierto). No se descargó ningún documento nuevo. Hoy la suite usa un documento sintético
  (`tests/evaluation/fixtures/clean_paper.md`) y su versión golden (`data/golden/clean_paper_golden*.`).
- No verificado contra servicios reales (sin red en el entorno de desarrollo): todos los adaptadores HTTP se probaron con
  `httpx.MockTransport`; `BAAI/bge-m3`, PyMuPDF4LLM, Docling y Tavily no se instalaron/ejecutaron aquí (el código importa de
  forma perezosa y falla/cae con aviso). La primera corrida con red debe revisarse.
- La corrida real (`real_llm`) de la golden suite está marcada pero solo hace `skip` hasta que existan los Documentos 1 y 2.

## 3. Decisiones ambiguas (qué se eligió)

1. **Confianza = 1 − m(Ω)** (certeza del conocimiento acumulado, nace en 0.0). `overall_confidence` es la media ponderada por
   criticidad sobre **todas** las afirmaciones (una sin evaluar aporta 0.0). El umbral de «cobertura crítica» del criterio de
   parada pasa de 0.80 a **0.60** (coherente con `m(S)≥0.60` de «supported»; con 0.80 el cierre por cobertura no se alcanzaría casi nunca).
2. **Libro mayor**: `source_document_key` = DOI/ID canónico, URL base o `internal_document`. Una versión de **mayor calidad**
   (texto completo > abstract) reemplaza siempre a la anterior; entre versiones de igual calidad se conserva la más informativa
   (mayor m(S)+m(C)). Todo el documento propio cuenta como **una** fuente independiente (por eso una sola fuente interna con
   w=0.66·ρ nunca supera m(C)≈0.66·ρ·p_C: contradecir con el solo documento propio exige ρ y p_C altos).
3. **Matriz de priors**: `conceptual` usa también el vector interno de credibilidad (0.660) **(confirmar con Eddy)**.
4. **Subpreguntas**: toda `citation_attribution` genera 1 `citation_verification` (también la de criticidad <0.65); si no hay
   `cited_work_fulltext` se degrada a `literature_validation`. `hypothesis` se trata como `finding`. La cuota 1-de-4 se cuenta
   por pasos de selección.
5. **Cero candidatos**: la relajación usa IDF sobre los segmentos del propio documento; agotados los brazos permitidos (o el
   cortafuegos de 6) el paso se contabiliza como un paso vacío normal.
6. **Corpus**: la cadena es OpenAlex → Semantic Scholar → Crossref; `ExternalCorpusUnavailableError` solo si fallan los tres
   (error de red/5xx; una respuesta vacía no es caída). Unpaywall exige correo: sin `CULSANS_CONTACT_EMAIL` se omite.
7. **Idioma de consulta**: si el documento no es inglés se usa una llamada LLM (`query_keywords_v1`, con respaldo heurístico).
8. **Literatura gris**: ref. con metadatos formales y URL **viva** → `unindexed_gray_literature` (existe; no degrada); sin
   marcadores ni metadatos formales ni DOI → `ambiguous` (no fantasma). `bibliography_verification_sufficient` exige ≥70 %
   resueltas (incl. gris con URL comprobada) y ≥50 % con `attribution_fidelity≠not_checked` entre las citas ligadas a
   afirmaciones ≥0.65 (vacuamente cierto si no hay ninguna); sin referencias ⇒ `False`.
9. **Reglas del Crítico**: «cita retractada usada como soporte» = retractada y ligada a ≥1 afirmación; «contradicción interna»
   incluye `internal_inconsistency` y `method_vs_claim`; sin afirmaciones críticas, `critical_claim_coverage` cae a la cobertura
   general; `degraded` (`--internal-only` o corpus caído) limita a `inconclusive` salvo que la Regla 2 dispare `major`.
10. **`audit_complete`**: «puramente interna» = todas sus subpreguntas son `internal_consistency`/`data_check`; las demás
    necesitan evidencia de `academic_corpus` o `cited_work_fulltext`. Siempre `False` si hay degradación o inanición prematura.
11. **ECE** en la golden suite: solo sobre afirmaciones con estado determinante (`supported`/`contradicted`) y **solo si hay ≥10**;
    con menos muestras no se evalúa (no es significativo) y la prueba lo documenta en lugar de forzar el umbral.
12. **Demo**: `HashEmbedder(baseline=1.0)` simula la similitud semántica base de un modelo real solo en `run_demo.py` y la
    golden suite; con `HashEmbedder` puro la relevancia ρ queda casi en 0 y la demo mostraría todo `insufficient_evidence`.
13. **Retractada de ejemplo**: Wakefield et al., *The Lancet* (1998) para `make_golden.py` por defecto; usar `--fetch-retracted`
    o `--retracted-doi` para otra (verifique contra Retraction Watch).
14. `ruff` queda con 28 avisos de estilo (25 ya existían antes de esta rama; los demás son de estilo en pruebas); no hay errores de correctitud pendientes.

## 4. Carga de PDF y figuras (v3.1.1)

15. **Sin PyMuPDF** (AGPL): el inventario de figuras/tablas usa solo `pypdf`; no hay renderizado, por lo que las figuras vectoriales
    ambiguas no se pueden enviar a un LLM y la revisión (`--analyze-figures`) cubre solo imágenes ráster. Con el flag **se exige
    `--allow-external-llm` incluso dentro de `data/samples/`** (las imágenes pueden ser fotos de personas).
16. Una imagen o dibujo es relevante si tiene pie numerado; descartable si se repite en ≥ 2 páginas, ocupa < 2 % de la página sin pie, o
    es una foto de la primera página junto al bloque de autores (correo/afiliación) sin pie; el resto es ambiguo y se conserva `unreviewed`.
17. Las tablas relevantes se añaden como segmentos `table` (Markdown) **además** del texto en la prosa (duplicado aceptado) para alimentar
    `dataset_tables`/`data_check`. Cobertura de texto = caracteres en segmentos / caracteres útiles (sin cabeceras ni números de página).
18. Umbrales del informe de carga: cobertura < 90 % o > 20 % de referencias sospechosas (con ≥ 5) ⇒ aviso y `structure_confidence=0.44`.

## 5. Correcciones tras la primera corrida real (v3.1.2)

19. **Fallo de red != cita fantasma.** `CrossrefOpenAlexLookup` distingue «no encontrado» (404 / respuesta vacía válida) de un error
    transitorio (timeout, conexión, 429, 5xx): reintenta 3 veces con backoff y, si persiste, lanza `LookupUnavailable`. El resolvedor
    marca `lookup_failed` (severidad baja, **sin** `ContradictionRecord`, no cuenta como fantasma) con la nota «no se pudo verificar por
    fallo de red». Además, si el DOI existe pero el título no coincide, la referencia es `ambiguous`, nunca `unresolved_ghost`.
20. **Descuento de la masa interna (umbrales intactos).** En afirmaciones con subpreguntas `literature_validation`/`conceptual`, y solo
    cuando la evidencia externa es **significativa** (masa externa combinada con m(S)+m(C) ≥ `EXTERNAL_SIGNIFICANCE_MIN` = 0.15), la masa
    del `internal_document` se descuenta ×0.5 (m(S), m(C) → m(Ω)); la suma sigue valiendo 1. Sin evidencia externa significativa no hay
    descuento. Sin descuento en `internal_consistency`/`data_check`/`method_rigor`. Pruebas de frontera (0.149 no activa, 0.15 activa) y de
    propiedad. *Lecciones de la corrida real:* descontar siempre, o con cualquier evidencia externa, dejó todas las afirmaciones en
    `insufficient_evidence` (cobertura 0.00), porque los abstracts externos aportan masas de 0.01–0.05; por eso se exige significancia.
    Reversible: `INTERNAL_DISCOUNT = 1.0` lo desactiva.
21. **Dictamen con bibliografía.** El sintetizador recibe n.º de referencias, estados de existencia y fidelidad, grises, fantasmas,
    `lookup_failed` y las 5 referencias más relevantes, con la orden de no afirmar que faltan referencias. Las afirmaciones nunca
    evaluadas conservan el enum `unverified` en el JSON y se muestran como `no_evaluada` (distinta de `insufficient_evidence`).
22. **Cuota de fidelidad de citas.** 1 de cada 3 pasos (en vez de 4) mientras haya citas de afirmaciones ≥0.65 con
    `attribution_fidelity == not_checked`; cada paso verifica hasta 3 referencias pendientes con `asyncio.gather` y la subpregunta sigue
    pendiente mientras queden (tope de intentos).
23. **Velocidad.** Lotes de evidencias y referencias en paralelo (el estado y la traza se aplican después en orden, para conservar
    el determinismo); semáforo de 5 en la resolución de referencias; tope de tokens de salida por prompt (verificador 3000, fidelidad
    1500, perfil 2500, claims/dictamen 8000) con reintento al doble si se trunca; evento `step_timing` por paso en el trace.
24. **Parser.** Los encabezados numerados largos partidos en dos líneas se unen y una lista se distingue de una secuencia de
    encabezados por adyacencia (sin línea en blanco entre elementos).

## 6. Validación con un paper de control (Sentence-BERT, D19-1410) y copia perturbada

25. **Control:** Sentence-BERT (Reimers y Gurevych, EMNLP 2019; ACL Anthology, CC BY 4.0 verificada en la página; 11 páginas). Copia
    perturbada en texto (`scripts/make_golden.py <pdf>`, `data/samples/*_perturbed.md` + manifest): E1 cifra de la Conclusión (55 % → 69 %), E2 cita
    retractada real (Wakefield, Lancet 1998; retractación confirmada por OpenAlex y por Crossref/Retraction Watch `updated-by`), E3 verbo invertido en una frase atribuida a (Liu et al., 2019).
26. **Resultado (hasta ahora):** E2 se detecta (cita retractada usada en el texto → `ContradictionRecord` alto → regla 2 → `major_contradictions_or_gaps`).
    E1 **no se verifica**: el extractor de afirmaciones registra la discrepancia como afirmación, pero queda `unverified` porque los 18 pasos se agotan antes
    (la afirmación aparece en `open_questions_and_gaps` como pendiente). E3 **no se verifica**: ninguna afirmación extraída cubre esa frase (tope de 15 afirmaciones).
27. **Causas raíz corregidas durante la validación:** (a) una búsqueda por título reemplazaba a la obra del DOI y la retractada salía `clean`; (b) `updated-by`
    de Crossref no se leía; (c) la retractada citada en el texto sin afirmación asociada no disparaba la regla 2; (d) referencias ACL partidas/pegadas generaban citas
    fantasma falsas; (e) OpenAlex sin clave (429) y Crossref con >3 peticiones concurrentes degradaban la resolución.
28. **Propuestas sin aplicar (requieren decisión):** garantizar que toda afirmación reciba al menos una evaluación antes de repetir otra (envejecimiento de prioridad / round-robin),
    y reservar parte del tope de afirmaciones a `citation_attribution`/cifras repetidas entre secciones. Ambas suben el coste por auditoría.

## 7. Cierre de la v3.1 y límites conocidos

29. **Cierre:** la v3.1 se entrega con los límites de §6 documentados; las mejoras van en otro PR. Límites: E1 y E3 no se verifican (18 pasos, 15 afirmaciones);
    cobertura baja por m(Ω) > 0.55 frente a credibilidad máxima 0.66; `unrelated_padding` en citas-comparador; ruido del LLM entre corridas; una cita
    fantasma falsa en la copia perturbada generada con el parser anterior.
30. **Propuestas pendientes (otro PR):** (1) evaluación mínima por afirmación con envejecimiento de prioridad; (2) cupo del tope de afirmaciones para
    `citation_attribution` y cifras repetidas entre secciones; (3) regenerar la copia perturbada con el parser nuevo; (4) revisar umbrales con un segundo
    paper de control. Ninguna se aplicó porque suben el coste por auditoría o tocan umbrales del spec.
31. **Historia del repositorio:** la rama parte de `docs/entrega-publica` (incluye `feat/documento-real`); el remoto reescribió los hashes de la rama y se
    resolvió con un merge (sin force push). Los `runs_*.txt` (logs de consola) ya no se versionan.

## 8. MVP (9 dic 2026, rama `feat/mvp`)

Decisiones de Eddy: criterio de MVP = detectar 2 de 3 errores sembrados; ajustar pesos antes que umbrales; CLI primero; evaluación por afirmación en la entrega y modo barato en desarrollo; medir costo sin tiempo extra; los PDF de ACSM e hipertrofia quedan fuera por ahora.

32. **Evaluación mínima por afirmación:** `PlannerRouterAgent(coverage_first=True)` despacha primero las subpreguntas sin intentos de afirmaciones que aún no tienen ninguna evaluación con evidencia; la cuota de citas conserva su precedencia. `--no-coverage-first` lo desactiva.
33. **Cupo de extracción:** `select_claims` reserva hasta 4 plazas para `citation_attribution` y `metric_or_value` (E3 y E1 quedaban fuera por el tope). El prompt pide esos tipos explícitamente y el tope sale del perfil (`--max-claims`).
34. **Pesos (sin tocar umbrales):** vector interno 0.70/0.75/0.50/0.75 (C = 0.700, antes 0.660); descuento interno ×0.7 (antes ×0.5); relevancia ρ = (cos−0.20)/0.55 (antes (cos−0.25)/0.60). Una fuente interna sola llega a `partially_supported`; con una fuente externa revisada por pares llega a `supported` (prueba `test_internal_weight_allows_reaching_supported_with_two_sources`). **Sin validar con modelo real.**
35. **Citas-comparador:** nuevo valor `comparative_reference` en `AttributionFidelity` (masa vacua: no suma ni resta evidencia, no es relleno).
36. **Perfiles** `dev` / `standard` / `final` y `--max-claims`; **`culsans doctor`**; **`UsageTracker`** (`usage.py`): costo, tokens y segundos por tarea y por paso, en memoria, volcados a `<run>_usage.json` y al informe.
37. **Campos v3.2 en `ScientificVerdict`:** `publication_status` (`automated_draft` por defecto), `human_review_required` (True con cita fantasma, retractada ligada a afirmación, contradicción `critical` o etiqueta `major_contradictions_or_gaps`) y `stopping_reason`.
38. **Fuera del MVP (siguen pendientes):** entropía pignística 0.55, prior Beta(1,4), `premature_starvation` por cobertura, `audit_complete` de 5 invariantes, `LiteLLMStructuredAdapter`, `CULSANS_LLM_API_BASE`, `seed_perturbations.py`, modo de 3 corridas con mediana, LaTeX/DOCX/OCR, base de datos.

## 9. Primera corrida real del MVP (Haiku, `--profile dev`, copia perturbada de Sentence-BERT)

Resultado: E2 detectado; E1 señalado como pregunta abierta pero sin verificar; E3 no detectado (`unrelated_padding`); cobertura 17 %, $0.29, 8 pasos. Correcciones derivadas:

39. **Cifras no críticas** (`metric_or_value` < 0.75) usan `internal_consistency` aunque el documento tenga tablas (antes solo `data_check`, que leía tablas rotas); las críticas siguen con `data_check` primero y `internal_consistency` después.
40. **Posición del texto de las tablas:** pypdf entrega la matriz de texto (0, 0) al texto de celdas dibujadas con `re S`, y las columnas numéricas se perdían (tablas rotas, `structure_confidence` 0.45). `figures._show_positions` recorre el content stream (CTM, Tm, Td, TD, T*, TL, Tf) y reemplaza las posiciones cuando hay un operador de texto por llamada del visitor; si no coincide, usa las del visitor. Resuelve también los 2 tests de `test_pdf_load.py` que fallaban en `main` con pypdf reciente. **Pendiente de confirmar con el PDF real** (el entorno de desarrollo no puede descargarlo).
41. **Perfilador reducido:** `profile_view` envía extractos de 450 caracteres por segmento con tope de 24 000 caracteres (antes el documento completo: 60k tokens, $0.10, 38 s). Las afirmaciones se siguen extrayendo del texto completo.

## 10. Segunda corrida real (Sonnet 5.5, `--profile final`, copia perturbada de Sentence-BERT)

Resultado: **E1 detectado** (contradicción `internal_inconsistency` media: ~55 % vs ~69 % frente a USE) y **E2 detectado** (cita retractada); **E3 no detectado** (la afirmación sobre RoBERTa/Liu et al. quedó `no_evaluada`). 2 de 3 con una sola corrida (el LLM no es determinista). 15 pasos, $0.62, 20 afirmaciones: 1 `supported`, 1 `partially_supported`, 11 `insufficient_evidence`, 7 sin evaluar. Correcciones:

42. **Caché de embeddings** por texto en el recuperador: los pasos sobre `document_segments` tardaban ~85 s (re-embebían ~40 segmentos propios con bge-m3 en CPU) frente a ~15 s con pocas candidatas.
43. **Citas:** `citation_verification` tiene 2 intentos (antes 3) y solo juzga referencias pendientes (`not_checked`); 8 de los 15 pasos fueron de citas y la misma referencia salió `unrelated_padding`, `faithful` y `comparative_reference` en tres pasos.
44. **Parada:** con `coverage_first`, el novelty decay no puede parar la corrida mientras haya afirmaciones sin ninguna evaluación y con subpregunta sin intentos.
45. **Pendiente (decisión de Eddy):** el sintetizador del dictamen cuesta $0.23 y 109 s (18k tokens de salida con 20 afirmaciones); la credibilidad por abstract/metadatos deja a la mayoría de afirmaciones en `insufficient_evidence`; el modo de 3 corridas con mediana.

## 11. Tercera corrida real (Sonnet 5.5, `--profile final`, tras la caché de embeddings)

Resultado: **E1 y E2 detectados otra vez (2 de 3 en dos corridas seguidas con Sonnet); E3 no**. 30 pasos, $0.90, cobertura 30 % (6 `partially_supported`, 14 `insufficient_evidence`, 0 `no_evaluada`). La caché de embeddings funcionó: los pasos sobre el propio documento bajaron de ~85 s a 6–12 s. El tiempo total (18.5 min) lo dominaron esperas de APIs externas (un paso de 410 s con 0 tokens, otros de 137 s y 118 s). Correcciones:

46. **Referencias en paralelo y con tope:** `CitedWorkSource` consulta las referencias del lote con `asyncio.gather` y 40 s por referencia; el recuperador corta toda consulta externa a 90 s (se anota en `state.metadata["external_timeouts"]`).
47. **Extracción de afirmaciones:** las afirmaciones con ancla inválida se descartan y solo se reintenta la llamada si ninguna es válida (la corrida real ejecutó el extractor dos veces: $0.22 en vez de $0.11).
48. **E3 sin resolver:** la afirmación atribuida a Liu et al. (RoBERTa) no aparece entre las 20 extraídas; la referencia salió `unrelated_padding`. Falta el manifiesto de la copia perturbada para ver la frase exacta.

## 12. Cuarta corrida real y dos mejoras (E1 y E3)

Corrida final (Sonnet, `final`): $0.77, ~10 min en pasos; E2 detectado; E1 solo señalado en el texto del dictamen (sin contradicción formal); E3 no. Mejoras:

49. **E1 determinista** (`ingestion/crosscheck.py`): dos frases casi iguales (Jaccard de palabras ≥ 0.45, ≥ 5 palabras compartidas) en segmentos distintos con porcentajes distintos se registran como `internal_inconsistency` de severidad media, sin LLM y sin depender de la evaluación de la afirmación ni de las tablas. Corre siempre (costo 0).
50. **Barrido de citas** (`bibliography/sweep.py`, `--citation-sweep`): añade hasta N afirmaciones `citation_attribution` (criticidad 0.66) para frases con cita no cubiertas por ninguna afirmación (las más asertivas primero, una por referencia) y se evalúan con la subpregunta `citation_verification` existente. Costo: ≈ una llamada de fidelidad por frase. **No garantiza E3**: necesita texto de la obra citada y que el LLM juzgue la inversión; sin texto completo solo se acusa si el abstract contradice de forma explícita.

## 13. Correcciones de la revisión de código (rama `fix/revision-codigo`)

Origen: `recvisiones_codigo.docx`, contrastado contra el código; plan en `PLAN_REVISION_CODIGO.md`. Cada punto se verificó antes de implementarlo.

51. **R2 reglas del crítico:** el fantasma académico pasa a la regla 2 (defecto crítico) y la regla 1 (baja cobertura → `inconclusive`) es incondicional, de modo que una cita retractada o fantasma ya no sube un dictamen "inconclusive" a "promising".
52. **R6 bandit:** un fetch vacío sin brazo alternativo ya no actualiza el bandit dos veces ni añade una ronda de novedad 0.
53. **Trazabilidad:** los eventos del planner llevan el `step` real y `DocumentSegment.created_by_event_id` enlaza cada segmento con el evento que lo creó.
54. **R5 fuentes citadas:** la evidencia de una obra citada retractada pesa C=0 (veto); con solo abstract únicamente se acusa tergiversación si el LLM marca `abstract_explicitly_contradicts` y copia una frase textual que el código encuentra en los pasajes.
55. **R1 citas sin id:** si ninguna referencia ligada a la afirmación tiene id canónico, no se crea `citation_verification` (cae a `literature_validation`); `citation_verification` solo puede leer `cited_work_fulltext` (se prohíben `academic_corpus` y `web_search` en la matriz de priors).
56. **Temperatura:** el adaptador de Anthropic usa `temperature=0` (`CULSANS_LLM_TEMPERATURE=none` la omite; si el modelo la rechaza se quita sola).
57. **R3 alcance:** el alcance multiplica el peso w (full 1, partial 0.5, mismatch 0) para apoyo y contradicción por igual; antes solo se movía `p_contradict`.
58. **R4 combinación DS:** `combine_all` es n-aria exacta e independiente del orden; Dempster si el conflicto total K ≤ 0.7, Yager si no; con conflicto extremo una afirmación no puede quedar `supported`.
59. **Sin cambios por decisión:** umbral crítico 0.60 (§3.1), `STARVATION_COST` (roadmap v3.2) y el resto de lo recomendable (O1–O3, WAL, etc.).

**Pendiente de validar:** R3, R4 y R1 cambian masas y la selección de pasos; hace falta una corrida real con Sonnet sobre la copia perturbada para confirmar que E1, E2 y E3 siguen detectados.
