# Detalles de ejecución: modelos, tiempo y costo

> **Alcance de las cifras.** Esta página reúne tres tipos de medición, cada uno con su versión: (1) la ficha de la corrida final (arriba, la que respalda el README);
> (2) el caso de fallo, con la v0.1 y tres corridas de la v3.1 sobre el mismo paper (sección A); (3) las corridas del MVP sobre la copia perturbada de
> Sentence-BERT (sección B). Todo lo que no se midió se marca como pendiente en vez de estimarse. Las tarifas viven en `src/culsans_research/pricing.yaml`.
> Techos por defecto del CLI: ver la tabla de perfiles del README (`dev`, `standard`, `final`).

## Ficha de la corrida final (la que respalda las cifras del README)

| Campo | Valor |
|---|---|
| Documento | `data/golden/D19-1410_sentence-bert_perturbed.md`: copia de Sentence-BERT (ACL D19-1410, CC BY 4.0) con 3 errores sembrados (`data/golden/…_golden_manifest.json`) |
| Comando | `culsans audit <copia perturbada> --profile final --allow-external-llm` *(reconstruido desde los perfiles del README; confirmar la ruta exacta con el historial de la terminal)* |
| Perfil | `final`: 30 pasos, 20 afirmaciones + 6 frases de barrido de citas, tope $3.00 y 60 min |
| Modelo | `anthropic/claude-sonnet-5-5`, $2 entrada / $10 salida por millón de tokens |
| Embeddings | `BAAI/bge-m3` local (CPU) |
| Resultado | 3 de 3 errores sembrados detectados (E1 por chequeo numérico determinista, E2 cita retractada, E3 por el barrido de citas, confianza 0.69) |
| Costo | **$0.73** (26 llamadas, ~181 000 tokens) |
| Tiempo | **~12.7 min** sumando los pasos del ciclo (`step_timing`); no incluye perfil, extracción ni dictamen, así que el total es mayor *(el tiempo total de pared está en el `usage.json` de esa corrida: pendiente de copiar aquí)* |
| Parada | tope de 30 pasos (`hard_budget`) |
| Cobertura | 12 % de afirmaciones verificadas (0 `supported`, 2 `partially_supported`, 1 `contradicted`) |
| Versión del código | **Pendiente de anotar:** hash de `git rev-parse --short HEAD` de la laptop al correrla. Esta corrida es **anterior** a las correcciones de la revisión de código (PR 18) y a los PR 19 y 20 |
| Repetibilidad | Una sola corrida con las mejoras de E1 y E3; el LLM no es determinista. E3 solo se detectó en esta corrida |
| **Sin confirmar** | Una corrida de confirmación con el código actual (tras PR 18-20). Hasta tenerla, no afirme que el código actual detecta los 3 errores |

Corridas anteriores sobre la misma copia (cifras del README): corrida 2 $0.62, ~12 min, 2 de 3; corrida 3 $0.90, ~18 min, 2 de 3; corrida 4 $0.77, ~13 min, 2 de 3.

## Modelos y servicios

| Componente | Qué se usa |
|---|---|
| IA (extracción, juicio de pasajes, fidelidad de citas, dictamen, consultas en inglés) | `anthropic/claude-sonnet-5-5`, un solo modelo para todo (se cambia con `CULSANS_LLM_MODEL`; también admite un endpoint local compatible con OpenAI) |
| Existencia y retractación de referencias | Crossref y OpenAlex (gratuitos, sin clave; el correo de contacto en `CULSANS_CONTACT_EMAIL` es recomendable), PubMed para retractaciones |
| Búsqueda de literatura para contrastar afirmaciones | OpenAlex → Semantic Scholar → Crossref |
| Texto completo de trabajos citados | Unpaywall (exige correo) → arXiv → Europe PMC → resumen |
| Búsqueda web (opcional) | Tavily, solo si hay `TAVILY_API_KEY`; sin ella el brazo se apaga y no se simula |
| Embeddings (similitud de significado) | `BAAI/bge-m3` local si se instala el extra `embeddings` (descarga un modelo grande; funciona en CPU). Sin él, se usa un reemplazo por hash y el informe lo avisa |
| Lectura de PDF | `pypdf`; segundo lector opcional (PyMuPDF4LLM / Docling, extra `readers`) |
| Caché | SQLite local, `~/.cache/culsans/bib_cache.sqlite` (30 días, tope 500 MB) |

## Precio del modelo (verificado el 2026-12-08 en la página oficial de precios de Anthropic)

Claude Sonnet 5.5, USD por millón de tokens:

| Concepto | Precio |
|---|---|
| Entrada | **$2** |
| Salida | **$10** |
| Lectura de caché de prompts | $0,10 |
| Escritura de caché (5 min / 1 h) | $2,50 / $4 |
| API por lotes (Batch): entrada / salida | $1 / $5 |
| Recargo por contexto largo | ninguno |

Culsans no usa todavía caché de prompts ni lotes. Los precios cambian: se guardan en un único archivo
(`src/culsans_research/pricing.yaml`) y conviene revalidarlos antes de cada fase. Medición de tiempos y costos: ver la sección de corridas reales.

## A. Caso de fallo: paper arXiv 2012.13427 (7 páginas, 34 referencias)

La versión 0.1 sumaba entrada y salida sin separarlas, así que su costo exacto no existe; el rango razonable es **$0,15 a $0,25** (cota inferior $0,12 si todo
fuese entrada; cota superior irreal $0,62 si todo fuese salida). Gastó poco **porque verificó poco** ([caso de fallo](CASO_DE_FALLO.md)). Las corridas de la
v3.1 imprimieron el costo con la tarifa vieja ($3 / $15); la fila "$2 / $10" la reescala (×2/3, exacta). Reportes completos en [`evidence/`](evidence) y descritos en [`EVIDENCIAS.md`](EVIDENCIAS.md).

| | v0.1 (fallo original) | v3.1, corrida 1 | v3.1, corrida 2 | v3.1.2, corrida 3 |
|---|---|---|---|---|
| Pasos del ciclo | 10 | 7 (parada por tiempo, 600 s) | 18 (parada por presupuesto de pasos) | 17 (parada por tiempo, 1 800 s) |
| Llamadas a la IA | 10 | 10 | 21 | 30 |
| Tokens (entrada + salida) | ~62 182 | ~64 314 | ~114 093 | ~131 737 |
| Costo impreso ($3 / $15) | no medido | $0,39 | $0,64 | $0,75 |
| **Costo a $2 / $10** | ≈ $0,15 a $0,25 (estimado) | **≈ $0,26** | **≈ $0,43** | **≈ $0,50** |
| **Tiempo** | no medido | 700 s (11,7 min) | 1 372 s (22,9 min) | 1 863 s (31 min) |
| Etiqueta final | "contradicciones mayores" (injustificada) | "no concluyente", confianza 0,11 | "no concluyente", 0,19 | "prometedor con reservas", 0,33 |

## B. Validación con errores sembrados: Sentence-BERT (ACL D19-1410, 11 páginas) con 3 errores

Todas con `anthropic/claude-sonnet-5-5` salvo la primera (Haiku, perfil `dev`). Los tiempos "en pasos" son la suma de `step_timing` y no incluyen perfil, extracción ni
dictamen; el LLM no es determinista y son pocas corridas.

| Corrida | Perfil / pasos | E1 cifra | E2 retractada | E3 atribución | Cobertura verificadas | Costo | Tiempo |
|---|---|---|---|---|---|---|---|
| 1 (Haiku) | `dev`, 8 | señalada, sin verificar | detectada | no | 17 % | $0,29 | no anotado |
| 2 | `final`, 15 | detectada | detectada | no | 10 % | $0,62 | ~12 min total |
| 3 | `final`, 30 | detectada | detectada | no | 30 % | $0,90 | ~18,5 min total |
| 4 | `final`, 30 | solo en el texto del dictamen | detectada | no | 30 % | $0,77 | ~10 min en pasos (+ ~3 min) |
| **5 (final)** | `final`, 30 | **detectada** (chequeo numérico) | **detectada** | **detectada** (barrido, conf. 0,69) | **12 %** | **$0,73** (26 llamadas, ~181 000 tokens) | **~12,7 min en pasos** |

Lo que más pesó en tiempo y costo (corridas 2 y 3): el sintetizador del dictamen costó ≈ $0,23 y 109 s con 20 afirmaciones; las esperas a APIs externas dominaron el tiempo
(un paso de 410 s sin tokens). La caché de embeddings bajó los pasos sobre el propio documento de ~85 s a 6 a 12 s. Origen: `docs/DECISIONES_v3_1.md` §9 a 12.


## Conclusiones

- **Costo:** de **$0,26 a $0,90 por paper de 7 a 11 páginas**; el perfil `final` con 30 pasos ronda **$0,75 a $0,90**. Muy por debajo del techo del perfil ($3,00 en `final`). Un documento de
  30 páginas costará más; no se ha medido.
- **Tiempo:** de **12 a 31 minutos**. La estimación inicial del diseño (3 a 10 min) era optimista. No se midió por separado cuánto tarda cada parte (IA, catálogos, embeddings en CPU).
- **No hay corrida con el código actual.** Las correcciones de la revisión de código (PR 18) y los PR 19 y 20 son posteriores a la corrida 5; falta repetirla para confirmar cifras.

Parámetros por defecto del CLI (perfiles; la tabla completa está en el [README](../README.md#uso-con-un-documento-real)):

| Perfil | Pasos | Afirmaciones (+ frases de barrido) | Costo máx. | Tiempo máx. |
|---|---|---|---|---|
| `dev` | 8 | 6 (+0) | $0,50 | 15 min |
| `standard` (defecto) | 16 | 12 (+3) | $1,50 | 30 min |
| `final` | 30 | 20 (+6) | $3,00 | 60 min |

Se reserva el 20 % del tope de costo para redactar el dictamen. "Parada prematura": gastar poco dejando afirmaciones críticas sin cubrir no cuenta como éxito.

## Reproducir con control de gasto

```bash
culsans audit data/samples/2012.13427.pdf --profile standard --max-cost-usd 1.5 --max-time-sec 1800
```

Conviene además fijar un límite de gasto mensual en la consola de Anthropic para la clave que se use. Los resultados
quedan en `runs/` (`<run_id>_verdict.json`, `<run_id>_report.md` y `<run_id>_usage.json`; este último trae tokens, costo y segundos por tarea y por paso, y es la fuente para rellenar la ficha de la corrida).

El costo que muestra el programa se calcula con `pricing.yaml`, que ya usa los $2 / $10 de Sonnet 5.5 (la v3.1 original traía $3 / $15, que sobreestimaba el costo en un 50 %; los modelos Sonnet anteriores conservan $3 / $15).
