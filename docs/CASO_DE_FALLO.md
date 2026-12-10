# Caso de fallo documentado: el paper arXiv 2012.13427

> **Este es el caso de fallo único de la entrega.** Mecanismo: literatura gris tratada como "cita fantasma" más cobertura casi nula,
> que producen un dictamen severo sin base. Evidencia real en [`evidence/`](evidence). Qué se arregló y qué sigue sin resolverse
> está al final, con las cifras medidas; las corridas de validación posteriores (otro paper, errores sembrados) están en
> [`DETALLES_EJECUCION.md`](DETALLES_EJECUCION.md) y el README.
>
> **Resumen.** Sobre un paper real, Culsans terminó sin errores y con un dictamen de apariencia seria
(`major_contradictions_or_gaps`, confianza 0.63), pero **no verificó casi nada**: las 15 afirmaciones quedaron en
`insufficient_evidence` y el dictamen se apoya sobre todo en 8 "citas fantasma" que muy probablemente son literatura
gris y no referencias falsas. Es un fallo de utilidad y de calibración de la versión 0.1, no un crash, y por eso es peligroso: el
resultado parece informativo sin serlo.

- Documento: *Reproducible Workflow* (Prabhu y Fox, 2020), arXiv:2012.13427, CC BY 4.0, 7 páginas, 34 referencias.
- Comando (v0.1, commit `7b4ba7f`): `python examples/run_real.py data/samples/2012.13427.pdf --trace`, modelo `anthropic/claude-sonnet-5-5`,
  `--max-steps 10`. Costo y tiempo: ver [`DETALLES_EJECUCION.md`](DETALLES_EJECUCION.md) (sección A).
- Evidencia completa (reporte y DAG de 111 eventos): [`evidence/2012.13427_review.txt`](evidence/2012.13427_review.txt). Índice de toda la evidencia y
  qué prueba cada archivo: [`EVIDENCIAS.md`](EVIDENCIAS.md).

## Qué se observó

| Observación | Dato de la corrida |
|---|---|
| Afirmaciones extraídas / con veredicto útil | 15 / 0 (todas `insufficient_evidence`, confianza 0.40–0.55 en el reporte) |
| Afirmaciones que llegaron a verificarse en el ciclo | 5 distintas (de 15); el crítico lista 3 afirmaciones críticas "sin verificar" |
| Fuente elegida por el Router | `document_segments` en los 10 pasos (el propio paper) |
| Pasos sin ningún candidato recuperado | 3 de 10 (BM25 devolvió 0) |
| Masa de ignorancia en Dempster-Shafer | m(Ω) entre 0.79 y 0.99 en los pasos con evidencia |
| Parada | `novelty_decay` en el paso 10, con afirmaciones críticas sin verificar |
| Citas "fantasma" | 8 de 34, todas con severidad `critical` |
| Referencias `ambiguous` o `resolved_fuzzy` | 8 de 34 (18 exactas) |
| Fidelidad de cita comprobada | 0 de 34 (`not_checked`; solo metadatos/abstract) |
| Estructura del documento | `structure_confidence = 0.40`, perfil `other` |

## Qué falló y por qué

Cada causa indica qué tan seguros estamos: **verificado** (se ve en la traza o en el código) o **hipótesis**.

1. **Verificación circular (verificado).** Las subpreguntas de "validación contra literatura" prefieren
   `academic_corpus` y `web_search` (`agents/planner_router.py`), pero esas fuentes aún no tienen adaptador; el único
   disponible para afirmaciones es `document_segments`. Resultado: el sistema buscó evidencia sobre el paper
   *dentro del propio paper*. Una afirmación del paper no puede quedar corroborada por sí misma, de ahí
   `insufficient_evidence` constante y la masa de ignorancia casi total.
2. **El Router nunca llegó a la fuente de las citas (verificado en la traza, causa parcial hipotética).** Los 10 pasos
   fueron subpreguntas de literatura, consistencia interna y rigor del método; ninguna `citation_verification`, la
   única que usa `cited_work_fulltext`. Con solo 10 pasos y prioridades casi empatadas (0.90–0.975), esas
   subpreguntas no alcanzaron turno. Además el bandit tenía una sola opción real y no había nada que explorar.
3. **La parada contradice el diseño (verificado).** El diseño exige que el decaimiento de novedad cuente "tras al menos
   una pasada completa sobre las afirmaciones críticas" (§3.4). En `math_core/stopping.py`,
   `novelty_decay_triggered` solo mira las últimas 3 novedades. Con evidencia repetida (la misma fuente) la novedad cae
   rápido y el ciclo para aunque queden afirmaciones críticas sin tocar. Mide *saturación de lo recuperado*, no
   *cobertura de lo que hay que verificar*.
4. **Pasos desperdiciados (verificado).** 3 de 10 pasos recuperaron 0 candidatos y aun así consumieron un paso del
   presupuesto, sin reintento con otra consulta u otra fuente.
5. **Citas fantasma que probablemente no lo son (probable, falta comprobación manual).** Las 8 incluyen páginas web
   (ACM Artifact Review and Badging 2016 y 2020, Miceli 2019), boletines (Amstat News, IMS Bulletin), un taller
   (Goble 2016) y un reporte en Cogprints (Drummond 2009): literatura gris que Crossref y OpenAlex no indexan bien. El
   propio crítico lo anota. Pero el sistema las marcó `critical` y esa severidad empujó la etiqueta global a
   `major_contradictions_or_gaps`. "No encontrado en estas dos bases" se trató como "no existe". Pendiente de
   comprobar a mano: Chard et al. (Whole Tale) es un trabajo académico que sí debería estar indexado, así que ahí el
   fallo puede ser de extracción o de emparejamiento de la referencia y no de cobertura.
6. **Señales débiles de entrada (verificado).** El PDF produjo listas truncadas y etiquetas de sección poco fiables
   (`structure_confidence 0.40`); el crítico lo advierte, pero las afirmaciones se anclaron a segmentos de baja calidad.
7. **Recuperación densa poco útil (verificado en código, impacto hipotético).** `run_real.py` usa `HashEmbedder`
   (embeddings por hash, no semánticos). La "búsqueda densa" añade poca señal sobre BM25.
8. **Dictamen engañoso en la superficie (verificado).** La etiqueta global y la confianza 0.63 no reflejan que el 100 %
   de las afirmaciones quedó sin veredicto. La salida avisa en "notas del crítico", pero esa información es secundaria
   frente a la etiqueta.

Lo que **sí** funcionó: extracción de 15 afirmaciones y 34 referencias del PDF, resolución exacta de 18 referencias, cero
retractadas, trazabilidad completa del DAG, límite de gasto respetado (10 llamadas, ~62 000 tokens) y un crítico que
señaló honestamente sus propias limitaciones.

## Qué cambió después: la versión 3.1 del diseño y del código

La corrida anterior es de la **versión 0.1** del programa. Para cada causa, la arquitectura v3.1 define un arreglo y la
rama de código `feat/arquitectura-v3-1` lo implementa. **Estado: implementado, probado con IA y servicios simulados y
re-ejecutado dos veces con internet real sobre este mismo paper (resultados abajo).**

| Causa observada | Arreglo en v3.1 |
|---|---|
| 1. Verificación circular (el paper se validaba con el propio paper) | Matriz de fuentes por tipo de pregunta: para validar literatura, el documento propio está **prohibido** como fuente. Nuevos adaptadores: OpenAlex → Semantic Scholar → Crossref (corpus académico) y Tavily (web, solo con clave). Si el corpus externo cae, la corrida se declara degradada y **nunca se simula** el contraste. |
| 2. El Router no llegó a verificar citas | Cuota de 1 de cada 4 pasos (1 de cada 3 si hay citas sin comprobar) para `citation_verification`; toda afirmación con cita genera esa pregunta; lo no probado recibe un bono de exploración. |
| 3. Parada por novedad sin cobertura | El decaimiento de novedad no puede parar el ciclo mientras alguna afirmación crítica no haya sido evaluada con evidencia al menos una vez. Nueva parada defectuosa `premature_starvation`. |
| 4. Pasos con 0 candidatos | Política de cero candidatos: relajar la consulta, avisar, probar otra fuente sin consumir paso (con cortafuegos de 6). |
| 5. "Citas fantasma" que eran literatura gris | Clasificación de literatura gris con comprobación de la URL (y archivo de internet): "gris no indexada" (gravedad baja, no penaliza), "gris sin verificar" (media); "fantasma" solo si declara metadatos formales de revista/congreso. Rescate por búsqueda con el texto completo de la referencia. |
| 6. Lectura débil del PDF | PDF escaneado rechazado antes de gastar; segundo lector opcional de PDF y tope a "prometedor con reservas" si la estructura sigue siendo dudosa. |
| 7. Embeddings por hash | Opción de embeddings reales BAAI/bge-m3 (extra `embeddings`); sin él se avisa en el informe. |
| 8. Etiqueta engañosa | Estado inicial de total ignorancia, cobertura visible en el informe y cuatro reglas del Árbitro. La prueba automática de este mismo caso (muchas citas grises y poca cobertura) espera la etiqueta **"no concluyente"**, no "contradicciones graves". |

### Resultado de las corridas reales con la v3.1 (mismo paper)

Reportes completos: [`evidence/2012.13427_v3_1_run1_10pasos_700s.txt`](evidence/2012.13427_v3_1_run1_10pasos_700s.txt),
[`evidence/2012.13427_v3_1_run2_18pasos_1372s.txt`](evidence/2012.13427_v3_1_run2_18pasos_1372s.txt) y la corrida 3
([`…run3_1863s.txt`](evidence/2012.13427_v3_1_2_run3_1863s.txt), registro de consola; cerró en "prometedor con reservas", confianza 0,33, por tope de tiempo).
Costo y tiempo: [`DETALLES_EJECUCION.md`](DETALLES_EJECUCION.md). En la tabla siguiente se usa la corrida 2, la más completa de las dos primeras.
Una nota honesta del propio reporte de la corrida 2: "el expediente no incluye lista de referencias en los segmentos", así que la verificación de fidelidad de citas fue mínima.

| Medida | v0.1 (fallo original) | v3.1, corrida 2 (18 pasos) |
|---|---|---|
| Etiqueta global | contradicciones mayores (injustificada) | **no concluyente**, confianza 0,19 |
| Citas "fantasma" | 8 (todas críticas) | **0**; 5 marcadas como literatura gris sin indexar, con URL comprobada, gravedad baja |
| Fuente que usó el Router | solo el propio paper | academic corpus (OpenAlex) además del documento |
| Contraste con fuentes externas | ninguno | 73 % de las afirmaciones |
| Afirmaciones verificadas | 0 de 15 | **1 de 15** (7 %); críticas: 1 de 6 (17 %) |
| Fidelidad de citas comprobada | 0 de 34 | 2 de 34 (una "fiel", una "exagerada"); 2 más "no verificables por paywall" |
| Estructura del PDF | confianza 0,40 | confianza **0,40** (sin cambio; no se instaló el segundo lector) |

**Qué se arregló (verificado):** desapareció el dictamen severo injustificado. Las citas que no son artículos ya no se acusan de
fantasma y la etiqueta es honesta: "no concluyente", con la cobertura a la vista.

**Qué sigue fallando (límite abierto del mismo caso, no un segundo caso):** con ese paper el sistema todavía **verifica casi nada**. 14 de 15 afirmaciones siguen en
"evidencia insuficiente" y la duda de cada una se queda por encima de 0,55. Lo que se observa y las explicaciones probables:

1. *(observado)* Las pruebas encontradas son sobre todo **resúmenes** de otros trabajos (27 de 34 referencias quedaron solo con metadatos),
   y con solo resumen la fórmula resta peso a la evidencia. Con peso bajo, una sola fuente no basta para bajar la duda del umbral de 0,55.
2. *(observado)* En la corrida 2, 4 afirmaciones **nunca llegaron a evaluarse** y el ciclo terminó por presupuesto de pasos: 18 pasos para 15
   afirmaciones es poco.
3. *(probable)* Es un **artículo conceptual**: sus afirmaciones son interpretativas ("las Rs siempre caen en una de 3 categorías") y no
   tienen un dato que otro trabajo confirme o refute. La propia etiqueta "no concluyente" refleja eso, no un defecto del artículo.
4. *(observado)* La corrida 1 se cortó en el paso 7 por el tope de tiempo de 600 s; el tope pasó a 1 800 s.
5. *(observado)* El tiempo (12 a 23 minutos para 7 páginas) es largo para uso interactivo.

Lo que **no** se ha demostrado: que el sistema pueda llegar a "respaldada" con cobertura alta en un paper real. Con el paper de control
Sentence-BERT (D19-1410) y 3 errores sembrados, la corrida final con `--profile final` detectó los 3 errores, pero con **cobertura de afirmaciones
verificadas de solo 12 %** y ninguna `supported` (cifras en el [README](../README.md#estado-y-límites-conocidos)). Esas corridas son
posteriores a los números de este caso y usan otro documento; no las mezcle con la tabla de arriba.

## Cómo reproducirlo

El fallo ocurrió con el código de la versión 0.1, que corresponde al commit `7b4ba7f` (si la copia pública tiene un solo commit y no contiene ese hash, el
reporte original completo está en [`evidence/2012.13427_review.txt`](evidence/2012.13427_review.txt)):

```bash
git checkout 7b4ba7f
python examples/run_real.py data/samples/2012.13427.pdf --trace
```

(el PDF se descarga con el comando de la sección "Uso con un documento real" del [README](../README.md)). El LLM no es
determinista, así que los números pueden variar algo; el patrón (5 afirmaciones tocadas, fuente única, parada por
novedad) depende de la arquitectura de entonces, no del azar del modelo. Con la versión actual, el comando equivalente es
`culsans audit data/samples/2012.13427.pdf --trace`.
