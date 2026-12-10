# Evidencias

Índice de las pruebas que respaldan lo que dicen el README y los demás documentos: qué archivo contiene qué, qué demuestra y **qué no demuestra**.
Regla de esta página: cada cifra apunta a un archivo del repositorio o se marca como "sin archivo". No se estima nada.

## 1. Archivos de evidencia en el repositorio

### 1.1 Caso de fallo: paper arXiv 2012.13427 (`docs/evidence/`)

| Archivo | Qué es | Qué muestra |
|---|---|---|
| [`2012.13427_review.txt`](evidence/2012.13427_review.txt) | Reporte completo de la **v0.1** (237 líneas, DAG de 111 eventos) | Etiqueta `major_contradictions_or_gaps` con confianza 0,63, 8 citas fantasma, las 15 afirmaciones en `insufficient_evidence` |
| [`2012.13427_v3_1_run1_10pasos_700s.txt`](evidence/2012.13427_v3_1_run1_10pasos_700s.txt) | Informe de la v3.1, corrida 1 | "Inconcluso", confianza 0,11; 7 pasos, 64 314 tokens, $0,39 (a $3/$15); parada por tiempo (659 s ≥ 600 s). El nombre del archivo dice "10pasos" pero el informe registra **7** pasos |
| [`2012.13427_v3_1_run2_18pasos_1372s.txt`](evidence/2012.13427_v3_1_run2_18pasos_1372s.txt) | Informe de la v3.1, corrida 2 | "Inconcluso", confianza 0,19; 0 fantasma y 5 de literatura gris con URL comprobada; cobertura verificada 7 %, críticas 17 %, contraste externo 73 %; 18 pasos, 114 093 tokens, $0,64 (a $3/$15) |
| [`2012.13427_v3_1_2_run3_1863s.txt`](evidence/2012.13427_v3_1_2_run3_1863s.txt) | Registro de consola de la v3.1.2, corrida 3 | "Prometedor con reservas", confianza 0,33; 17 pasos, 131 737 tokens, $0,7479 (a $3/$15); parada por tiempo (1 815 s ≥ 1 800 s). Incluye un error de red de Windows (`ConnectionResetError` al cerrar un socket) que no detuvo la corrida; la ruta personal fue sustituida por `<usuario>` |

### 1.2 Documentos de prueba (`data/golden/`)

| Archivo | Qué es |
|---|---|
| `D19-1410_sentence-bert_clean.md` | Artículo de control (Sentence-BERT, ACL D19-1410, CC BY 4.0), texto limpio. SHA-256 `8831262d…097a` |
| `D19-1410_sentence-bert_perturbed.md` | Copia con los 3 errores sembrados. SHA-256 `d06ae639…3cb86` |
| `D19-1410_sentence-bert_golden_manifest.json` | Manifiesto: qué se sembró y dónde (E1 cifra 55 % → 69 %, E2 cita retractada de Wakefield et al., 1998, E3 verbo invertido en una atribución a Liu et al., 2019) |
| `clean_paper_golden.md` y su manifiesto | Documento sintético de la suite automática |

Los hashes completos están en los manifiestos; se comprueban con `sha256sum data/golden/*.md`.

### 1.3 Pruebas automáticas

`pytest -q` pasa **245 pruebas** en unos 6 s, sin red (ejecutado el 10-dic-2026 sobre `main`, Python 3.13). Cubren la matemática de evidencia (combinación Dempster-Shafer, estados),
las reglas del Árbitro, la bibliografía con servicios simulados, el parser de PDF y la suite de errores sembrados contra una IA simulada. **No** prueban calidad con IA real.

### 1.4 Demo sin red

`python examples/run_demo.py --trace` reproduce el ciclo con fallos plantados (ver [`DEMO.md`](DEMO.md)). El 10-dic-2026 produjo etiqueta `major_contradictions_or_gaps`,
confianza 0,35, 4 afirmaciones y 7 contradicciones. Es una IA simulada: **no es evidencia de calidad**.

## 2. Cifras del README que todavía no tienen archivo

Las corridas sobre la copia perturbada de Sentence-BERT (corridas 1 a 5) se hicieron en la laptop de Eddy y sus salidas viven en `runs/`, carpeta que **git ignora**.
Por eso los números siguientes están documentados en el README y en [`DECISIONES_v3_1.md`](DECISIONES_v3_1.md) §9 a 12, pero **no hay un archivo de evidencia en el repositorio**:

| Cifra | Dónde está escrita | Archivo a copiar a `docs/evidence/` |
|---|---|---|
| Corrida final: 3 de 3 errores, $0,73, 26 llamadas, ~181 000 tokens, 12 % verificadas | README (tabla de resultados), `DETALLES_EJECUCION.md` | `runs/<id>_report.md`, `<id>_verdict.json` y `<id>_usage.json` de la corrida `164315` |
| Tiempo ≈ 12,7 min (suma de `step_timing`) | README | el mismo `usage.json` (y el tiempo total de pared, que no está anotado) |
| Hash de versión del código usado en esa corrida | no anotado | `git rev-parse --short HEAD` en la laptop en el momento de la corrida |
| Corridas 1 a 4 | README, `DECISIONES_v3_1.md` | opcional: sus `_report.md` |

Antes de copiar un archivo de `runs/`, revisar que no contenga rutas personales (`C:\Users\…`) ni claves. Los reportes de Culsans no imprimen la clave, pero la consola sí puede mostrar rutas.

## 3. Qué demuestra la evidencia y qué no

| Afirmación | ¿Respaldada? | Con qué |
|---|---|---|
| La v0.1 dio un dictamen severo sin haber verificado nada | **Sí** | `2012.13427_review.txt` |
| La v3.1 eliminó las citas fantasma falsas y dio una etiqueta honesta | **Sí**, en el mismo paper | corridas 1 y 2 (0 fantasma, "no concluyente") |
| La v3.1 verifica pocas afirmaciones del paper real | **Sí** | corrida 2: 1 de 15 |
| En el paper de control, Culsans detecta los 3 errores sembrados | **Parcial:** una corrida, cifras en el README, sin archivo en el repo | sección 2 |
| La detección de E3 es repetible | **No medido** | solo se detectó en la corrida 5 |
| El código actual (tras PR 18 a 20) conserva ese resultado | **No medido** | falta una corrida de confirmación |
| Culsans evalúa la veracidad de un artículo | **No** | un paper de control con errores sembrados por nosotros no valida eso |

## 4. Cómo reproducir

```bash
pip install -e ".[dev,llm,pdf,sources]" && pytest -q                    # 245 pruebas
python examples/run_demo.py --trace                                      # demo sin red
culsans audit data/golden/D19-1410_sentence-bert_perturbed.md --profile final --allow-external-llm --trace   # ≈ $0,75, ≈ 15 min, necesita clave
```

El LLM no es determinista: espere variaciones, sobre todo en E3 y en la cobertura.
