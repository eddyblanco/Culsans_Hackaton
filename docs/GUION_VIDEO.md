# Guion del video (máximo 3:00)

Objetivo: que quien lo vea entienda qué hace Culsans, cómo decide, que funciona de punta a punta con números medidos y **dónde falló y qué se
cambió por eso**. Ser honesto con el fallo y con los límites es parte de lo que se evalúa.

Ritmo: ≈ 130 palabras por minuto. El texto hablado de abajo tiene ≈ 360 palabras ≈ **2:50**. Léalo en voz alta con cronómetro; si pasa de 3:00,
recorte la escena 4 (el detalle de la cifra por cifra).

## Antes de grabar (checklist)

- [ ] **Grabe la corrida antes** (tarda ~13 min de pasos, más extracción y dictamen). En el video se acelera o se corta con "la espera se omitió".
      Use la copia perturbada: `culsans audit data/golden/D19-1410_sentence-bert_perturbed.md --profile final --allow-external-llm --trace`
      *(confirme la ruta/flags con su historial; la corrida final fue con perfil `final`, Sonnet 5.5)*.
- [ ] Anote lo que imprime al final (tiempo, llamadas, tokens, costo) y use **esos** números en la escena 3. Referencia de la corrida final: $0.73, 26 llamadas,
      ~12.7 min de pasos. **Si la corrida nueva da otras cifras, diga las nuevas; no mezcle.**
- [ ] Tenga a mano `runs/<id>_report.md` (etiqueta, cobertura, contradicciones) y el `usage.json`.
- [ ] Pestañas: README en GitHub (público), `docs/COMO_FUNCIONA.md` sección 8, `docs/CASO_DE_FALLO.md`, `docs/DETALLES_EJECUCION.md`.
- [ ] Terminal con letra ≥ 16 pt. **Oculte** `~/.culsans/.env`, la clave, correos y rutas personales (nada de `C:\Users\...` en el prompt: use `cd` a una carpeta corta).
- [ ] OBS o Win+G, 1080p, micrófono externo, sin música, un corte como máximo.

## Guion escena por escena

### Escena 1 — El problema (0:00–0:20)
**En pantalla:** título "Culsans" y el README en GitHub (arriba, sin desplazarse).
**Diga:**
> "Cuando lees un artículo científico tienes que creerle a sus cifras y a sus citas, y revisarlas a mano es lento. Culsans lo hace por ti: extrae las
> afirmaciones, comprueba si cada cita existe, si fue retractada y si dice lo que se le atribuye, y entrega un dictamen que se puede rastrear hasta su origen."

### Escena 2 — La idea clave (0:20–1:00)
**En pantalla:** `docs/COMO_FUNCIONA.md`, sección 8 (la afirmación X con los pasajes A y B).
**Diga:**
> "La idea clave: la IA lee, pero no decide. Solo opina si un pasaje apoya o contradice una afirmación; la confianza la calculan reglas fijas.
> Por ejemplo: 'nuestro método reduce el error un doce por ciento'. Un artículo de revista que la apoya la deja 'parcialmente respaldada'; con un
> segundo trabajo independiente pasa a 'respaldada'. Si las fuentes se contradicen, lo dice. Y no saber nunca cuenta como refutar: sin evidencia, el resultado es
> 'evidencia insuficiente'."

### Escena 3 — Funcionando de punta a punta (1:00–1:50)
**En pantalla:** terminal con el comando y la salida ya grabada (avance rápido); luego `_report.md`: etiqueta, cobertura, y las tres alertas (cifra, cita retractada, atribución).
**Diga:**
> "Lo probé con un artículo de control, Sentence-BERT, al que le sembré tres errores: una cifra cambiada entre secciones, una cita retractada, y un verbo invertido en
> lo que dice otro trabajo. Cuatro roles trabajan en ciclo: planificar, buscar pasajes, verificar, y decidir cuándo parar. En la corrida final, con Claude Sonnet 5.5 y bases
> públicas, **encontró los tres errores**. Costó unos **setenta y tres centavos de dólar** y tardó unos **trece minutos** en el ciclo. Pero es una sola corrida, y el modelo no es determinista."

### Escena 4 — El fallo, con honestidad (1:50–2:30)
**En pantalla:** `docs/CASO_DE_FALLO.md`: la tabla de observaciones y luego la tabla "v0.1 contra v3.1".
**Diga:**
> "Y aquí el fallo que documenté. En un artículo real de arXiv, la primera versión terminó sin errores y con un dictamen serio, 'contradicciones mayores', pero no había verificado nada:
> las quince afirmaciones quedaron sin evidencia, porque solo buscaba dentro del propio artículo, y marcó como citas fantasma ocho referencias que eran páginas web y boletines.
> Lo peligroso es que parecía confiable. La versión actual prohíbe validar un artículo con sí mismo, distingue la literatura gris de las citas inventadas, y reporta la cobertura. Ahora el dictamen
> es 'no concluyente', sin fantasmas falsas."

### Escena 5 — Límites y cómo probarlo (2:30–2:55)
**En pantalla:** README, sección "Estado y límites conocidos" y luego "Instalación y configuración".
**Diga:**
> "Los límites: solo el doce por ciento de las afirmaciones quedó verificado, y falta calibrar con más documentos. Es una herramienta de triaje que exige revisión humana.
> El código es abierto con licencia Apache dos: clonas, instalas con pip, pones tu clave fuera del repositorio y ejecutas `culsans audit`. Gracias."

## Lista de comprobación antes de publicar

- [ ] Dura **3:00 o menos** (cronometrar con el audio final).
- [ ] Se ve el repositorio **público** y el comando de instalación.
- [ ] Se dicen modelo, costo y tiempo **de la corrida que se muestra** (sin mezclar con las de otras corridas).
- [ ] Se dice que es una sola corrida y que la cobertura es baja (12 %).
- [ ] Se muestra el caso de fallo y qué se cambió por él.
- [ ] No aparece ninguna clave, correo ni ruta personal (revise el video fotograma a fotograma en terminal y barra de título).
- [ ] El enlace del video está en el Writeup junto al del repositorio.
