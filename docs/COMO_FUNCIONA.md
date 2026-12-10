# Cómo funciona Culsans (versión 3.1 con los ajustes del MVP)

> Explicación para personas que no son programadoras ni matemáticas. Los números de los ejemplos de la sección 5 se **recalcularon con el
> código actual** (pesos del MVP, 9-dic-2026); las situaciones son inventadas para entender el mecanismo. Las cifras de las corridas
> reales están en la sección 9 y en [`EVIDENCIAS.md`](EVIDENCIAS.md). El detalle técnico está en
> [`Arquitectura_Culsans_v3_1_1.docx`](Arquitectura_Culsans_v3_1_1.docx) (las §11 y §12 prevalecen sobre las §1 a 10).

## 1. En una frase

Culsans es un **revisor automático de artículos científicos**. Lee el artículo, anota lo que afirma, comprueba si los
trabajos que cita existen y dicen lo que se les atribuye, busca respaldo o contradicciones para cada afirmación y entrega
un informe que explica **cómo llegó a cada conclusión** y **qué no pudo comprobar**.

No dice "este artículo es bueno" o "es malo". Dice qué pudo verificar, con qué evidencia y con cuánta seguridad.

## 2. La idea central: quien lee no es quien cuenta

Una inteligencia artificial de lenguaje (hoy, Claude Sonnet 5.5) hace lo que sabe hacer bien: **leer**. Extrae
afirmaciones y juzga si un fragmento de texto las apoya, las contradice o no dice nada claro.

Pero la IA **nunca decide cuánta confianza merece algo**. Eso lo hacen reglas y cuentas fijas, que con los mismos datos dan
siempre el mismo resultado y se pueden revisar. Es como en un juicio: los testigos declaran (la IA), pero el peso de cada
declaración y el veredicto se rigen por reglas escritas de antemano.

¿Por qué? Porque una IA puede sonar muy segura sin tener razón. Separar "leer" de "contar" evita que un texto bien
redactado engañe al sistema.

## 3. El recorrido completo

1. **Lectura.** El documento se divide en trozos. Si el PDF es una imagen escaneada, el sistema lo rechaza antes de
   gastar dinero. La IA hace una ficha general (qué tipo de documento es, cómo está organizado) y el sistema anota qué
   tan fiable fue la lectura.
2. **Afirmaciones.** La IA extrae las afirmaciones comprobables ("el fármaco X reduce la latencia un 40 %") y da a cada una
   una **importancia** de 0 a 1: cuánto se desmorona el artículo si esa afirmación es falsa. Las de 0,75 o más se
   llaman **críticas**. Se reservan plazas para las afirmaciones sobre cifras y sobre lo que dice otro trabajo, porque son
   las que más fácil se escapan.
3. **Referencias.** Se extrae la bibliografía y se enlaza cada cita con las frases donde se menciona.
4. **Revisión de la bibliografía** (sección 8): ¿existe? ¿fue retractada? ¿dice lo que el artículo cree? Además, un
   **chequeo numérico sin IA** busca la misma frase con cifras distintas en dos partes del texto (por ejemplo, 55 % en
   una sección y 69 % en la conclusión) y un **barrido de citas** revisa frases con cita que ninguna afirmación cubre.
5. **Ciclo de revisión** con cuatro roles (sección 4), varias vueltas.
6. **Informe**: etiqueta general, cobertura, afirmaciones, contradicciones, bibliografía, preguntas abiertas y el
   registro paso a paso.

## 4. Los cuatro roles

Imagine un comité pequeño. En el programa se llaman "agentes".

| Rol | Se parece a… | Qué hace |
|---|---|---|
| **Planificador** | el coordinador | Convierte cada afirmación en preguntas concretas y decide cuál atender primero y **dónde buscar**. Se asegura de que **toda afirmación se evalúe al menos una vez**. |
| **Buscador** | el bibliotecario | Trae los pasajes más pertinentes de la fuente elegida, sin repetir lo mismo. |
| **Verificador** | el analista | Lee cada pasaje y juzga si apoya, contradice o no concluye. Después se suman los juicios con cuentas fijas. |
| **Árbitro** | el presidente del comité | Decide si seguir o parar, revisa el conjunto y redacta el informe, aplicando reglas que pueden corregir la etiqueta. |

## 5. Ejemplos del mecanismo, paso a paso

### Ejemplo 1: qué pregunta se atiende primero

Cada pregunta recibe una **prioridad** entre 0 y 1 que combina tres cosas: la importancia de la afirmación (peso 50 %), lo
poco aclarada que está (30 %) y cuánta información nueva aportó la última búsqueda (20 %).

- Pregunta nueva sobre una afirmación de importancia 0,9, todavía sin aclarar: 0,5×0,9 + 0,3×1 + 0,2×1 = **0,95**.
- La misma pregunta tras dos intentos que no trajeron nada nuevo (novedad media 0,05): se calcula 0,5×0,9 + 0,3×1 + 0,2×0,05
  = 0,76 y se **multiplica por 0,25** como castigo por insistir en balde: queda **0,19**.

Así el sistema no se queda dando vueltas a lo mismo y pasa a otra cosa.

### Ejemplo 2: dónde buscar

Antes de empezar, cada tipo de pregunta tiene un "marcador" de aciertos y fallos con cada fuente, como la hoja de vida de
un buscador. Por ejemplo, para validar una afirmación contra la literatura, la base de artículos científicos parte con
"5 aciertos y 1 fallo" (muy prometedora) y la búsqueda web con "2 y 2" (dudosa). Con el tiempo, cada resultado útil o inútil
actualiza el marcador, y el sistema **olvida despacio** lo viejo porque las fuentes cambian.

Dos reglas importantes:
- **Hay fuentes prohibidas por diseño.** Para validar una afirmación de literatura, el propio artículo **no** puede
  usarse como fuente: sería citarse a sí mismo. No es una penalización, es que ni siquiera se ofrece.
- **Lo que nunca se probó recibe un empujón** para que el sistema lo pruebe al menos una vez.

### Ejemplo 3: cuánto pesa cada fuente

Cada fuente recibe una **credibilidad** entre 0 y 1 con una fórmula escrita, que mezcla cuatro cosas: el tipo de fuente
(35 %), si pasó revisión de pares (25 %), su impacto (20 %) y el nivel de la evidencia (20 %).

| Fuente | Cuenta | Credibilidad |
|---|---|---|
| Artículo de revista indexada, con revisión de pares | 0,35×0,75 + 0,25×0,80 + 0,20×0,50 + 0,20×0,65 | **0,69** |
| El mismo artículo, pero solo se pudo leer el resumen | la parte de "nivel de evidencia" se reduce al 70 % | **0,65** |
| Blog o página web sin revisión, fuera de los índices | (0,35×0,20 + 0,25×0,15 + 0,20×0,50 + 0,20×0,65) × 0,5 | **0,17** |
| Trabajo **retractado** | veto automático | **0,00** |
| El propio artículo auditado | valor fijo para su texto | **0,70** (antes 0,66) |

Esto evita que un texto que "suena" autorizado pese más que una revista seria, y que un trabajo retirado por fraude
cuente a favor de nadie.

### Ejemplo 4: de una opinión de la IA a "masas" de creencia

Para cada pasaje, la IA reparte 100 puntos entre tres opciones: **apoya**, **contradice** y **no permite concluir**. Digamos
80 / 10 / 10.

Ese reparto se **encoge** según cuánto merece creerse el pasaje: peso = credibilidad de la fuente × pertinencia del pasaje.
La pertinencia sale de qué tan parecido es el significado del pasaje al de la afirmación: se resta 0,20 al parecido y se divide entre 0,55, acotado entre 0 y 1.

Con la revista del ejemplo 3 (0,69) y un pasaje muy pertinente (0,8): peso = 0,69 × 0,8 = 0,55. Entonces:

- creencia a favor = 0,55 × 80 % = **0,44**
- creencia en contra = 0,55 × 10 % = **0,06**
- **duda** = lo que sobra = **0,50**

Lo clave: **lo que no se puede creer queda como duda**, no se reparte a ojo. Un solo testigo, por bueno que sea, no
elimina la duda.

### Ejemplo 5: sumar la evidencia

Cuando llegan más pasajes de fuentes **independientes**, sus creencias se combinan. Estos son resultados reales del
programa (con el pasaje del ejemplo 4, de pertinencia 0,8, salvo donde se indica):

| Situación | A favor | En contra | Duda | Estado resultante |
|---|---|---|---|---|
| Una revista a favor | 0,44 | 0,06 | 0,50 | parcialmente respaldada |
| Dos revistas independientes a favor | 0,67 | 0,06 | 0,26 | **respaldada** |
| Tres revistas independientes a favor | 0,81 | 0,05 | 0,14 | **respaldada** |
| Una revista a favor y otra en contra | 0,34 | 0,34 | 0,31 | parcialmente respaldada (hay disputa) |
| Solo el propio artículo a favor (pasaje de pertinencia media, 0,5) | 0,28 | 0,04 | 0,68 | **evidencia insuficiente** |
| Solo un blog a favor | 0,11 | 0,01 | 0,88 | **evidencia insuficiente** |
| Solo una fuente retractada a favor | 0,00 | 0,00 | 1,00 | **evidencia insuficiente** |
| Revista a favor, blog en contra | 0,42 | 0,11 | 0,46 | parcialmente respaldada |

Cosas que muestra la tabla:
- Un blog que contradice **no tumba** a una revista; pesa mucho menos.
- Una cita retractada **no suma nada**.
- Si todo el respaldo viene del propio artículo, **no alcanza**.
- **Independencia:** dos pasajes del mismo trabajo cuentan como **uno**; el sistema guarda la mejor versión de cada
  fuente (texto completo mejor que resumen) para no contar doble.
- **El propio artículo suma, pero con descuento.** Si la afirmación se valida contra la literatura **y** ya hay evidencia
  externa significativa, la creencia que viene del propio texto se multiplica por 0,7. Sin evidencia externa no hay
  descuento: es la mejor prueba disponible.
- **El orden no importa.** Las fuentes se combinan todas a la vez, con resultado idéntico en cualquier orden. Si chocan tanto
  que el conflicto supera 0,7, ese conflicto se manda a la duda en vez de normalizarlo, y la afirmación **no puede quedar "respaldada"**.

**Cómo se pasa de números a un estado**, con reglas aplicadas en este orden:

1. Sin evidencia evaluada → *sin verificar*.
2. Duda mayor a 0,55 → *evidencia insuficiente*.
3. En contra ≥ 0,45 y supera a "a favor" por al menos 0,15 → *contradicha*.
4. A favor ≥ 0,60 y en contra < 0,15 → *respaldada*.
5. Cualquier otro caso → *parcialmente respaldada*.

### Ejemplo 6: qué significa "confianza"

La **confianza** de una afirmación es simplemente **1 − duda**: cuánto se *sabe*, no cuánto es *verdad*. Empieza en 0
(no se sabe nada). En la fila "una revista a favor y otra en contra" la confianza es alta (0,69) porque casi no queda duda,
pero la afirmación sigue disputada. Por eso el informe siempre muestra **el estado** junto al número.

La confianza global del artículo es el promedio de las confianzas de todas las afirmaciones, **dando más peso a las más
importantes**; una afirmación nunca evaluada cuenta como 0.

### Ejemplo 7: la etiqueta general y la cobertura

El informe incluye barras de **cobertura**: qué proporción de las afirmaciones críticas y del total se llegó a verificar de
verdad, y cuántas se contrastaron con fuentes externas. La IA propone una etiqueta, pero cuatro reglas fijas pueden
corregirla (si chocan, gana la 2, luego la 1):

| Regla | Condición | Efecto |
|---|---|---|
| **2. Defecto grave** | una afirmación crítica está contradicha, o una cita retractada se usa como apoyo, o hay una cita fantasma académica o tergiversada ligada a una afirmación importante, o una contradicción interna grave | etiqueta **"contradicciones o vacíos mayores"** |
| **1. Poca cobertura** | menos de la mitad de las afirmaciones críticas se verificaron (y no se dispara la 2) | etiqueta **"no concluyente"** y confianza máxima 0,35 |
| **3. "Sólido" es difícil** | para "sólido y consistente" hace falta cobertura ≥ 80 %, todas las críticas respaldadas, ninguna contradicción grave y bibliografía suficientemente comprobada | si no se cumple, baja a **"prometedor con reservas"** |
| **4. Cobertura media** | cobertura ≥ 50 % sin defecto grave | **"prometedor con reservas"** |

**Ejemplo:** un artículo tiene 4 afirmaciones críticas y el sistema solo logró verificar 1 (25 %). Aunque la IA proponga
"sólido", la regla 1 lo deja en **"no concluyente"**. Esto es exactamente lo que habría corregido el [caso de
fallo](CASO_DE_FALLO.md): el informe de la versión anterior decía "contradicciones graves" con **0 de 15** afirmaciones verificadas. El informe
además sale siempre como `automated_draft` con `human_review_required`: es un borrador para una persona, no un dictamen final.

### Ejemplo 8: cuándo para

El ciclo termina cuando ocurre lo primero de esto: se agota el presupuesto (pasos, dinero o tiempo; los topes dependen del
**perfil**: `dev` 8 pasos y $0,50, `standard` 16 pasos y $1,50, `final` 30 pasos y $3,00); las afirmaciones críticas ya tienen respaldo sólido; o **las últimas tres vueltas casi no trajeron nada nuevo**
(novedad bajo 0,12).

Esta última condición **solo vale si cada afirmación crítica fue evaluada con evidencia al menos una vez**. Antes, el
sistema podía dejar de buscar porque "no había nada nuevo" cuando en realidad no había mirado afuera. También hay una
"parada prematura": gastar muy poco dejando afirmaciones críticas sin tocar no se considera éxito, se considera defecto.

## 6. Qué hace la IA y qué no

| La IA hace | Las reglas y las cuentas hacen |
|---|---|
| Leer y entender el texto | Calcular la credibilidad de cada fuente |
| Extraer afirmaciones y referencias | Convertir sus juicios en creencia y duda |
| Juzgar si un pasaje apoya o contradice | Sumar la evidencia sin contar dos veces lo mismo |
| Proponer una etiqueta y redactar el texto | Corregir la etiqueta con las cuatro reglas |
| Traducir consultas a inglés para buscar | Decidir cuándo parar y cuánto gastar |

Ningún formato de respuesta de la IA incluye números de confianza; una prueba automática lo comprueba.

## 7. El registro de auditoría

Cada paso deja una anotación: qué rol actuó, con qué material y **de qué anotación anterior depende**. Todas forman un árbol que
parte de la lectura y llega al informe. Ante cualquier conclusión se puede retroceder y ver qué evidencia la sostiene. El
programa comprueba además que no queden anotaciones sueltas.

## 8. Cómo se revisan las citas

Cada referencia pasa por tres preguntas, de la más barata a la más difícil:

1. **¿Existe?** Se busca en catálogos públicos (Crossref, OpenAlex y otros). La coincidencia se puntúa mezclando título
   (65 %), apellidos de autores (25 %) y año (10 %). **Ejemplo:** título casi igual (0,95), la mitad de los apellidos (0,5),
   año dentro de ±1: 0,65×0,95 + 0,25×0,5 + 0,10×1 = **0,84**. Con 0,88 o más es la misma obra; entre 0,65 y 0,88 queda
   como **dudosa**; bajo 0,65 se busca una vez más con la referencia completa antes de darla por no encontrada.
2. **¿Fue retractada?** Se consulta si el trabajo fue retirado o tiene una advertencia editorial. Si fue retractado, su
   credibilidad es 0 y se abre una pregunta urgente.
3. **¿Dice lo que el artículo afirma que dice?** Se compara con lo que la fuente dice realmente. Depende de cuánto se
   pudo leer: texto completo, solo el resumen o nada. Con solo el resumen, el sistema **no acusa** de tergiversar salvo que
   el resumen contradiga de forma explícita.

**"No encontrada" no significa "inventada".** Páginas web, boletines, informes o charlas rara vez están en los catálogos.
El sistema distingue tres casos:

| Caso | Qué pasa |
|---|---|
| Sin DOI, parece literatura gris y su dirección web **responde** (o está en el archivo de internet) | "gris no indexada": existe, no se penaliza |
| Parece literatura gris pero la dirección **no responde** | "gris sin verificar": aviso de gravedad media |
| Declara ser de una revista o congreso indexado y **no aparece** en ninguna parte | "cita fantasma": gravedad crítica |

## 9. Qué funciona y qué no está comprobado

**Implementado:** todo lo descrito arriba. Hay **245 pruebas automáticas** que pasan (con IA y servicios simulados; comprobado el 10-dic-2026 sobre `main`).
La demostración sin red (`python examples/run_demo.py`) reproduce el ciclo completo con fallos plantados; no mide calidad.

**Probado con internet real y IA real** (detalle y archivos en [`EVIDENCIAS.md`](EVIDENCIAS.md)):

| Prueba | Resultado |
|---|---|
| Artículo real *Reproducible Workflow* (arXiv 2012.13427, 7 páginas, 34 referencias): **el caso de fallo** | La versión 0.1 dio un dictamen severo sin verificar nada (0 de 15). La versión 3.1 lo corrigió a "no concluyente", pero verificó solo 1 de 15 afirmaciones ([caso de fallo](CASO_DE_FALLO.md)). Costo $0,26 a $0,50; 12 a 31 min |
| Artículo de control Sentence-BERT con **3 errores sembrados** (cifra alterada, cita retractada, atribución invertida), corrida final | Detectó **los 3**: $0,73 y ≈ 12,7 min de pasos. **Una sola corrida** con esas mejoras, y solo el **12 %** de las afirmaciones quedó verificado (ninguna "respaldada") |

**Lo que no se debe leer de esas cifras:** que Culsans "acierta". El modelo de lenguaje no es determinista, el artículo de control es uno solo y los
errores los sembramos nosotros. Tampoco se ha repetido la corrida final tras las correcciones de la revisión de código, así que **no se afirma** que el código
actual siga detectando los 3 errores.

**Todavía no existe o no está comprobado:**
- Que el sistema llegue a decir "respaldada" con cobertura alta en un artículo real: en la corrida final ninguna afirmación llegó a ese estado.
  Falta probar más documentos con respuestas conocidas (hay un documento sintético y un artículo de control).
- Una persona que revise y confirme las citas fantasma y las contradicciones críticas antes de publicar un dictamen.
- Los **pesos y umbrales** (0,55 de duda, 0,45 de contradicción, etc.) son valores iniciales razonables, **no calibrados con datos reales**.
- Lectura de Word o LaTeX, y base de datos permanente (los resultados se guardan en archivos de `runs/`).

**Privacidad:** el texto del artículo viaja al proveedor de la IA, y palabras clave técnicas viajan a los catálogos. Para
documentos fuera de la carpeta de ejemplos el programa exige confirmar con `--allow-external-llm`. Con un modelo local nada sale
de la máquina.

## 10. Glosario mínimo

- **Afirmación crítica:** afirmación de importancia 0,75 o más; si cae, se cae el artículo.
- **Cobertura:** proporción de afirmaciones que se llegaron a verificar de verdad.
- **Credibilidad:** cuánto pesa una fuente, de 0 a 1, según reglas escritas.
- **Duda:** la parte de la creencia que no se asigna ni a favor ni en contra.
- **Cita fantasma:** referencia que dice ser académica y no se encontró en ningún catálogo.
- **Literatura gris:** informes, boletines, páginas web, charlas: material fuera de las editoriales científicas.
- **Retractación:** retiro oficial de un artículo publicado.
- **Perfil:** preajuste de pasos, costo y tiempo (`dev`, `standard`, `final`).
- **Barrido de citas:** revisión de frases con cita que ninguna afirmación cubre.
- **Agente:** cada uno de los cuatro roles automáticos.
- **Dempster-Shafer:** nombre técnico del método de la sección 5 para sumar creencia, duda y conflicto.
