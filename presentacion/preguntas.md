# Preguntas sobre la presentación

Solo cosas que aparecen en las diapositivas. Las diapositivas están en inglés; las respuestas, en español, con el término inglés entre paréntesis cuando conviene saberlo. Cifras comprobadas ejecutando el código (`presentacion/datos.py`).

## Diapositiva 2 · Introducción

**¿Por qué decís que explorar es lo difícil?**
Con acciones al azar (1000 episodios, corte a 500 pasos) coge un objeto el 9,9 % de las veces en el entorno 1, pero **entrega 0 veces** en los entornos 2 y 3. En torno al 92 % de los episodios acaban en choque y el resto casi siempre en una entrega fallida, porque soltar fuera de la zona termina el episodio. Para entregar por azar tendría que acercarse a un objeto, cogerlo, recorrer unos 6 m sin chocar ni soltar y soltar justo en la zona. Mientras no lo consiga nunca, no recibe la recompensa de la entrega.

**¿Qué significa «coger a 0,8 m»?**
El entorno deja coger si el objeto está a 0,6 m o menos del borde del agente, y el agente tiene 0,2 m de radio: en total, 0,8 m desde su centro. Por eso se puede coger desde cualquiera de los dos lados de la estantería.

**¿Qué es la observación de 11 números?**
Posición del agente (2), posición de los 3 objetos (6), si lleva objeto, si ha chocado y si ha entregado. Las dos últimas solo valen 1 al terminar el episodio, así que no las usamos como entrada.

## Diapositiva 3 · Metodología

**¿Por qué «un solo agente por entorno»?**
El enunciado prohíbe usar dos juegos de pesos en el mismo entorno, por ejemplo uno para ir al objeto y otro para entregarlo. Nuestra red decide en todas las fases. Sabe en cuál está gracias a la característica «lleva objeto» y a que el vector al objetivo cambia de destino al coger.

**¿Por qué no usáis la imagen?**
El enunciado lo prohíbe, porque eso es deep RL con visión. Calculamos las características a partir de la observación numérica.

**La red pone 15 → 128 → 128 → 6. ¿Y en el entorno 1?**
En el entorno 1 la salida tiene 5 neuronas, porque no existe soltar. La red tiene unos 19 000 parámetros: 15·128 + 128 + 128·128 + 128 + 128·6 + 6 = 19 334.

## Diapositiva 4 · Definición del MDP

**¿Por qué γ = 0,99?**
Los episodios del entorno 2 y 3 tienen unos 35–40 pasos. Con γ = 0,99, la recompensa de la entrega todavía vale 0,99⁴⁰ ≈ 0,67 desde el inicio. Con un γ más bajo, por ejemplo 0,9, se quedaría en 0,9⁴⁰ ≈ 0,01 y el agente apenas la vería.

**¿Qué diferencia hay entre terminal y truncado?**
Terminal es un final del MDP: entregar, coger en el entorno 1, chocar o soltar fuera. Ahí el objetivo es solo r, sin bootstrap, porque no hay futuro. Truncado es un corte nuestro por tiempo (1000 pasos al entrenar, 500 al evaluar). El estado no es final, así que el objetivo sigue usando γ max q̂(s′, ·). Si lo tratáramos como terminal, el agente aprendería que un estado cualquiera vale 0 solo porque se acabó el tiempo.

**¿Por qué el entorno 1 tiene 5 acciones y no 6?**
Porque en el entorno 1 no existe soltar: el episodio termina al coger.

**¿Es un MDP? ¿Se cumple la propiedad de Markov?**
Sí. Las transiciones son deterministas y dependen solo de la posición del agente, de los objetos y de si lleva uno, que está todo en x(s). No hace falta recordar estados anteriores para decidir.

**¿Por qué «+1 al coger» solo en los entornos 2 y 3?**
En el entorno 1, coger ya es el final: recibe el +10. En el 2 y el 3 es un paso intermedio de la tarea.

## Diapositiva 5 · Estado

**¿Por qué el vector relativo y no la posición del objeto?**
Porque la decisión depende de dónde está el objeto respecto al agente, no en el mapa. En el entorno 3 el objeto cambia de sitio; con posiciones absolutas, la red tendría que aprender cada combinación agente–objeto. Con el vector, «el objeto está 1 m a la izquierda» significa lo mismo en cualquier episodio.

**¿Qué es exactamente un rayo?**
La distancia que puede avanzar el centro del agente en esa dirección antes de tocar una pared o una estantería. Se calcula de forma exacta inflando cada obstáculo con el radio del agente. Se recorta a 3 m y se divide entre 3. Sirve para que la red «vea» que tiene un obstáculo delante, que era el fallo del tile coding, cuyos tiles atravesaban las estanterías.

**¿Por qué normalizar?**
Las redes aprenden peor si las entradas tienen escalas muy distintas: posiciones de 0 a 10 frente a indicadores de 0 a 1. Dividimos para que todo quede más o menos en [−1, 1].

**¿Para qué sirve «¿puede coger?» si ya está la distancia?**
Hace explícito el umbral de 0,8 m. Sin esa característica, la red tendría que aprender el corte exacto a partir de la distancia, y justo en ese borde es donde aparecen los bucles (ver la diapositiva 13).

## Diapositiva 6 · Recompensa

**¿Qué es el shaping basado en potencial?**
Se suma F = Φ(s′) − Φ(s) a la recompensa, con Φ(s) = −distancia que le falta. Si un paso de 0,25 m le acerca, Φ sube y F ≈ +0,25. Si le aleja, F ≈ −0,25. Le da una pista en cada paso, en lugar de esperar a la recompensa final, que es muy rara al principio.

**¿Por qué no puede «ganar puntos» dando vueltas?**
Porque F es una diferencia: en un recorrido que vuelve al mismo sitio, todo se cancela (Φ(s₀) − Φ(s₀) = 0). En todo el episodio, el shaping suma Φ(final) − Φ(inicial), que solo depende de dónde empieza y dónde termina.

**¿Y la garantía de que no cambia la política óptima?**
El teorema de Ng et al. pide F = γΦ(s′) − Φ(s) con el mismo γ del agente. Nosotros usamos γ = 1 en el shaping, así que la garantía no es exacta, aunque la desviación es pequeña con γ = 0,99 y episodios cortos. Lo hicimos por lo que pasó con γ = 0,99 en el shaping (diapositiva 9). Lo comprobamos con los resultados: los pasos quedan a menos de 1 del óptimo.

**¿Qué muestra el mapa azul?**
Φ en el entorno 2 cuando todavía no lleva objeto: menos la distancia más corta «agente → algún objeto → zona», en línea recta. Cuanto más oscuro, menos le falta. Lo más oscuro está junto al objeto 3, porque desde (8, 4) a la zona hay unos 5 m, frente a unos 6 m desde el objeto 1 y 7 m desde el 2. Cerca de la zona es claro porque, sin objeto, primero tiene que bajar a buscarlo. Ojo: es distancia en línea recta, no tiene en cuenta las estanterías.

**¿Por qué +1 al coger en los entornos 2 y 3?**
Es un hito intermedio. Solo se cobra una vez, porque soltar termina el episodio, así que no se puede repetir para sumar.

**¿Por qué −0,1 extra por coger o soltar sin efecto?**
Esa acción gasta un paso sin moverse. Sin coste extra, la red podría repetirla en bucle.

## Diapositiva 7 · Algoritmo e hiperparámetros

**¿Qué es experience replay y por qué ayuda?**
Guardamos las transiciones (s, a, r, s′) en una memoria de 100 000 y entrenamos con minibatches de 64 elegidos al azar. Así los ejemplos no van correlacionados, como pasa con pasos seguidos de un mismo episodio, y cada experiencia se reutiliza muchas veces.

**¿Qué es la red objetivo?**
Una copia θ⁻ de la red que se usa para calcular el objetivo y = r + γ max q̂(s′, a′; θ⁻). Se actualiza cada 1000 pasos de gradiente. Si el objetivo lo calculara la misma red que se actualiza, cambiaría con cada paso y el aprendizaje sería inestable.

**¿Qué hace Double DQN?**
El max de DQN sobreestima: elige la acción con mayor error positivo. En Double DQN, la red online elige a′ = argmax q̂(s′, ·; θ) y la red objetivo da su valor q̂(s′, a′; θ⁻). Separar elegir de evaluar reduce ese sesgo.

**¿Qué es el retorno de n pasos? ¿Qué tiene que ver con las trazas?**
El objetivo usa 3 recompensas reales antes de hacer bootstrap:
y = r₁ + γ r₂ + γ² r₃ + γ³ max q̂(s₃, ·).
La recompensa final llega antes a los estados lejanos: menos sesgo, algo más de varianza. Las trazas de elegibilidad (TD(λ)) son la versión «hacia atrás» de mezclar retornos de varios pasos. La versión hacia atrás no encaja con replay, porque las transiciones se usan desordenadas, mientras que la de n pasos sí.

**¿Por qué n = 1 en el entorno 1 y n = 3 en el 2 y el 3?**
En el entorno 1 el episodio es corto (unos 13 pasos) y n = 1 ya funcionaba. En el 2 y el 3, la entrega está a unos 35–38 pasos del inicio, y con n = 3 la recompensa se propaga hacia atrás tres veces más rápido.

**¿Qué es la pérdida de Huber?**
Cuadrática para errores pequeños y lineal para grandes. Un error TD grande, por ejemplo al recibir −10, no produce un gradiente enorme. Además recortamos la norma del gradiente a 10.

**¿Qué significa ε de 1 a 0,05 en el 50 %?**
Empieza explorando todo al azar. ε baja linealmente hasta 0,05 durante la primera mitad del entrenamiento y después se queda fijo. Ese 5 % de acciones al azar sigue explorando un poco.

**¿Quedarse con la mejor validación no es hacer trampa?**
La validación usa 100 posiciones (semilla 2628) distintas de las de la evaluación final: 100 con semilla 2627 en `main.py` y 1000 con semilla 777 en la diapositiva 10. Elegimos con unos datos y medimos con otros.

**¿Por qué DQN propio y no stable-baselines3?**
Para controlar cada pieza (n pasos, Double, guardar el mejor punto) y poder explicarla. SB3 estaba permitido.

## Diapositiva 8 · Curvas de entrenamiento

**¿Qué es cada línea?**
- Naranja: media móvil de los últimos 100 episodios de entrenamiento con éxito, con la política ε-greedy que se está usando.
- Azul: cada cierto número de pasos (5 000 en el entorno 1, 20 000 en el 2 y 25 000 en el 3), la política greedy se prueba en 100 posiciones fijas sin aprender.
- La línea de puntos marca cuándo ε llega a 0,05. La estrella son los pesos guardados.

**¿Por qué en los entornos 2 y 3 la naranja se queda en ~75 % y la azul en ~99 %?**
Por el 5 % de acciones al azar. Si una de ellas es «soltar» mientras lleva el objeto fuera de la zona, el episodio termina en fracaso, y una acción al azar junto a una estantería puede hacerle chocar. En un recorrido de unos 38 pasos esas probabilidades se acumulan. La greedy no tiene acciones al azar.

**¿Por qué en el entorno 1 la azul cae al 13 % mientras la naranja sube?**
Entre los 25 000 y los 35 000 pasos, la política greedy entra en bucles: el 79–87 % de los episodios de validación acaban sin terminar, no chocando. Durante el entrenamiento, las acciones al azar le sacan del bucle y por eso la naranja va bien. Es la inestabilidad de DQN: los objetivos cambian mientras la red aprende. Se recupera sola, y por eso guardamos los mejores pesos en vez de los últimos.

**¿Por qué el primer éxito llega tan tarde en los entornos 2 y 3 (pasos 74 901 y 93 110)?**
Es el problema de exploración de la diapositiva 2: hasta que no completa alguna entrega por casualidad, no aparece el +10. El shaping y el +1 al coger ayudan a que se acerque a los objetos y luego a la zona, pero tiene que llegar a soltar dentro alguna vez. Cuando ocurre, el retorno de 3 pasos y el replay propagan esa recompensa rápido, y se ve el salto.

**¿Cuánto tarda en entrenar?**
En el ordenador de Alejandro, unos 10 min el entorno 1 (60 000 pasos, 2608 episodios), 38 min el 2 (300 000 pasos, 7509 episodios) y 56 min el 3 (500 000 pasos, 13 498 episodios).

**En la tabla, ¿de dónde salen las métricas?**
De los últimos 500 episodios de entrenamiento, todavía con ε = 0,05. Éxito 97,8 / 74,0 / 72,4 %, choques 2,2 / 8,2 / 10,8 %, soltar fuera 17,8 / 16,8 % (2 y 3), retorno medio 11,3 / 10,1 / 9,4 y longitud media 14,0 / 35,4 / 33,4 pasos.

**¿Por qué al entrenar choca un 8–11 % y en la evaluación casi nunca?**
Porque al entrenar 1 de cada 20 acciones es al azar: junto a una estantería, una acción al azar puede meterle en ella, y si lleva objeto puede soltarlo fuera. En la evaluación la política es greedy y no tiene esas acciones.

**¿Por qué la longitud media al entrenar (14,0) es menor que en la evaluación (23,7) en el entorno 1?**
Al entrenar, los fallos son choques, que terminan pronto. En la evaluación los pocos fallos son bucles que duran 500 pasos y suben la media. Si se miran solo los éxitos, la evaluación da 13,0 pasos.

## Diapositiva 9 · Lo que no funcionó

**¿Por qué −0,01 por paso daba bucles?**
Con −0,01, dar un paso de más apenas cambia el retorno. Los Q de las acciones quedaban casi empatados: la diferencia era de unas 0,1 sobre valores de unos 11. Con aproximación, un error pequeño basta para que la acción greedy sea la equivocada. Con ε = 0,05 llegaba el 94 % de las veces (lo aleatorio le saca del bucle), pero con greedy, el 53 %. Con −0,1, cada paso de más cuesta 10 veces más y las acciones se separan.

**¿Por qué fallaba el shaping con γ = 0,99?**
Con F = γΦ(s′) − Φ(s) y Φ = −d, en un paso en el que no se acerca:
F = −γd + d = (1 − γ)d.
A 5 m eso es +0,05, más que el coste por paso que teníamos. Quedarse lejos oscilando salía rentable: el éxito pasó del 93 % a los 15 000 pasos al 28 % a los 50 000, con un 72 % de episodios sin terminar. Con γ = 1 en el shaping, ir y volver suma 0.

**Las cifras de esa gráfica, ¿son comparables?**
Son del entorno 1, política greedy en 100 posiciones. Los tres intentos fallidos se entrenaron 50 000 pasos y la versión final 60 000, así que la comparación es orientativa, con una semilla. El efecto es grande en los tres casos.

## Diapositiva 10 · Evaluación

**¿Cómo se calcula «el óptimo»?**
Para cada episodio de la evaluación, buscamos con BFS el mínimo de acciones desde la misma posición inicial y con los mismos objetos. Es exacto porque el agente solo se mueve en pasos de 0,25 m, así que se mueve en una rejilla. Cuenta también las acciones de coger y soltar.

**¿Qué significa +0,8 sobre el óptimo?**
De media, en los episodios con éxito, el agente usa 0,8 acciones más que el camino más corto (entorno 1: 13,0 frente a 12,2).

**¿Qué muestra la barra horizontal?**
Cómo se reparten los 1000 episodios: con el camino óptimo exacto, con 1–2 pasos de más, con 3 o más, o sin éxito (gris). Por ejemplo, en el entorno 3: 77 % óptimos, 17 % con 1–2 pasos de más y algo más del 1 % sin éxito.

**¿Por qué el entorno 1 tiene menos caminos óptimos (49 %) si es el más fácil?**
Su episodio es muy corto, así que un paso de más pesa mucho. Además, el objetivo es el borde de un círculo de 0,8 m: coger un paso antes o después ya cuenta como +1. Que haya pocos óptimos exactos no significa que lo haga mal: la media es 0,8 pasos de más.

**¿Por qué 1000 posiciones y no 100?**
Con 100 posiciones, cada fallo es un 1 % y el error de la estimación ronda ±2 %. Con 1000, ronda ±1 %. Con 100 posiciones nos salía 97 % en el entorno 3 y con 1000, 98,8 %: la diferencia es ruido.

**¿Por qué la longitud media (23,7) es mucho mayor que los pasos con éxito (13,0) en el entorno 1?**
Porque la media incluye los episodios fallidos, y todos son bucles cortados a los 500 pasos. 22 episodios de 1000 a 500 pasos suman unos 11 pasos a la media: 0,978 × 13,0 + 0,022 × 500 ≈ 23,7.

**¿Y el retorno medio?**
Con 1000 posiciones: unos 10,3 en el entorno 1, 15,5 en el 2 y 14,7 en el 3. Se puede descomponer: +10 por el éxito, + (Φ final − Φ inicial) del shaping, que es casi la distancia inicial, −0,1 × pasos (+1 al coger en los entornos 2 y 3). No es comparable entre entornos porque la recompensa es distinta.

## Diapositiva 11 · Trayectorias

**¿Qué se ve?**
Recorridos reales de la política greedy desde posiciones de la evaluación. El punto es la salida. En azul, va al objeto; en naranja, lo lleva a la zona. Va en línea casi recta y rodea las estanterías por el extremo. En el entorno 3, los puntos grises son los objetos de ese episodio: va a por el más cómodo, no siempre el mismo.

**¿Por qué el recorrido es en «escalera»?**
Porque solo tiene 4 movimientos (arriba, abajo, izquierda y derecha). Cualquier camino en diagonal es una escalera, y todas las escaleras con el mismo número de pasos son igual de óptimas.

**¿Siempre va al objeto más cercano?**
Las características apuntan al objeto más cercano en línea recta, pero la red puede elegir otro si el camino es mejor, porque también recibe la distancia a cada objeto.

## Diapositiva 12 · Vídeos

**¿Cómo se han grabado los vídeos?**
Con `grabar_videos.py`: carga los pesos de cada entorno y juega 4 episodios seguidos con la política greedy (ε = 0), desde posiciones de la evaluación. Guarda el render del entorno como GIF; cada fotograma lleva el número de episodio, el paso y el evento. No aprende mientras graba.

**¿Por qué solo 4 episodios por entorno?**
Por tiempo: la presentación dura 8 minutos. La diapositiva anterior enseña varias trayectorias a la vez y la tabla de evaluación resume los 1000 episodios.

## Diapositiva 13 · Conclusiones y fallos

**¿Qué es un «bucle de 2 pasos»? Un ejemplo.**
Desde (2,59; 0,91), en el entorno 1, sube hasta y = 2,41 y oscila entre y = 2,16 y 2,41 hasta agotar los 500 pasos. En y = 2,41 está a 0,83 m del objeto 1: le faltan 3 cm para poder coger. La política greedy es determinista: si en A la mejor acción lleva a B y en B la mejor lleva a A, se queda ahí para siempre. Pasa donde la red estima mal por poco (junto al umbral de 0,8 m), o donde dos opciones valen casi lo mismo. Por ejemplo, bajo la estantería 2 en (5,1; 0,5), rodearla por la izquierda o por la derecha cuesta casi igual, y oscila izquierda–derecha.

**¿Qué muestra el mapa de cruces?**
Las 1000 posiciones de salida del entorno 1. Puntos azules: éxito. Cruces naranjas: las 22 que no terminan (2,2 %), ninguna por choque. Se concentran pegadas a la pared de arriba (y ≈ 9,7) y entre las estanterías 1 y 2, abajo.

**¿Cómo lo arreglaríais?**
- Más entrenamiento o más semillas, para elegir la mejor.
- Replay con prioridad, para repasar más las transiciones con mucho error, que suelen ser esas zonas.
- Dueling DQN, que estima mejor el valor cuando varias acciones valen casi lo mismo.
- En la evaluación, una regla que detecte que vuelve a un estado ya visitado y elija la segunda mejor acción.

**¿Por qué casi no choca?**
Porque chocar cuesta −10 y termina el episodio, y porque los rayos le dicen exactamente cuánto espacio libre tiene en cada dirección. El único choque de 3000 episodios es en el entorno 3.

**¿Qué haríais con más tiempo?**
Repetir cada entorno con 3 semillas, porque ahora es una sola. Ya hemos comprobado que el agente del entorno 3 resuelve el 2 sin reentrenar (99,2 % en 1000 posiciones, 0,5 % de choques): ha aprendido la tarea, no las posiciones de los objetos.

## Sesión 1 (sin diapositiva, por si preguntan)

**¿Qué muestran las curvas?**
El éxito de la política greedy (ε = 0) en 100 posiciones de validación, cada 100 episodios de entrenamiento. No aprende mientras se valida. Las dos acaban en el 100 %. En la evaluación final con 1000 posiciones, SARSA llega al 100 % (24,0 pasos de media) y Q-learning al 99,7 % (23,1 pasos).

**¿Por qué Q-learning sube antes que SARSA?**
Por dos motivos. Primero, sus hiperparámetros: α = 0,1 frente a 0,05, y ε llega a 0 en el 30 % del entrenamiento (episodio 600) frente al 80 % de SARSA (episodio 1600). Segundo, el algoritmo: Q-learning es off-policy y aprende el valor de la política greedy aunque explore, mientras que SARSA es on-policy y aprende el valor de la política ε-greedy que sigue. Mientras ε es grande, SARSA aprende a ir «con cuidado» y su política greedy tarda más en ser buena. Por eso SARSA da el salto hacia el episodio 1500, cuando ε ya es casi 0.

**¿Por qué SARSA cae al 48 % en el episodio 800?**
Con aproximación por tiles, actualizar un tile cambia el valor de todas las posiciones que lo comparten. Una actualización puede estropear la acción greedy en una zona y generar bucles. Es el mismo tipo de inestabilidad que vemos luego en DQN.

**¿Qué es el tile coding?**
Se cubre el plano con varias rejillas (tilings) desplazadas entre sí. Cada posición activa un tile de cada rejilla, y q̂(s, a) es la suma de los pesos de los tiles activos. Con tiles 8×8 y 16 tilings, la resolución efectiva es más fina que la de una sola rejilla.

**¿Por qué choque −100?**
Con paso −1 y γ = 0,99, el retorno de un camino largo ronda −45. Si chocar costara menos, por ejemplo −5, desde lejos le compensaría estrellarse. −100 = −1/(1 − γ) es peor que cualquier camino.
