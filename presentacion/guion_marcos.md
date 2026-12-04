# Guion para leer · Marcos · diapositivas 7–13

Unos 4 minutos leyendo con calma. Lo que va entre corchetes es lo que hay que hacer; no se lee.

---

### 7 · Algoritmo e hiperparámetros (40 s)

Para aprender usamos un DQN que hemos programado nosotros en PyTorch. Una red neuronal recibe las 15 características y da el valor Q de cada acción.

[Señalar la columna izquierda] Lleva tres mejoras que vimos en clase. La primera es el *experience replay*: guardamos las transiciones y entrenamos con lotes al azar, para que los ejemplos no vayan correlacionados. La segunda es la red objetivo, que se copia cada 1000 pasos para que el objetivo no se mueva en cada actualización. La tercera es Double DQN, que reduce la sobreestimación del máximo. Además, en los entornos 2 y 3 usamos retornos de 3 pasos, que son la versión hacia delante de las trazas de elegibilidad.

[Señalar la tabla] Estos son los hiperparámetros. Al terminar no nos quedamos con los últimos pesos, sino con los de la mejor validación.

### 8 · Entrenamiento (50 s)

[Señalar las curvas] La línea azul es la política greedy, que validamos cada cierto tiempo en 100 posiciones. La naranja son los episodios de entrenamiento, que todavía exploran.

En los entornos 2 y 3 hay una zona plana al principio: el primer éxito no llega hasta los 75 000 y los 93 000 pasos. Hasta que no consigue coger, llevar y soltar por casualidad, no tiene nada que aprender. En el entorno 1 la validación cae al 13 % y se recupera sola, porque DQN es inestable. La estrella marca los pesos que guardamos.

[Señalar la tabla] Al final del entrenamiento, en los entornos 2 y 3 acierta un 72–74 %. Parece poco, pero es por el 5 % de acciones al azar: a veces suelta fuera o se mete en una estantería. La política greedy no tiene esos fallos, como se ve en la línea azul.

### 9 · Lo que no funcionó (35 s)

Antes de llegar aquí, tres cosas salieron mal. Con un coste por paso de −0,01, las acciones valían casi lo mismo y el agente se quedaba en bucles. Con el shaping con γ = 0,99, le compensaba quedarse lejos oscilando. Y si nos quedábamos con los últimos pesos, perdíamos 11 puntos. Cada uno de estos errores cambió el diseño final.

### 10 · Evaluación (45 s)

Para evaluar usamos 1000 posiciones de salida que el agente no ha visto al entrenar, con la política greedy.

[Señalar la columna de éxito] El éxito es del 97,8 %, el 99,1 % y el 98,8 %, con un solo choque en 3000 episodios. Los pocos fallos son bucles que cortamos a los 500 pasos; por eso la longitud media es más alta que los pasos de los episodios con éxito.

[Señalar la barra] También lo comparamos con el camino más corto, calculado con BFS. De media le sobra menos de un paso, y en el entorno 3 el 77 % de los episodios son exactamente óptimos.

### 11 · Trayectorias (15 s)

[Señalar un recorrido] En azul va a por el objeto y en naranja lo lleva a la zona. Va por el camino más directo y rodea las estanterías.

### 12 · Vídeos (25 s)

[Dejar que se reproduzcan] Aquí está cada agente en su entorno. [Señalar el entorno 3] En este, los objetos cambian de sitio en cada episodio, y aun así va directo a uno de ellos, lo coge y lo deja en la zona verde.

### 13 · Conclusiones (35 s)

Para terminar: conseguimos entre un 98 y un 99 % de éxito en los tres entornos, casi sin choques y a menos de un paso del camino óptimo. Además, el agente del entorno 3 resuelve el 2 sin reentrenar.

Lo más difícil fue la exploración, ajustar la escala de la recompensa y la inestabilidad de DQN.

[Señalar el mapa] El 1–2 % que falla son bucles de 2 pasos, las cruces de este mapa. Para mejorarlo probaríamos varias semillas, replay con prioridad, Dueling DQN y una regla que evite los bucles.

Muchas gracias.
