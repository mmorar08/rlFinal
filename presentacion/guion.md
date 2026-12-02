# Guion de la presentación (máx. 8 min)

Grupo 2: Marcos Morán y Alejandro Camahort. Diapositivas en inglés (`presentacion.pdf`); se presenta en español.
Tiempos orientativos: suman ~7 min 40 s.
Reparto propuesto: **Marcos 1–6** (problema y MDP) y **Alejandro 7–12** (algoritmo y resultados). Así hablamos 4 min cada uno.
Si vamos justos de tiempo, la diapositiva 3 (sesión 1) es opcional: se pasa en 10 s.

---

**1 · Portada (10 s)**
«Somos el grupo 2. Hemos entrenado un agente que recoge objetos en un almacén y los lleva a una zona de entrega, con DQN y características diseñadas por nosotros.»

**2 · El problema (45 s)**
- Mismo recinto que en la sesión 1: las estanterías tienen objetos y arriba está la zona de entrega.
- Entorno 1: basta con coger un objeto. Entorno 2: hay que cogerlo y soltarlo en la zona verde. Entorno 3: igual, pero los objetos cambian de sitio en cada episodio.
- Chocar o soltar fuera termina el episodio en fracaso. Queremos acabar en el menor número de pasos.
- Dato clave: un agente al azar coge un objeto el 10 % de las veces, pero **no entrega nunca**. Explorar es lo difícil.

**3 · Sesión 1 (30 s, opcional)**
- Con tile coding, SARSA llegaba 1000/1000. En el mapa, las flechas son la política y el color, el valor: lo oscuro, abajo, es lo más lejano a la meta.
- Nos llevamos tres lecciones: el tamaño del tile manda, el choque tiene que costar mucho y los fallos son bucles. Por eso validamos siempre con la política greedy y en muchas posiciones.

**4 · Metodología (40 s)**
- Seguir la tubería de izquierda a derecha: de las 11 observaciones calculamos 15 características, una red da el valor Q de cada acción y elegimos con ε-greedy.
- El mismo algoritmo para los tres entornos, entrenados en orden, con **un solo agente por entorno**, sin imágenes.
- Un cambio cada vez, apuntado en el cuaderno aunque falle.

**5 · Estado (50 s)**
- Señalar la figura: posición, si lleva objeto, el **vector al objetivo** (objeto o zona, según la fase), si puede coger, si está en la zona, 4 rayos de espacio libre y la distancia a cada objeto.
- Idea clave: el vector es **relativo al agente**. En el entorno 3 el objeto cambia de sitio, pero «ir hacia él» se representa igual, y por eso generaliza.

**6 · Recompensa (55 s)**
- +10 al terminar bien, −10 al fallar, −0,1 por paso para que busque el camino corto.
- Shaping por potencial: Φ es menos la distancia que le queda. Acercarse suma, alejarse resta.
- Señalar el mapa: cuanto más oscuro, menos le queda. Es una diferencia de potenciales, así que una ida y vuelta suma cero y no puede «ganar puntos» dando vueltas.

**7 · Algoritmo (50 s)**
- DQN escrito por nosotros en PyTorch.
- Lo visto en clase: replay, red objetivo, Double DQN y retornos de 3 pasos, que son la versión hacia delante de las trazas de elegibilidad.
- Hiperparámetros en la tabla. Al acabar nos quedamos con los pesos de la mejor validación.

**8 · Lo que no funcionó (45 s)**
- Coste por paso −0,01: bucles. Shaping con γ = 0,99: oscilaba. Quedarnos con los últimos pesos: perdíamos 11 puntos.
- Cada error cambió el diseño final.

**9 · Entrenamiento (50 s)**
- Azul: la política greedy en validación. Naranja: los episodios de entrenamiento con exploración.
- En los entornos 2 y 3 hay unos 100 000 pasos sin un solo éxito: hasta que no encadena coger, llevar y soltar, no tiene nada que aprender.
- En el entorno 1 la validación cae al 13 % y se recupera: DQN es inestable. La estrella marca los pesos que guardamos.

**10 · Evaluación (45 s)**
- 1000 posiciones que no se usan al entrenar, política greedy.
- 97,8 %, 99,1 % y 98,8 % de éxito y casi sin choques.
- Comparamos con el camino más corto calculado por BFS: de media sobra menos de un paso, y en el entorno 3 el 77 % de los episodios son óptimos exactos.

**11 · El agente en acción (25 s + GIF)**
- Azul: va a por el objeto. Naranja: lo lleva a la zona. Va por el camino más directo y rodea las estanterías.
- Si podemos, poner `resultados/e3/video.gif`.

**12 · Conclusiones (35 s)**
- 98–99 % en los tres entornos.
- Dificultades: la exploración, ajustar la escala de la recompensa y la inestabilidad de DQN.
- El 1–2 % que falla son bucles de 2 pasos, en las cruces del mapa.
- Mejoras: varias semillas, replay con prioridad, Dueling y una regla anti-bucle.
- «Gracias.»
