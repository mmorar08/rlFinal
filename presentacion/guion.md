# Guion de la presentación (máx. 8 min)

Grupo 2: Marcos Morán y Alejandro Camahort. Las diapositivas están en inglés (`presentacion.pdf`) y se presenta en español.
Los tiempos son orientativos y suman unos 7 min 20 s. Las diapositivas siguen los apartados de la guía: introducción, metodología, MDP e hiperparámetros, entrenamiento, evaluación y conclusiones.
Reparto: **Alejandro 1–6** (problema y MDP, unos 3 min 20 s) y **Marcos 7–13** (algoritmo y resultados, unos 4 min; texto para leer en `guion_marcos.md`).
La sesión 1 (opcional en la guía) no tiene diapositiva; si preguntan, ver las preguntas de la sesión 1 al final.

---

**1 · Portada (10 s)**
«Somos el grupo 2, Marcos Morán y Alejandro Camahort. Hemos entrenado con DQN, y con características diseñadas por nosotros, un agente que recoge objetos en un almacén y los lleva a una zona de entrega.»

**2 · Introducción (35 s)**
- El recinto es el mismo que en la sesión 1: las estanterías tienen objetos y la zona de entrega está arriba.
- En el entorno 1 basta con coger un objeto. En el 2 hay que cogerlo y soltarlo en la zona verde. El 3 es igual que el 2, pero los objetos cambian de sitio en cada episodio.
- Si choca o suelta fuera de la zona, el episodio termina en fracaso. Hay que acabar en el menor número de pasos.
- Dato clave: un agente que actúa al azar coge un objeto el 10 % de las veces, pero **no entrega nunca**. Lo difícil es explorar.

**3 · Metodología (35 s)**
- La tubería se lee de izquierda a derecha: de las 11 observaciones calculamos 15 características, una red da el valor Q de cada acción y elegimos con ε-greedy. La recompensa es distinta en cada entorno.
- Entrenamos el mismo algoritmo en orden, 1 → 2 → 3, con **un solo agente por entorno** y sin imágenes.
- Hacemos un cambio cada vez y lo apuntamos en el cuaderno aunque falle. La evaluación final usa 1000 posiciones que no se ven al entrenar.

**4 · Definición del MDP (35 s)**
- La tabla es el MDP de cada entorno: estados, acciones, recompensa, γ = 0,99, estado inicial, estados terminales y truncado.
- El entorno 1 tiene 5 acciones porque no existe soltar. En el 2 y el 3, soltar fuera también es terminal.
- Truncar no es terminar: al cortar en 1000 pasos seguimos haciendo bootstrap. Las transiciones son deterministas.

**5 · Estado (40 s)**
- Señalar la figura: posición, si lleva objeto, el **vector al objetivo** (objeto o zona, según la fase), si puede coger, si está en la zona, 4 rayos de espacio libre y la distancia a cada objeto.
- Idea clave: el vector es **relativo al agente**. En el entorno 3 el objeto cambia de sitio, pero «ir hacia él» se representa igual, y por eso generaliza.

**6 · Recompensa (45 s)**
- +10 al terminar bien, −10 al fallar y −0,1 por paso para que busque el camino corto.
- Shaping por potencial: Φ es menos la distancia que le queda. Acercarse suma y alejarse resta.
- Señalar el mapa: cuanto más oscuro, menos le queda. Es una diferencia de potenciales, así que una ida y vuelta suma cero y no puede «ganar puntos» dando vueltas.

**7 · Algoritmo e hiperparámetros (40 s, empieza Marcos)**
- Es un DQN escrito por nosotros en PyTorch.
- Usamos lo visto en clase: replay, red objetivo, Double DQN y retornos de 3 pasos, que son la versión hacia delante de las trazas de elegibilidad.
- Los hiperparámetros están en la tabla. Al acabar nos quedamos con los pesos de la mejor validación.

**8 · Entrenamiento (50 s)**
- Curvas: en azul, la política greedy en validación; en naranja, los episodios de entrenamiento con exploración.
- En los entornos 2 y 3 el primer éxito llega a los 75 000 y 93 000 pasos: hasta que no encadena coger, llevar y soltar, no tiene nada que aprender.
- En el entorno 1 la validación cae al 13 % y se recupera, porque DQN es inestable. La estrella marca los pesos que guardamos.
- Tabla: al final del entrenamiento todavía falla bastante (72–74 % en el 2 y el 3), pero es por la ε = 0,05: suelta fuera o se mete en una estantería por una acción al azar. La política greedy no tiene esos fallos.

**9 · Lo que no funcionó (35 s)**
- Con un coste por paso de −0,01 aparecían bucles. Con shaping con γ = 0,99, oscilaba. Si nos quedábamos con los últimos pesos, perdíamos 11 puntos.
- Cada error cambió el diseño final.

**10 · Evaluación (45 s)**
- 1000 posiciones que no se usan al entrenar, con la política greedy.
- Éxito del 97,8 %, 99,1 % y 98,8 %, con un solo choque en 3000 episodios. El resto son bucles cortados a los 500 pasos; por eso la longitud media sube y la recompensa media es 10–15.
- Lo comparamos con el camino más corto calculado por BFS: de media sobra menos de un paso. La barra lo enseña: en el entorno 3, el 77 % de los episodios son exactamente óptimos.

**11 · Trayectorias (15 s)**
- En azul va a por el objeto y en naranja lo lleva a la zona. Va por el camino más directo y rodea las estanterías.

**12 · Vídeos (25 s)**
- Los tres GIF se reproducen solos en el PowerPoint (`presentacion.pptx`); en el PDF solo se ve el primer fotograma.
- Comentar uno mientras se mueve: en el 3, los objetos están en otro sitio y aun así va directo al más cómodo, lo coge y lo suelta en la zona.

**13 · Conclusiones (35 s)**
- Resultados: 98–99 % en los tres entornos, a menos de un paso del óptimo. El agente del entorno 3 resuelve el 2 sin reentrenar.
- Dificultades: la exploración, la escala de la recompensa y la inestabilidad de DQN.
- Mejoras: el 1–2 % que falla son bucles de 2 pasos (las cruces del mapa). Se podrían probar varias semillas, replay con prioridad, Dueling y una regla anti-bucle.
- «Gracias.»
