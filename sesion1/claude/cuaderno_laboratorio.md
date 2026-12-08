# Cuaderno de laboratorio · Práctica 3 · Sesión 1

> El enunciado pide registrar todo, incluido el trabajo previo: diseños,
> experimentos (también los que no funcionaron) y resultados.

## 1. Trabajo previo: área de influencia

Punto (5, 7,5) salvo en `pared.png` (4,6, 3). d = n·(nx+1)·(ny+1).

| Figura    | n_tiles | tilings | Desplaz.   | d    | Tile (m) | Área (m²) | Observaciones |
|-----------|---------|---------|------------|------|----------|-----------|---------------|
| t1.png    | 10×10   | 1       | asimétrico | 121  | 1×1      | 1,0       | Tabular por celdas: influencia = 1 en todo el tile y 0 fuera. Discontinuidad brusca en los bordes |
| nt2.png   | 10×10   | 2       | asimétrico | 242  | 1×1      | 1,8       | Solo 3 niveles (0, ½, 1): resolución muy pobre |
| base.png  | 10×10   | 8       | asimétrico | 968  | 1×1      | 3,1       | Referencia. Influencia decreciente con la distancia, casi isótropa |
| nt16.png  | 10×10   | 16      | asimétrico | 1936 | 1×1      | 3,4       | Área casi igual a la de 8 tilings, pero el perfil es más suave y fino |
| n4.png    | 4×4     | 8       | asimétrico | 200  | 2,5×2,5  | 18,9      | Generalización enorme: llega hasta la zona objetivo y al obstáculo central |
| n20.png   | 20×20   | 8       | asimétrico | 3528 | 0,5×0,5  | 0,8       | Muy específico: casi no generaliza y hace falta mucha más experiencia |
| unif.png  | 10×10   | 8       | uniforme   | 968  | 1×1      | 2,9       | Forma anisótropa, con artefactos diagonales (fig. 9.11 de S&B) |
| pared.png | 10×10   | 8       | asimétrico | 968  | 1×1      | 3,1       | La influencia **cruza el obstáculo**: lo aprendido a un lado contamina el otro |

Conclusiones (especificidad vs generalización):

- **El tamaño del tile fija el alcance de la generalización** (≈ 2× el ancho del
  tile en cada dirección). Con tiles grandes se generaliza mucho (aprendizaje
  rápido), pero se pierde la capacidad de discriminar (resolución).
- **El número de tilings fija la resolución**, es decir, la finura con que se
  distinguen dos posiciones (≈ ancho_tile / n). Apenas cambia el área de
  influencia, pero hace el perfil más suave. Cuesta más memoria y más cálculo.
- **El desplazamiento asimétrico (1, 3)** da una generalización más homogénea
  en todas las direcciones que el uniforme (1, 1), que la sesga en diagonal.
- **Riesgo en este entorno**: las paredes miden 0,2 m de ancho. Si los tiles
  son más anchos, el valor "salta" la pared: posiciones a ambos lados comparten
  pesos aunque no estén conectadas, y eso genera errores de valor y de política
  cerca de los obstáculos (`pared.png`). Para no colisionar hace falta
  resolución fina cerca de las paredes.
- Como hay `n` tiles activos, el paso efectivo de una actualización en `s` es
  α·n veces el error TD. Por eso se usa α = α₀ / n (S&B, ec. 9.19).

## 2. Diseño de la recompensa

Función (versión 1, 2026-11-12):

| Situación              | Recompensa |
|------------------------|------------|
| Choca (pared/obstáculo)| −100       |
| Llega al objetivo      | 0          |
| Paso normal            | −1         |

Justificación:

- **Camino más corto**: cada paso cuesta −1, así que el retorno de llegar en N
  pasos es G = −(1 − γ^(N−1)) / (1 − γ) ≈ −(N−1), que crece al bajar N. γ < 1
  refuerza lo mismo.
- **Llegar = 0**: no hace falta premio; llegar es bueno porque corta la
  sangría de −1.
- **No chocar**: el peor camino (≤ 60 pasos según `evaluacion.py`) vale
  G ≈ −(1 − 0,99^59)/0,01 ≈ −45. Para que estrellarse nunca compense hace
  falta choque < −45. Con −100 = −1/(1−γ) también es peor que vagar
  indefinidamente (cota −100), así que chocar es siempre lo peor.
- **Descartado −5 por chocar**: desde cualquier punto a más de ~6 pasos del
  objetivo, suicidarse (−5) daba más retorno que llegar → el agente aprende
  a estrellarse.
- Con q0 = 0 y recompensas ≤ 0 la inicialización es **optimista** →
  favorece la exploración.

### Ideas para revisar al final (mejoras posibles)

- [ ] Probar choque −50 / −200: con penalización grande el agente puede dar
      rodeos lejos de las paredes (sobre todo SARSA) → peor ranking de pasos.
      Con penalización pequeña (> −45) arriesgamos suicidios.
- [ ] Ver si una penalización grande obliga a bajar α (errores TD grandes).
- [ ] *Reward shaping* basado en potencial F = γΦ(s') − Φ(s) (Ng et al.,
      1999), p. ej. Φ = −distancia al objetivo: acelera el aprendizaje **sin
      cambiar la política óptima**. Ojo: la distancia euclídea engaña por
      culpa de los obstáculos.
- [ ] Mirar el mapa de valores (`--mapa`): debería parecer un "embudo" hacia
      el objetivo con valores ≈ −(pasos restantes).

## 3. Programas de ε

- SARSA (v1): lineal de 0,3 a 0 en el 80 % de los episodios; último 20 % con
  ε = 0 (política greedy pura → SARSA aprende la óptima determinista, GLIE).
- Q-learning:

Prueba de programas de ε para SARSA (10×10, 8 tilings, α = 0,1/8, γ = 0,99,
2000 ep., seed 0). Validación greedy en 100 posiciones:

| Programa                   | 500 | 1000 | 1500 | 2000 | Finales a los 2000 |
|----------------------------|-----|------|------|------|--------------------|
| Fijo 0,1                   | 28% | 42%  | 63%  | 70%  | 70 objetivo, 30 sin llegar |
| Exponencial 0,3 → 0,001    | 27% | 42%  | 71%  | 70%  | 70 objetivo, 30 sin llegar |
| **Lineal 0,3 → 0 (80 %)**  | 26% | 55%  | 65%  | **75%** | 75 objetivo, 24 sin llegar, 1 choque |

Los fallos son casi todos **"sin llegar"**: la política greedy se queda en
bucles, casi nunca choca. El programa de ε influye poco; probablemente α y el
tile coding pesen más → fase 5.

## 4. Experimentos

| # | Algoritmo | α | n_tiles | tilings | q0 | ε | Éxito val. | Pasos medios | Notas |
|---|-----------|---|---------|---------|----|---|------------|--------------|-------|
| 1 | SARSA | 0,0125 (0,1/8) | 10×10 | 8 | 0 | lineal 0,3→0 (80 %) | 75 % | 20,1 | 1 choque, 24 sin llegar. Entrenamiento: 99,5 % en los últimos 200. Figuras `claude/figuras/sarsa_v1_*.png` |

| 2 | Q-learning | 0,0125 (0,1/8) | 10×10 | 8 | 0 | lineal 0,3→0 (80 %) | 62 % | 17,7 | 1 choque, 37 sin llegar. Entrenamiento: 100 % en los últimos 200 (36,7 pasos). Figuras `claude/figuras/v1_*.png` |

**Exp. 1, observaciones:**
- Los fallos "sin llegar" se concentran **abajo** (y < 2,5) y en la franja
  derecha: es la zona más lejana al objetivo, a la que el valor llega
  propagándose hacia atrás desde el objetivo y donde aún no ha convergido
  (valores ≈ −35/−40). Ahí la política forma bucles (flechas enfrentadas).
- **Entrenamiento 99,5 % vs validación 75 %, ambos con ε = 0**: durante el
  entrenamiento el agente sigue **aprendiendo dentro del episodio**. Si
  entra en un bucle, cada vuelta resta −1, los pesos bajan y acaba saliendo.
  En validación los pesos están congelados y el bucle es eterno.
- Las curvas aún suben al final → falta aprendizaje: probar α mayor, tiles
  más grandes (más generalización) o más tilings.

### Barrido 1 · α (2026-11-17)

Config. fija: 10×10, 8 tilings, γ = 0,99, q0 = 0, ε lineal 0,3→0 (80 %),
2000 episodios. 3 semillas (0, 1, 2). Evaluación greedy en las 100
posiciones de validación **y en 1000 posiciones nuevas** (seed 777), más
parecidas a la leaderboard.

| α | α₀ = α·8 | SARSA val. (s0/s1/s2) | SARSA 1000 pos. (media ± sd) | Q-learning val. | Q-learning 1000 pos. |
|---|---|---|---|---|---|
| 0,0125 | 0,1 | 75 / 80 / 73 | 832 ± 29 | 62 / 69 / 68 | 714 ± 36 |
| 0,025  | 0,2 | 97 / 97 / 97 | 981 ± 1  | 83 / 83 / 78 | 871 ± 14 |
| 0,05   | 0,4 | 99 / 100 / 100 | 987 ± 12 | 85 / 87 / 87 | 917 ± 7 |
| **0,1** | **0,8** | **99 / 100 / 100** | **997 ± 2** | **97 / 96 / 88** | **962 ± 7** |
| 0,2    | 1,6 | 0 / 0 / 2 | 0–38 (todo choques y bucles) | diverge (ep. 203–241) | diverge |
| 0,4    | 3,2 | diverge (ep. 128–224) | diverge | diverge (ep. 316–443) | diverge |

Detalle de fallos (1000 pos., suma de las 3 semillas):
- SARSA: "sin llegar" 485 → 52 → 31 → **0** al subir α de 0,0125 a 0,1.
  Choques 19 → 5 → 9 → 10 (siempre pocos).
- Q-learning: "sin llegar" 847 → 385 → 240 → 111. Choques ≤ 8.

Pasos: la media sube con α (≈ 20 → 23,5) solo porque **llegan posiciones
más lejanas**. Sobre las 901 posiciones a las que llegan todos los agentes
con α = 0,1: SARSA 22,5–22,8 y Q-learning 22,4–22,6 (casi iguales).
En posiciones comunes, SARSA alarga ligeramente el camino al subir α
(17,6 → 18,0); Q-learning no cambia (≈ 15,5).

**Conclusiones:**
- La hipótesis se cumple: con α₀ = 0,1 faltaba velocidad. El valor no
  llegaba a la zona lejana y aparecían los bucles. Al subir α desaparecen.
- **Precipicio entre α₀ = 0,8 y 1,6.** Con tile coding una actualización
  mueve q̂(S,A) en α·n·δ = α₀·δ. Con α₀ > 1 se **pasa del objetivo**
  (sobrecorrige), y junto con el bootstrapping el error crece episodio a
  episodio → divergencia. Lo predice la teoría (S&B ec. 9.19): α₀ ≤ 1.
- Q-learning se acerca antes al precipicio. Con α₀ = 0,8 su curva de
  validación se estanca en ≈ 17–22 % entre los episodios 400 y 1200, y solo
  se recupera cuando ε → 0 (inestabilidad off-policy, tríada mortal). SARSA
  con α₀ = 0,8 es estable.
- La diferencia SARSA > Q-learning se mantiene con 3 semillas: no era ruido.
- Siguiente: probar α₀ entre 0,8 y 1,6 (p. ej. 1,0 y 1,2) y pasar al
  barrido de tiles con α ≈ 0,1 como referencia.

### Barrido 2 · Valores extremos (2026-11-17)

Evaluación en 1000 posiciones (seed 777). **Pasos extra** = pasos − camino
más corto, calculado con BFS sobre la rejilla de pasos de 0,25 m (máximo
57, medio 23,0). Es la métrica 2 del leaderboard. Formato: llegadas
(choques, sin llegar, pasos extra) por semilla.

**A · α al límite** (10×10, 8 tilings):

| α₀ | SARSA | Q-learning |
|---|---|---|
| 0,8 | 994 / 997 / 999 (extra 0,4–0,8) | 964 / 969 / 952 (extra 0,4–0,5) |
| 1,0 | **992 / 1000 / 996** (extra 0,4–2,2) | **0 / 0 / 0** (todo bucles) |
| 1,2 | 2 / 0 / 0 (choques y bucles) | 4 / 23 / 52 |

→ SARSA aguanta hasta α₀ = 1; Q-learning se rompe ya en α₀ = 1. El límite
teórico α₀ ≤ 1 se cumple. Q-learning (off-policy) es más frágil.

**B · Tile coding extremo** (α₀ = 0,8, α = 0,8/tilings, semillas 0 y 1):

| n_tiles | tilings | SARSA llegadas | SARSA extra | Q-l. llegadas | Q-l. extra |
|---|---|---|---|---|---|
| 4×4 | 8 | 982 / 982 (18 ch.) | 0,2–0,3 | 990 / 986 (10–14 ch.) | 0,4–0,6 |
| 4×4 | 16 | 986 / 989 (11–14 ch.) | 0,2–0,5 | 989 / 992 | 0,2 |
| 4×4 | 32 | 990 / 993 (7–10 ch.) | 0,1–1,0 | 992 / 990 | 0,2 |
| 6×6 | 8 | 999 / 988 | 0,2–0,6 | 990 / **996** | 0,5 |
| 6×6 | 16 | 997 / 991 | 0,8 | 996 / 975 | 0,3 |
| 6×6 | 32 | 997 / 986 | 0,8 | 969 / 989 | 0,2–0,4 |
| 8×8 | 8 | 999 / 995 | 0,6–0,9 | **995 / 991** | 0,4 |
| **8×8** | **16** | **1000 / 1000** (0 ch.) | 0,6–1,0 | 980 / 982 | 0,2–0,4 |
| 8×8 | 32 | 999 / 1000 | 0,7–0,9 | 978 / 978 | 0,1–0,4 |
| 10×10 | 8 | 994 / 997 / 999 | 0,4–0,8 | 964 / 969 / 952 | 0,4–0,5 |
| 12×12 | 8–32 | 995–999 | 1,0–1,5 | 914–963 | 0,2–1,0 |
| 16×16 | 8–32 | 986–993 | 0,9–1,7 | 861–900 | 0,3–0,5 |
| 20×20 | 8–32 | 961–975 | 1,1–1,6 | 784–839 | 0,3–0,4 |

**Conclusiones:**
- **El tamaño del tile pesa mucho más que el nº de tilings.** Al cambiar
  los tilings (8 → 32) apenas se mueven los resultados.
- **Tiles grandes (4×4) → choques** (7–18 de 1000): el valor salta las
  paredes de 0,2 m (`pared.png`). Pero **no dan rodeos**: pasos extra ≈ 0,2.
- **Tiles pequeños (≥ 12×12) → bucles** ("sin llegar"): no da tiempo a
  propagar el valor en 2000 episodios. Q-learning lo sufre mucho más
  (20×20: ~800 llegadas).
- **Punto óptimo: tiles de 1,25–1,7 m (6×6 a 8×8).** SARSA 8×8×16 llega
  desde **1000/1000 con las dos semillas y 0 choques**. Q-learning 8×8×8 y
  6×6×8 llegan a 991–996 (antes 962).
- **Q-learning da caminos más cortos que SARSA** (extra ≈ 0,2–0,5 frente a
  0,6–1,5). Es el efecto *cliff walking*: SARSA aprende sobre su política
  ε-greedy y se aparta de las paredes; Q-learning aprende la greedy y va
  pegado a ellas.
- Para el leaderboard: SARSA para el ranking de llegadas y Q-learning para
  el de pasos.

### Barrido 3 · Programa de ε en Q-learning

Q-learning 8×8, 8 tilings, α = 0,1, 2000 episodios; solo cambia el programa
de ε. 3 semillas, evaluación greedy en 1000 posiciones (semilla 777); «extra»
= pasos de más frente al camino mínimo (BFS), en los episodios que llegan.
Script: `claude/barrido_eps.py . fraccion`. Los resultados de la primera
ejecución no se apuntaron: se repitió el 2026-12-08 con el mismo código.

| Programa de ε | Llegadas (s0 / s1 / s2) | Media | Choques (total) | Extra medio |
|---|---|---|---|---|
| 0,3 → 0 en el 80 % (base) | 995 / 991 / 982 | 989,3 | 6 | 0,45 |
| 0,3 → 0 en el 60 % | 993 / 986 / 991 | 990,0 | 4 | 0,30 |
| 0,3 → 0 en el 50 % | 986 / 999 / 995 | 993,3 | 2 | 0,22 |
| 0,3 → 0 en el 40 % | 986 / 1000 / 990 | 992,0 | 3 | 0,34 |
| **0,3 → 0 en el 30 %** | **997 / 992 / 995** | **994,7** | **2** | **0,21** |
| 0,1 → 0 en el 50 % | 989 / 989 / 991 | 989,7 | 4 | 0,29 |

**Conclusión:** para Q-learning conviene dejar de explorar antes. Con ε a 0 en
el 30 % (episodio 600) llega más veces y con la mitad de pasos de más que con
el 80 %. Q-learning aprende la política greedy aunque explore, así que no
necesita una fase larga de exploración; con más episodios greedy afina los
caminos. Las diferencias entre semillas (hasta 14 llegadas) son del mismo
orden que entre programas: el 30 % es el mejor de media, no en cada semilla.
Se elige 0,3 → 0 en el 30 % para el agente de Q-learning entregado.

## 5. Comparación SARSA vs Q-learning

**Primera comparación (exp. 1 y 2: misma config., seed 0)**

| | SARSA | Q-learning |
|---|---|---|
| Validación greedy | **75 %** | 62 % |
| Pasos medios de las llegadas | 20,1 | 17,7 (*no comparable*: media sobre otro subconjunto de posiciones, más cercanas) |
| Retorno medio entrenando | −68,8 | −72,8 |
| Pasos totales de experiencia | 96 992 | 103 234 |
| Fallos | casi todos "sin llegar" (bucles) | ídem, más en la franja derecha y en la parte superior derecha |

- Durante el 80 % con ε > 0, Q-learning tiene peor retorno al entrenar, como
  predice la teoría (aprende la política greedy, no la que sigue).
- Con ε = 0 (último 20 %), ambos son casi el mismo algoritmo: el A′ greedy de
  SARSA coincide con el `max` de Q-learning salvo empates.
- **Solo una semilla**: la diferencia del 13 % puede ser ruido. Para
  concluir, repetir con varias semillas.

## 6. Agentes enviados

Configuraciones elegidas a partir de los barridos de la sección 4 (γ = 0,99,
2000 episodios, choque −100, paso −1). Pesos en `sesion1/entrega/` y salida
del entrenamiento en `log_sarsa.txt` y `log_q.txt`.

| | SARSA (`G2_sarsa.npz`) | Q-learning (`G2_q_learning.npz`) |
|---|---|---|
| Tile coding | 8×8 tiles, 16 tilings (d = 1296) | 8×8 tiles, 8 tilings (d = 648) |
| α | 0,05 | 0,1 |
| ε | lineal 0,3 → 0 en el 80 % | lineal 0,3 → 0 en el 30 % |
| Entrenamiento | 70 852 pasos, 11 s; últimos 200 episodios: 99 % de éxito, 23,9 pasos | 72 359 pasos, 12 s; últimos 200: 100 %, 23,5 pasos |
| Validación greedy (100 pos.) | 100 / 100, 25,6 pasos | 100 / 100, 24,8 pasos |
| Evaluación (1000 pos., semilla 777) | **100 %**, 24,0 pasos | **99,7 %**, 23,1 pasos |

SARSA para el ranking de llegadas y Q-learning para el de pasos, como se
concluye en el barrido 2; el ε de Q-learning sale del barrido 3.
