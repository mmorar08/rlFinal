# Cuaderno de laboratorio · Práctica 3 · Sesión 2 (almacén)

Grupo 2: Marcos Morán y Alejandro Camahort. Recoge lo hecho del 20/11 al 04/12/2026, a partir de `REGISTRO.md`,
los logs de entrenamiento, los comentarios de `recompensa.py` y las evaluaciones. Cifras de «100 pos.»: evaluación de
`main.py` (100 posiciones, semilla 2627). Cifras de «1000 pos.»: `presentacion/datos.py` (semilla 777).

## 1. Análisis del entorno (antes de entrenar)

- Acciones 0–3 movimiento de 0,25 m, 4 coger, 5 soltar (no existe en el entorno 1). Se coge a ≤ 0,8 m del centro
  del agente, desde cualquier lado de la estantería. Soltar fuera de la zona termina en fracaso.
- Observación de 11 valores sin normalizar; `collision` y `delivery` solo valen 1 al terminar, no sirven de entrada.
- Pasos óptimos (BFS sobre la rejilla de 0,25 m, 200 inicios, incluyen coger y soltar): media 12,7 / 37,8 / 34,2.
- Política aleatoria (3000 episodios, corte a 500 pasos): éxito ≈ 9 % en el entorno 1 y **0 entregas** en el 2
  y el 3. Conclusión: la dificultad principal es la exploración.

## 2. Diseño del estado: x(s) de 15 características (`caracteristicas.py`)

Posición normalizada (2), lleva objeto (1), vector al objetivo actual (2) y su distancia (1) — el objetivo es el
objeto más cercano o la zona, según la fase —, puede coger (1), está en la zona (1), 4 rayos de distancia libre
(recortados a 3 m) y distancia a cada objeto (3). Todo en [−1, 1].

- Vector **relativo al agente**: «ir hacia el objetivo» se representa igual aunque el objeto cambie de sitio
  (entorno 3).
- Rayos: el fallo de la sesión 1 eran los tiles que cruzaban las estanterías; los rayos dicen el espacio libre.
- «Puede coger» hace explícito el umbral de 0,8 m.
- No se usa la imagen (lo prohíbe el enunciado).

## 3. Algoritmo: DQN propio (`dqn.py`, `entrenamiento.py`)

Red 15 → 128 → 128 → |A| (ReLU), Adam 5·10⁻⁴, minibatch 64, pérdida de Huber, recorte del gradiente a 10,
replay de 100 000, red objetivo copiada cada 1000 pasos, Double DQN, γ = 0,99, ε lineal de 1 a 0,05 en el 50 %
de los pasos, empieza a aprender a los 1000 pasos. Validación greedy en 100 posiciones (semilla 2628) cada
5000 / 20 000 / 25 000 pasos. Un solo agente por entorno.

## 4. Diseño de la recompensa (`recompensa.py`)

- ±10 al terminar (coger en el 1, entregar en el 2 y el 3; choque o soltar fuera: −10).
- −0,1 por paso y −0,1 extra por coger o soltar sin efecto. +1 al coger en el 2 y el 3 (una vez por episodio).
- Shaping por potencial F = γ_s·Φ(s′) − Φ(s), Φ = −distancia restante, con γ_s = 1.

## 5. Experimentos (una fila por cambio, en orden)

| # | Entorno | Cambio | Resultado | Decisión |
|---|---|---|---|---|
| 1 | 1 | Shaping con γ_s = γ = 0,99 | 93 % a 15k pasos → **28 %** a 50k (72 % sin terminar). Cada paso sin avanzar daba +(1−γ)·d ≈ +0,05 a 5 m, más que el coste por paso: oscilaba lejos del objeto | se descarta |
| 2 | 1 | γ_s = 1 | Una ida y vuelta suma 0 de shaping | se queda |
| 3 | 1 | Coste por paso −0,01 | **53 %** greedy (94 % con ε = 0,05): los Q de las acciones casi empatados (≈ 0,1 sobre ≈ 11) → bucles | se descarta |
| 4 | 1 y 2 | Coste por paso −0,1 | Entorno 1: 53 % → 88 % | se queda |
| 5 | 1 y 2 | Quedarse con los pesos de la mejor validación | Entorno 1: 88 % → 99 %; entorno 2: 87 % → 99 % | se queda |
| 6 | 2 y 3 | Retornos de 3 pasos (n = 3) | La recompensa final se propaga antes | se queda |

Los logs y los pesos de los experimentos fallidos se guardan en el repositorio del grupo (`logs/fallidos/`, `agentes/fallidos/`); no se entregan.

## 6. Agentes finales (seed 0)

| Entorno | Pasos · episodios | Tiempo | Mejor validación | 100 pos. | 1000 pos. (éxito · choques · pasos / óptimo) |
|---|---|---|---|---|---|
| 1 | 60k · 2608 | 10 min | paso 60 000 (98 %) | 99 % | 97,8 % · 0 % · 13,0 / 12,2 |
| 2 | 300k · 7509 | 38 min | paso 200 000 (100 %) | 99 % | 99,1 % · 0 % · 38,0 / 37,3 |
| 3 | 500k · 13 498 | 56 min | paso 500 000 (99 %) | 97 % | 98,8 % · 0,1 % · 35,3 / 34,9 |

- Entornos 2 y 3: el primer éxito llega en los pasos 74 901 y 93 110 (exploración).
- Entorno 1: la validación cae al 13 % entre los 25 000 y 35 000 pasos y se recupera (inestabilidad de DQN).
- Los fallos son bucles de 2 pasos con la política greedy (junto al umbral de 0,8 m o donde dos caminos
  cuestan casi igual), no choques.
- `e3` evaluado en el entorno 2: 99,2 % de éxito y 0,5 % de choques (1000 pos.): generaliza a objetos fijos.
- Reevaluado en el Mac de Marcos (2026-11-27): mismas cifras que en el ordenador de Alejandro.

## 7. Entrega

Pesos en `.npz` (`G2_entornoN.npz`, una matriz por capa de la red): en el repo, en `agentes/`; en el zip de
entrega, en `pesos/`. Desde `codigo/` se cargan con `python main.py --entorno N --carga ../pesos/G2_entornoN.npz`;
dan los mismos Q que los `.pt` (diferencia 0).

## 8. Pendiente / mejoras

Repetir con 3 semillas (ahora solo seed 0); replay con prioridad, Dueling DQN y una regla anti-bucle en evaluación.
