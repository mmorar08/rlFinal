# Práctica 3 · Sesión 1 — Navegación con tile coding

Plan de trabajo. Modo: el código lo escribe el alumno; Claude explica la teoría,
revisa y propone experimentos. Solo se toca lo que está entre
`START CODE HERE` y `END CODE HERE`.

## Resumen del enunciado

- **Entorno**: recinto 10×10 m, 3 obstáculos verticales (0,2×5 m), zona objetivo
  (2,5, 8)–(3,5, 10). Agente circular r = 0,2 m, paso 0,25 m, 4 acciones
  (0 arriba, 1 abajo, 2 izquierda, 3 derecha). Termina al llegar o chocar;
  se trunca a 2000 pasos.
- **Agente**: `q̂(s,a,w) = w_aᵀ x(s)`, `x(s)` binario de tile coding
  (`num_tilings` unos). Desplazamiento asimétrico (1, 3).
- **Algoritmos**: semi-gradient SARSA y semi-gradient Q-learning, ε-greedy.
- **Evaluación**: política greedy (ε = 0), 1000 posiciones ocultas, máx. 200 pasos.
- **Leaderboard**: (1) nº de llegadas; (2) pasos extra frente al camino más
  corto (solo si llega ≥ 500/1000). Máximo 2000 episodios. Debe ser
  reproducible con la semilla → **usar siempre `rng`, nunca `np.random`**.
- **Entrega**: `G?_sarsa.npz`, `G?_q_learning.npz`, `agente.py`,
  `recompensa.py`, `sarsa.py`, `q_learning.py`.

## Huecos a rellenar (7)

| Fichero          | Función                 | Qué hace                                        |
|------------------|-------------------------|-------------------------------------------------|
| `agente.py`      | `valores_q`             | q̂ de las 4 acciones a partir de tiles activos   |
| `agente.py`      | `epsilon_greedy`        | elección ε-greedy, empates al azar con `rng`    |
| `recompensa.py`  | `recompensa`            | diseño de la recompensa                          |
| `sarsa.py`       | `epsilon_sarsa`         | programa de ε por episodio                       |
| `sarsa.py`       | `episodio_sarsa`        | un episodio de semi-gradient SARSA               |
| `q_learning.py`  | `epsilon_q_learning`    | programa de ε por episodio                       |
| `q_learning.py`  | `episodio_q_learning`   | un episodio de semi-gradient Q-learning          |

## Fases

### Fase 0 · Trabajo previo (teoría + `influencia.py`)  — hecho
- [x] Figuras en `Imagenes/` (base, n4, n20, nt2, nt16, unif, t1, pared).
- [x] S&B §9.5.4 (tile coding) y §10.1 (pseudocódigo p. 244) leídos.
- [x] Tabla y conclusiones en el cuaderno. Analizado: tamaño de tile vs nº de tilings, uniforme vs
      asimétrico, influencia que cruza obstáculos (`pared.png`),
      especificidad vs generalización. Por qué α suele escalarse como
      `α = α₀ / num_tilings`.

### Fase 1 · El agente lineal (`agente.py`)
- [x] Teoría: aproximación lineal, gradiente `∇q̂ = x(s)`, por qué no hace
      falta construir `x(s)` entero (es binario y disperso).
- [x] `valores_q`: `w[:, activos].sum(axis=1)`.
- [x] `epsilon_greedy` (exploración + desempate aleatorio con `rng`).
- [x] Prueba rápida a mano: OK.

### Fase 2 · La recompensa (`recompensa.py`) — hecho (revisión pendiente)
- [x] Teoría: hipótesis de la recompensa, retorno descontado, el problema de
      que chocar pronto pueda "salir rentable" (−5 por choque → suicidio).
- [x] Diseño: choque −100, objetivo 0, paso −1. Justificado en el cuaderno.
- [ ] **Revisar al final**: valor del choque (−50/−200), *shaping* por
      potencial (ideas en el cuaderno, sección 2).

### Fase 3 · Semi-gradient SARSA (`sarsa.py`) — hecho
- [x] Teoría: error TD, signo de δ, terminal vs truncado.
- [x] `episodio_sarsa` (bloques 1–5, recalculando q̂(S,A) antes de actualizar).
- [x] `epsilon_sarsa`: lineal 0,3 → 0 en el 80 % (GLIE). Comparado con fijo y
      exponencial.
- [x] Entrenamiento: 75 % en validación (exp. 1).

### Fase 4 · Semi-gradient Q-learning (`q_learning.py`) — hecho
- [x] Teoría: off-policy, target con `max`, tríada mortal, sesgo de maximización.
- [x] `episodio_q_learning` (acción elegida al principio de cada paso).
- [x] `epsilon_q_learning`: igual que SARSA (comparación en igualdad).
- [x] Entrenamiento: 62 % en validación (exp. 2). Comparación en el cuaderno, sección 5.

### Fase 5 · Experimentos y análisis  ⬅ SIGUIENTE
Método acordado: antes de cada barrido, el grupo **predice** el resultado con
la teoría; después se compara. Cada config. × 3 semillas (~15 s por entrenamiento).
- [x] **α**: hecho (2026-11-17). Mejor α = 0,1 (α₀ = 0,8): SARSA 997/1000,
      Q-learning 962/1000. Con α₀ ≥ 1,6 diverge. Cuaderno, "Barrido 1".
- [x] **Tiles + α extremos**: hecho (2026-11-17, "Barrido 2"). Mejor SARSA
      8×8×16 α₀ 0,8 (1000/1000); mejor Q-learning 8×8×8 o 6×6×8 (~993).
      α₀ = 1 rompe Q-learning.
- [ ] **ε** con lo mejor de lo anterior; para Q-learning probar ε con mínimo > 0.
- [ ] **q0** (inicialización optimista).
- [ ] Comparación final SARSA vs Q-learning con varias semillas.
- [ ] Problema principal a resolver: bucles ("sin llegar") en la zona lejana
      (abajo y franja derecha), donde el valor aún no ha convergido.

### Fase 6 · Leaderboard y entrega
- [ ] Optimizar cada agente por separado (decisión del grupo).
- [ ] Cerrar el código **antes** del entrenamiento final (reproducibilidad).
- [ ] `python main.py --algoritmo ambos --alpha … --guarda G2 --grupo G2`
- [ ] `python evalua_agente.py G2_sarsa.npz` y `G2_q_learning.npz`
      (también con `--n 1000 --seed X` para no sobreajustar a validación).
- [ ] Entregar: 2 `.npz` + `agente.py`, `recompensa.py`, `sarsa.py`, `q_learning.py`.

## ▶ Dónde lo dejamos (sesión 2026-11-12)

- **Los 7 huecos están escritos y funcionan.** Fases 0–4 hechas.
- Resultados base (10×10, 8 tilings, α = 0,0125, ε lineal 0,3→0, seed 0):
  SARSA 75 %, Q-learning 62 % en validación. Una sola semilla: no concluyente.
- Ambos fallan por **bucles** en la zona lejana al objetivo, no por choques.
- **Próxima sesión**: fase 5, empezando por el barrido de α. Volver a plantear
  la pregunta de predicción antes de lanzar.
- Figuras en `claude/figuras/`; resultados y análisis en `cuaderno_laboratorio.md`.
- Estilo: explicaciones muy sencillas, con analogías y tablas. El alumno suele
  pedir el código directamente y lo pega él. **Revisar siempre su código
  ejecutándolo** (suele tener erratas y olvidar guardar con Ctrl + S).

## Datos del grupo
- **Grupo 2 (G2)**: Alejandro y Marcos.
- Teoría (S&B §9.5.4 y §10.1) ya leída: no repetir lo básico, resolver dudas.
- Guardado: `python main.py --algoritmo ambos --alpha … --guarda G2 --grupo G2`
