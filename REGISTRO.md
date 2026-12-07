# Registro de cambios y decisiones

Qué cambiamos para mejorar el entrenamiento, por qué y si funcionó. Lo actualizan los agentes
(y nosotros) **en el mismo commit que el cambio**, también cuando sale mal.

- Una fila por cambio, siempre al final; no se edita ni se borra ninguna. Si algo se revierte, fila nueva.
- Un solo cambio por fila: si se mueven dos cosas a la vez no se sabe cuál ha sido.
- «Antes → después» sale de la evaluación de `main.py` (media de las semillas). Si no hay número, se pone «—».
- Decisión: `se queda`, `se descarta`, `pendiente` o `acordar` (falta el visto bueno del otro).
- El detalle largo va en `cuaderno/` y aquí solo se enlaza.

| Fecha | Quién | Entorno | Qué cambia | Por qué | Antes → después | Decisión | Detalle |
|---|---|---|---|---|---|---|---|
| 2026-11-25 | Marcos | todos | Una sola rama `main`, reparto por tareas y ficheros | Un único código a la vez y a distancia | — | acordar | `AGENTS.md` |
| 2026-11-25 | Marcos | todos | Evaluación común: 1000 episodios, semilla 777, greedy, corte a 500 pasos | Cifras comparables; con la 777 no se entrena | Aleatoria: 9,9 % / 0 % / 0 % de éxito | se descarta | Sustituida por `evaluacion.py` (fila del 27/11) |
| 2026-11-25 | Marcos | todos | Versiones fijadas con uv: Python 3.12, torch 2.2.2, numpy < 2, SB3 2.4.1 | Mac Intel; mismas versiones para los dos | — | acordar | `pyproject.toml` |
| 2026-11-26 | Alejandro | todos | Estado x(s) de 15 características (`caracteristicas.py`) | El objetivo relativo al agente permite generalizar en el entorno 3 | — | se queda | `caracteristicas.py` |
| 2026-11-26 | Alejandro | todos | DQN propio: Double DQN, Huber, replay 100k, red objetivo cada 1000, red 128-128, Adam 5e-4 | Aproximación no lineal con lo visto en clase | — | se queda | `dqn.py` |
| 2026-11-26 | Alejandro | 1 | Shaping con γ_shaping = γ = 0,99, Φ = −distancia | Acelerar el aprendizaje | 93 % a 15k pasos → 28 % a 50k (72 % sin terminar): oscilaba lejos del objeto | se descarta | `logs/fallidos/e1_50k_seed0_shaping_gamma.txt` |
| 2026-11-26 | Alejandro | 1 | γ_shaping = 1 | Una ida y vuelta suma 0 de shaping: no se cobra dando vueltas | — | se queda | `recompensa.py` |
| 2026-11-26 | Alejandro | 1 | Coste por paso −0,01 | — | 53 % greedy (94 % con ε = 0,05): Q casi empatados, bucles | se descarta | `logs/fallidos/e1_50k_seed0_paso001.txt` |
| 2026-11-26 | Alejandro | 1 y 2 | Coste por paso −0,1 | Separa más los Q de las acciones | e1 53 % → 88 % | se queda | `recompensa.py` |
| 2026-11-26 | Alejandro | 1 y 2 | Quedarse con los pesos de la mejor validación, no con los últimos | DQN oscila entre validaciones | e1 88 % → 99 %; e2 87 % → 99 % | se queda | `entrenamiento.py`, `logs/fallidos/*sin_mejor*` |
| 2026-11-26 | Alejandro | 2 y 3 | Retornos de 3 pasos (n = 3) | Propaga antes la recompensa final (forma hacia delante de las trazas) | — | se queda | `logs/e2_300k_n3_seed0.txt` |
| 2026-11-26 | Alejandro | 1, 2, 3 | Agentes actuales: e1 60k, e2 300k, e3 500k pasos (seed 0) | — | Éxito 99 % / 99 % / 97 % (100 pos.) | se queda | `agentes/README.md` |
| 2026-11-27 | Marcos | todos | Integrar el código de Alejandro en el repo; su evaluación sustituye a la mía | Un solo código. Reevaluado en el Mac de Marcos: mismas cifras | 1000 pos. (s. 777): 97,8 % / 99,1 % / 98,8 % | se queda | `agentes/README.md` |
| 2026-11-27 | Marcos | todos | SB3 queda instalado pero sin usar | El DQN propio ya funciona | — | acordar | `pyproject.toml` |
| 2026-12-02 | Marcos | 2 | Evaluar `e3.pt` (entrenado con objetos aleatorios) en el entorno 2 | Ver si generaliza a objetos fijos | 99,2 % éxito, 0,5 % choques (1000 pos., s. 777); `e2.pt`: 99,1 % | pendiente | `presentacion/preguntas.md` |
| 2026-12-07 | Marcos | todos | Pesos de la entrega en `.npz` (`agentes/G2_entornoN.npz`) y `AgenteDQN.carga` acepta `.npz` | La entrega pide 3 `.npz` | Mismos Q que los `.pt` (dif. 0); 100 pos.: 99 % / 99 % / 97 % | se queda | `dqn.py`, `cuaderno/cuaderno_sesion2.md` |
