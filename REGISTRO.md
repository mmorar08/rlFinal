# Registro de cambios y decisiones

Qué cambiamos para mejorar el entrenamiento, por qué y si funcionó. Lo actualizan los agentes
(y nosotros) **en el mismo commit que el cambio**, también cuando sale mal.

- Una fila por cambio, siempre al final; no se edita ni se borra ninguna. Si algo se revierte, fila nueva.
- Un solo cambio por fila: si se mueven dos cosas a la vez no se sabe cuál ha sido.
- «Antes → después» sale de `evaluar.py` (media de las semillas). Si no hay número, se pone «—».
- Decisión: `se queda`, `se descarta`, `pendiente` o `acordar` (falta el visto bueno del otro).
- El detalle largo va en `cuaderno/` y aquí solo se enlaza.

| Fecha | Quién | Entorno | Qué cambia | Por qué | Antes → después | Decisión | Detalle |
|---|---|---|---|---|---|---|---|
| 2026-11-25 | Marcos | todos | Una sola rama `main`, reparto por tareas y ficheros | Un único código a la vez y a distancia | — | acordar | `AGENTS.md` |
| 2026-11-25 | Marcos | todos | Evaluación común: 1000 episodios, semilla 777, greedy, corte a 500 pasos | Cifras comparables; con la 777 no se entrena | Aleatoria: 9,9 % / 0 % / 0 % de éxito | acordar | `evaluar.py` |
| 2026-11-25 | Marcos | todos | Versiones fijadas con uv: Python 3.12, torch 2.2.2, numpy < 2, SB3 2.4.1 | Mac Intel; mismas versiones para los dos | — | acordar | `pyproject.toml` |
