# RL · Proyecto final · Almacén (Grupo 2: Alejandro y Marcos)

Un agente por entorno, entrenado y evaluado en orden (1 → 2 → 3), sobre `WarehouseEnv`.

## Puesta en marcha (Mac y Windows)

Hace falta [uv](https://docs.astral.sh/uv/). Él instala Python 3.12 y las versiones exactas de `uv.lock`.

```bash
uv sync
```

```bash
uv run python env.py
```

Debe acabar en «El entorno funciona.». Entrenar y evaluar:

```bash
uv run python main.py --entorno 1 --pasos 60000 --guarda agentes/e1.pt
```

```bash
uv run python main.py --entorno 3 --carga agentes/e3.pt
```

## Qué hay

| Ruta | Qué es |
|---|---|
| `AGENTS.md` | Forma de trabajo, reglas y datos del entorno: lo leen los agentes y nosotros (`CLAUDE.md` solo lo carga) |
| `TAREAS.md` | Quién hace qué ahora mismo |
| `REGISTRO.md` | Cambios y decisiones para mejorar el entrenamiento |
| `cuaderno/` | Cuaderno de laboratorio: un fichero por experimento |
| `main.py` | Entrenar (`--guarda`) o evaluar (`--carga`) un agente en un entorno |
| `caracteristicas.py` | Estado x(s) que ve la red (15 características) |
| `recompensa.py` | `recompensa_1`, `recompensa_2`, `recompensa_3` |
| `dqn.py` | DQN propio (Double DQN, retornos de n pasos, replay, red objetivo) |
| `entrenamiento.py`, `evaluacion.py` | Bucle de entrenamiento y evaluación greedy |
| `grabar_videos.py` | GIF de episodios para la presentación |
| `agentes/` | Pesos (`eN.pt`) y tabla con el mejor resultado; `previos/` y `fallidos/` |
| `logs/`, `resultados/` | Salida de cada entrenamiento: log, curvas, métricas y vídeo |
| `env.py` | Entorno del profesor. **No se modifica** |
| `docs/` | Enunciados y guía del proyecto |
| `sesion1/` | Código, cuaderno, figuras y pesos de la sesión 1 |
