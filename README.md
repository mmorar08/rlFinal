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

Debe acabar en «El entorno funciona.». `uv run python evaluar.py` da la referencia de la política aleatoria.

## Qué hay

| Ruta | Qué es |
|---|---|
| `AGENTS.md` | Forma de trabajo, reglas y datos del entorno: lo leen los agentes y nosotros (`CLAUDE.md` solo lo carga) |
| `TAREAS.md` | Quién hace qué ahora mismo |
| `REGISTRO.md` | Cambios y decisiones para mejorar el entrenamiento |
| `cuaderno/` | Cuaderno de laboratorio: un fichero por experimento |
| `modelos/` | Modelos finales y tabla con el mejor resultado |
| `env.py` | Entorno del profesor. **No se modifica** |
| `recompensa.py` | Plantilla de la recompensa |
| `evaluar.py` | Evaluación común |
| `docs/` | Enunciados y guía del proyecto |
| `sesion1/` | Código, cuaderno, figuras y pesos de la sesión 1 |
