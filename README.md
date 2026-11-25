# RL · Proyecto final · Almacén (Grupo 2: Alejandro y Marcos)

Un agente por entorno, entrenado y evaluado en orden (1 → 2 → 3), sobre `WarehouseEnv`.

## Puesta en marcha

Python 3.10–3.12. Mac:

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

Windows:

```powershell
py -3.12 -m venv .venv; .venv\Scripts\pip install -r requirements.txt
```

Con el entorno activado, `python env.py` debe acabar en «El entorno funciona.» y
`python evaluar.py` muestra la referencia de la política aleatoria.

## Qué hay

| Ruta | Qué es |
|---|---|
| `docs/` | Enunciado de la sesión 2, guía del proyecto y enunciado de la sesión 1 |
| `env.py` | Entorno del profesor. **No se modifica** |
| `recompensa.py` | Plantilla de la recompensa (hueco `START CODE HERE … END CODE HERE`) |
| `evaluar.py` | Evaluación común: las cifras que se comparan salen de aquí |
| `cuaderno/` | Cuaderno de laboratorio: un fichero por experimento |
| `modelos/` | Modelos finales (los de prueba van en `runs/`, que no se sube) |
| `sesion1/` | Código, cuaderno, figuras y pesos entregados de la sesión 1 |
| `TAREAS.md` | Quién hace qué ahora mismo |
| `DECISIONES.md` | Lo acordado y por qué |
| `CLAUDE.md` | Reglas que leen el Claude de los dos |

## Cómo trabajamos los dos sobre lo mismo

1. **Una sola rama, `main`, siempre funcionando.** Nadie tiene «su versión» del código.
2. **Al empezar:** `git pull --rebase`, leer `TAREAS.md` y apuntarse una tarea. Subirlo
   enseguida (`git push`), para que el otro vea que está cogida.
3. **Cada tarea dice qué ficheros toca.** No se edita un fichero de una tarea ajena en curso.
4. **Commits pequeños.** Antes de subir: `git pull --rebase`, comprobar que funciona, `git push`.
5. **Al acabar:** experimento apuntado en `cuaderno/`, decisión en `DECISIONES.md`, tarea a «Hecho».
6. Las decisiones del MDP o del algoritmo se cambian entre los dos, no en solitario.
7. Si hay conflicto al hacer `pull`, se para y se habla: no se resuelve con `--force`.
