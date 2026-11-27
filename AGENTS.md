# AGENTS.md · Proyecto final RL · almacén · Grupo 2 (Alejandro y Marcos)

Instrucciones para cualquier agente que abra este repo. Alejandro y Marcos trabajan a la vez y a distancia, cada uno
con el suyo, sobre **el mismo código**. Quién es el usuario: `git config user.name`; si no está claro, pregunta.

## Comandos
```bash
uv sync                        # instalar lo de uv.lock
uv run python env.py           # el entorno funciona
uv run python main.py --entorno N --pasos P --guarda agentes/eN.pt   # entrenar
uv run python main.py --entorno N --carga agentes/eN.pt              # solo evaluar
uv run python grabar_videos.py --entorno N --carga agentes/eN.pt     # GIF
```
`main.py` guarda en `resultados/eN/` las curvas, `evaluacion.json` y el historial. Guarda el log con
`... | tee logs/eN_<pasos>_seed<S>.txt`. Un modelo que se sustituye pasa a `agentes/previos/`, y uno que no
funcionó, a `agentes/fallidos/` con su log en `logs/fallidos/`.

## El código (de Alejandro, 2026-11-26)
- `caracteristicas.py`: x(s) de 15 valores en [-1, 1]: posición, lleva objeto, vector y distancia al objetivo actual
  (objeto más cercano o zona), puede coger, en zona, 4 rayos de distancia libre y distancia a cada objeto.
- `recompensa.py`: ±10 en terminales, −0,1 por paso y por acción sin efecto, +1 al coger (2 y 3) y shaping por
  potencial con γ_shaping = 1 (Φ = −distancia restante). Los comentarios explican los intentos fallidos.
- `dqn.py`: DQN escrito a mano en torch (Double DQN, n pasos, Huber, replay, red objetivo). No usa SB3.
- `entrenamiento.py`: se queda con los pesos de la mejor validación (100 posiciones, semilla 2628).
- `evaluacion.py`: evaluación greedy desde posiciones fijas; `main.py` evalúa 100 posiciones con semilla 2627.

## Versiones (no subirlas)
- Marcos tiene un **Mac Intel (x86_64), sin GPU y con 8 GB**. Python 3.12, **torch 2.2.2**, **numpy < 2**, SB3 2.4.1,
  gymnasium 1.0.0. Son las mismas para los dos. No uses API posteriores a esas versiones.
- Nunca `pip install`: dependencia nueva = `uv add`, con `pyproject.toml` y `uv.lock` en el commit, y acordada entre
  los dos. Si `uv` dice que no hay versión para Mac Intel, se busca otra solución; no se quita `required-environments`.
- Un conflicto en `uv.lock` se resuelve con `uv lock`, nunca a mano.
- Código para CPU (`device="cpu"`), rutas con `pathlib` (Mac y Windows), `MPLBACKEND=Agg` si no hay pantalla.
  Antes de un entrenamiento largo, prueba corta y tiempo estimado.

## Forma de trabajo
**Al empezar**
1. `git status`; si hay cambios sin commit, avisa. Después `git pull --rebase`.
2. Lee `TAREAS.md`, las últimas filas de `REGISTRO.md` y `git log --oneline -15`.
3. Resume en 3–5 líneas qué ha hecho el compañero y qué está cogido. Pregunta qué tarea se coge, apúntala en
   `TAREAS.md` con sus ficheros y súbela antes de programar.

**Mientras**
- Solo `main`, siempre funcionando. Nada de versiones paralelas (`agente_v2.py`, `train_marcos.py`): se mejora el
  fichero que hay. No toques ficheros de una tarea en curso del otro.
- Di qué supones y cómo se comprobará que está hecho. Código mínimo y cambios solo de lo pedido.
- Las filas de `REGISTRO.md` se respetan: si quieres cambiar algo acordado, dilo antes. El MDP y el algoritmo se
  cambian entre los dos.
- Modo tutor: ellos diseñan y defienden con preguntas individuales. Explica el porqué, da pistas antes que soluciones
  en estado, recompensa y algoritmo, y revisa ejecutando. Código completo si lo piden, explicado.

**Para mejorar el entrenamiento**
1. Hipótesis apoyada en la teoría, antes de lanzar.
2. Un solo cambio cada vez, al menos 3 semillas para concluir.
3. Medir con la evaluación de `main.py` y mirar cómo falla (choque, soltar fuera, bucle), no solo el éxito.
4. Fichero en `cuaderno/` (plantilla en su README) y **fila en `REGISTRO.md`**, también si no funcionó.
5. Si mejora lo mejor que hay: el anterior a `agentes/previos/`, el nuevo a `agentes/eN.pt` y actualizar la tabla de
   `agentes/README.md`.

**Al acabar**
1. Comprueba que funciona, actualiza `TAREAS.md` y `REGISTRO.md`, y haz commit pequeño en español (qué y por qué).
2. `git pull --rebase`, comprobar otra vez y **pedir permiso** para `git push`. Nunca `--force`.
3. Si hay conflicto de código, para y enséñaselo al usuario. Nunca borres ficheros del otro.

## Lo que exige el enunciado (`docs/`)
- Resolver **en orden 1 → 2 → 3**, entrenando y evaluando cada uno. El algoritmo puede ser el mismo.
- **Prohibido:** dos agentes (dos juegos de pesos) en un mismo entorno, p. ej. uno para ir al objeto y otro para
  entregar; y usar la **imagen** como entrada.
- Estado: hace falta ingeniería de características; solo tile coding no basta.
- Se recomienda aproximación no lineal. Vale SB3. Se valora lo visto en clase (replay, trazas de elegibilidad…).
  Policy gradient no es obligatorio.
- Recompensa propia, probablemente distinta por entorno (`WarehouseEnv(**ENTORNOS[2], recompensa=recompensa_2)`).
- `env.py` **no se modifica**.
- Objetivo: coger (1) o entregar (2 y 3) en el **menor número de pasos**, sin chocar.
- Presentación: última sesión de laboratorio, máx. 8 min estrictos + preguntas individuales. Introducción breve,
  sesión 1 (opcional), metodología, MDP e hiperparámetros, entrenamiento (curvas), evaluación (métricas y **vídeos**),
  conclusiones. Métricas: retorno medio, pasos medios, % éxito, % choques.
- El cuaderno de las dos sesiones se entrega ese día.

## Detalles del entorno (comprobados ejecutando, 2026-11-25)
- Acciones 0 arriba, 1 abajo, 2 izquierda, 3 derecha, 4 coger, 5 soltar (el 5 no existe en el entorno 1). Paso 0,25 m.
- Observación de 11: agente (0–1), objetos (2–7), `agent_has_object` (8), `collision` (9), `delivery` (10).
  9 y 10 solo valen 1 al terminar: no aportan como entrada. No hay normalización.
- Al chocar el agente se queda donde estaba: `nueva_obs[0:2] == obs[0:2]`. Usar `evento`.
- Se coge a ≤ 0,8 m del **centro** del agente, desde cualquiera de los dos lados de la estantería.
- El objeto cogido pasa a tener la posición del agente; los otros dos no cambian. Coger con uno encima: `sin_efecto`.
- Soltar fuera de la zona **termina** en fracaso. Coger o soltar en falso gasta un paso: posible bucle infinito.
- Entorno 3: objeto a 1/4 o 3/4 del ancho de la estantería, y en [1,5, 5,5].
- `max_steps` es argumento del constructor (20 000 por defecto): se puede bajar sin tocar `env.py`.
  Truncado ≠ terminal (bootstrap).
- Semilla solo en el primer `reset(seed=…)`.
- Pasos óptimos (BFS, 200 inicios, incluyen coger/soltar): entorno 1 media 12,7 (máx. 31); entorno 2 media 37,8
  (máx. 55); entorno 3 media 34,2 (máx. 60).
- Política aleatoria, 3000 episodios con corte a 500 pasos: éxito ≈ 9 % en el 1 y **0 entregas** en el 2 y el 3
  (termina chocando o soltando fuera). La exploración es la dificultad principal.

## Lecciones de la sesión 1 (`sesion1/claude/cuaderno_laboratorio.md`)
- Choque −100, paso −1: con penalización pequeña el agente aprende a estrellarse si está lejos.
- Los fallos eran bucles en la zona lejana, no choques. La influencia de los tiles cruza las paredes.
- Validar con 1000 posiciones y varias semillas, no con una.

## Datos que faltan
Fecha de la presentación.
