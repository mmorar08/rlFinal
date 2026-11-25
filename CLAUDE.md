# Proyecto final RL · almacén · Grupo 2 (Alejandro y Marcos)

Repo compartido: lo leen el Claude de Alejandro y el de Marcos. Los dos trabajan sobre **el mismo código**.

## Al empezar cada sesión
1. `git pull --rebase` (si hay cambios sin commit, avisa antes).
2. Lee `TAREAS.md`, `DECISIONES.md`, `git log --oneline -15` y los últimos ficheros de `cuaderno/`.
3. Resume en 3–5 líneas qué ha hecho el compañero y qué está cogido. Pregunta qué tarea se coge.

## Reglas de trabajo
- Solo `main`. No crees versiones paralelas (`agente_v2.py`, `train_marcos.py`): se mejora el fichero que hay.
- No toques ficheros de una tarea en curso del otro. Si hace falta, dilo.
- No contradigas `DECISIONES.md` sin avisar; si se cambia algo, se añade una línea.
- Commit pequeño por cada cambio que funcione, en español. Pide permiso antes de `git push`; nunca `--force`.
- Nunca borres ficheros del otro.
- Todo experimento, también el fallido, va a `cuaderno/` (plantilla en su README), con el commit y la semilla.
- Las cifras que se comparan salen de `evaluar.py`. Varias semillas antes de concluir.
- Modo tutor: son ellos quienes diseñan y defienden con preguntas individuales. Explica el porqué, da pistas antes que
  soluciones en el estado, la recompensa y el algoritmo, y revisa ejecutando. Código completo si lo piden, explicado.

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

## Entorno Python
`requirements.txt` con versiones fijas (Marcos: Mac Intel, sin CUDA, 8 GB). `MPLBACKEND=Agg` si no hay pantalla.
Datos que faltan: fecha de la presentación; dónde está lo que Alejandro ya tiene hecho.
