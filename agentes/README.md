# Agentes

`eN.pt` es el agente actual del entorno N (`AgenteDQN.carga`). `previos/`: los sustituidos. `fallidos/`: los
experimentos que no funcionaron (su log, en `logs/fallidos/`).

La tabla es el mejor resultado actual. Se cambia solo si mejora con varias semillas.
Evaluación greedy, máx. 500 pasos. «Óptimo» = media de pasos mínimos por BFS (muestra de 200 inicios).

| Entorno | Agente | Entrenamiento | Éxito 100 pos. (s. 2627) | Éxito 1000 pos. (s. 777) | Choques | Pasos medios (éxito) | Óptimo |
|---|---|---|---|---|---|---|---|
| 1 | `e1.pt` | 60k pasos, n = 1, seed 0 | 99 % | 97,8 % | 0 % | 13,0 | 12,7 |
| 2 | `e2.pt` | 300k pasos, n = 3, seed 0 | 99 % | 99,1 % | 0 % | 38,0 | 37,8 |
| 3 | `e3.pt` | 500k pasos, n = 3, seed 0 | 97 % | 98,8 % | 0,1 % | 35,3 | 34,2 |

Los fallos son casi todos «sin terminar» (bucles con la política greedy), como en la sesión 1.
