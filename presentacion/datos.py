"""Calcula los datos de la presentación: evaluación en 1000 posiciones (semilla 777)
con trayectorias y camino óptimo (BFS) de cada episodio. Guarda presentacion/datos.npz.

    uv run python presentacion/datos.py
"""

import sys
from collections import deque
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from caracteristicas import caracteristicas  # noqa: E402
from dqn import AgenteDQN  # noqa: E402
from env import AGENT_STEP, ENTORNOS, WarehouseEnv, can_pick, in_delivery, is_collision  # noqa: E402
from evaluacion import posiciones_aleatorias  # noqa: E402

N, SEMILLA, MAX_PASOS = 1000, 777, 500


def optimo(inicio, objetos, drop):
    """Pasos mínimos (acciones coger/soltar incluidas) en la rejilla de 0,25 m."""
    x0, y0 = inicio
    cola, dist = deque([(0, 0, 0)]), {(0, 0, 0): 0}
    while cola:
        i, j, lleva = c = cola.popleft()
        x, y = x0 + AGENT_STEP * i, y0 + AGENT_STEP * j
        puede = any(can_pick((x, y), o) for o in objetos)
        if not drop and puede:
            return dist[c] + 1
        if drop and lleva and in_delivery(x, y):
            return dist[c] + 1
        sig = [(i, j + 1, lleva), (i, j - 1, lleva), (i - 1, j, lleva), (i + 1, j, lleva)]
        if drop and not lleva and puede:
            sig.append((i, j, 1))
        for n in sig:
            if n not in dist and not is_collision(x0 + AGENT_STEP * n[0], y0 + AGENT_STEP * n[1]):
                dist[n] = dist[c] + 1
                cola.append(n)
    return -1


def main():
    salida = {}
    posiciones = posiciones_aleatorias(N, seed=SEMILLA)
    for e in (1, 2, 3):
        agente = AgenteDQN.carga(RAIZ / f"agentes/e{e}.pt")
        env = WarehouseEnv(**ENTORNOS[e], recompensa=lambda *_: 0.0, max_steps=MAX_PASOS)
        env.reset(seed=SEMILLA)
        finales, pasos, optimos, trayectorias, objetos = [], [], [], [], []
        for p in posiciones:
            obs, _ = env.reset(options={"posicion": p})
            objetos.append(np.array(env.objects))
            optimos.append(optimo(env.agent_pos, list(env.objects), env.drop))
            tray = [(obs[0], obs[1], obs[8])]
            while True:
                obs, _, term, trunc, info = env.step(agente.accion_greedy(caracteristicas(obs)))
                tray.append((obs[0], obs[1], obs[8]))
                if term or trunc:
                    break
            ev = info["evento"]
            finales.append("exito" if ev in ("recogida", "entrega") else ev if term else "sin_terminar")
            pasos.append(env.steps)
            trayectorias.append(np.array(tray, dtype=np.float32))
        finales, pasos, optimos = np.array(finales), np.array(pasos), np.array(optimos)
        ok = finales == "exito"
        extra = pasos[ok] - optimos[ok]
        print(f"Entorno {e}: éxito {ok.mean():.1%}, choque {(finales == 'choque').mean():.1%}, "
              f"sin terminar {(finales == 'sin_terminar').mean():.1%}, pasos {pasos[ok].mean():.2f}, "
              f"óptimo (mismos episodios) {optimos[ok].mean():.2f}, extra medio {extra.mean():.2f}, "
              f"óptimo exacto {np.mean(extra == 0):.0%}")
        salida[f"e{e}_finales"] = finales
        salida[f"e{e}_pasos"] = pasos
        salida[f"e{e}_optimos"] = optimos
        salida[f"e{e}_objetos"] = np.array(objetos)
        salida[f"e{e}_tray"] = np.array(trayectorias, dtype=object)
    np.savez(Path(__file__).with_name("datos.npz"), posiciones=posiciones, **salida)


if __name__ == "__main__":
    main()
