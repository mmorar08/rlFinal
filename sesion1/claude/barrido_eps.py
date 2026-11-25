"""Barrido de programas de epsilon sin tocar el código de la práctica.

Uso: python barrido_eps.py <carpeta_codigo>
Llama a entrenamiento.entrena con el episodio de sarsa.py / q_learning.py del
grupo y cambia solo el programa de epsilon. Evalúa en 1000 posiciones (seed 777)
y calcula pasos extra frente al camino más corto (BFS en la rejilla de 0,25 m).
"""
import sys
from collections import deque
from multiprocessing import Pool

import numpy as np

CODIGO = sys.argv[1]
sys.path.insert(0, CODIGO)

from env import NavigationEnv, MOVES, is_collision, in_target  # noqa: E402
from representacion import TileCoder  # noqa: E402
from agente import AgenteLineal  # noqa: E402
from entrenamiento import entrena  # noqa: E402
from evaluacion import evalua, posiciones_aleatorias  # noqa: E402
from sarsa import episodio_sarsa  # noqa: E402
from q_learning import episodio_q_learning  # noqa: E402


def lineal(e0, emin, frac):
    return lambda k, n: max(emin, e0 * (1 - k / (frac * n)))


PROGRAMAS = {
    "base 0,3→0 (80%)": lineal(0.3, 0.0, 0.8),
    "0,3→0,05 (80%)": lineal(0.3, 0.05, 0.8),
    "0,3→0,1 (80%)": lineal(0.3, 0.1, 0.8),
    "fijo 0,1": lambda k, n: 0.1,
    "0,5→0 (80%)": lineal(0.5, 0.0, 0.8),
    "0,3→0 (50%)": lineal(0.3, 0.0, 0.5),
    "0,3→0 (30%)": lineal(0.3, 0.0, 0.3),
    "0,3→0 (40%)": lineal(0.3, 0.0, 0.4),
    "0,3→0 (60%)": lineal(0.3, 0.0, 0.6),
    "0,1→0 (50%)": lineal(0.1, 0.0, 0.5),
}
CONFIG = {
    "q_learning": dict(ep=episodio_q_learning, n_tiles=(8, 8), tilings=8, alpha=0.1),
    "sarsa": dict(ep=episodio_sarsa, n_tiles=(8, 8), tilings=16, alpha=0.05),
}
POS = posiciones_aleatorias(1000, seed=777)


def camino_minimo(x, y):
    paso = {a: (int(round(dx / 0.25)), int(round(dy / 0.25))) for a, (dx, dy) in MOVES.items()}
    vistos, cola = {(0, 0)}, deque([((0, 0), 0)])
    while cola:
        (i, j), d = cola.popleft()
        for di, dj in paso.values():
            n = (i + di, j + dj)
            if n in vistos:
                continue
            px, py = x + 0.25 * n[0], y + 0.25 * n[1]
            if is_collision(px, py):
                continue
            if in_target(px, py):
                return d + 1
            vistos.add(n)
            cola.append((n, d + 1))
    return None


def corre(tarea):
    alg, nombre, seed = tarea
    c = CONFIG[alg]
    env = NavigationEnv()
    agente = AgenteLineal(TileCoder(n_tiles=c["n_tiles"], num_tilings=c["tilings"]), 4, 0.0)
    try:
        entrena(env, agente, c["ep"], PROGRAMAS[nombre], 2000, c["alpha"], 0.99, seed=seed)
    except FloatingPointError:
        return alg, nombre, seed, None
    r = evalua(agente, POS)
    return alg, nombre, seed, r


if __name__ == "__main__":
    minimos = np.array([camino_minimo(x, y) for x, y in POS])
    if len(sys.argv) > 2 and sys.argv[2] == "fraccion":
        tareas = [("q_learning", p, s) for p in PROGRAMAS for s in (0, 1, 2)
                  if p.startswith("0,3→0 (") or p.startswith("0,1→0") or p.startswith("base")]
    else:
        tareas = [(a, p, s) for a in CONFIG for p in list(PROGRAMAS)[:6] for s in (0, 1)
                  if a == "q_learning" or p != "fijo 0,1" and p != "0,3→0,1 (80%)"]
    with Pool() as pool:
        res = pool.map(corre, tareas)
    for alg, nombre, seed, r in res:
        if r is None:
            print(f"{alg:10s} | {nombre:18s} | s{seed} | DIVERGE")
            continue
        ok = r["final"] == "objetivo"
        extra = (r["pasos"][ok] - minimos[ok]).mean()
        ch = (r["final"] == "choque").sum()
        sl = (r["final"] == "sin llegar").sum()
        print(f"{alg:10s} | {nombre:18s} | s{seed} | llega {r['llegadas']:4d} | choque {ch:3d} | sin llegar {sl:3d} | extra {extra:.2f}")
