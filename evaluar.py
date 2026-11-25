"""Evaluación común del grupo: mismas posiciones iniciales y métricas para todos.

Una política es una función ``politica(obs) -> accion`` que recibe la observación
original de 11 componentes. Con un modelo de stable-baselines3 entrenado sobre
características propias:

    politica = lambda obs: int(modelo.predict(caracteristicas(obs), deterministic=True)[0])
    print(evalua(politica, entorno=1, recompensa=recompensa_1))

``python evaluar.py`` evalúa la política aleatoria en los tres entornos (referencia).
"""

import numpy as np

from env import ENTORNOS, WarehouseEnv

EPISODIOS = 1000
SEMILLA = 777  # solo para evaluar: no se usa para entrenar
MAX_PASOS = 500  # corta los bucles; el camino óptimo más largo ronda los 60 pasos


def evalua(politica, entorno, recompensa, episodios=EPISODIOS, semilla=SEMILLA):
    """Devuelve las métricas de ``politica`` en ``episodios`` episodios."""
    env = WarehouseEnv(
        **ENTORNOS[entorno], recompensa=recompensa, max_steps=MAX_PASOS
    )
    env.reset(seed=semilla)
    finales, retornos, pasos = [], [], []
    for _ in range(episodios):
        obs, _ = env.reset()
        retorno, fin = 0.0, False
        while not fin:
            obs, r, terminado, truncado, info = env.step(politica(obs))
            retorno += r
            fin = terminado or truncado
        finales.append(info["evento"] if terminado else "truncado")
        retornos.append(retorno)
        pasos.append(env.steps)

    finales, pasos = np.array(finales), np.array(pasos)
    exito = finales == ("entrega" if env.drop else "recogida")
    return {
        "exito_%": 100 * exito.mean(),
        "choque_%": 100 * (finales == "choque").mean(),
        "entrega_fallida_%": 100 * (finales == "entrega_fallida").mean(),
        "truncado_%": 100 * (finales == "truncado").mean(),
        "pasos_medios": pasos.mean(),
        "pasos_medios_exito": pasos[exito].mean() if exito.any() else float("nan"),
        "retorno_medio": float(np.mean(retornos)),
    }


if __name__ == "__main__":
    for n, config in ENTORNOS.items():
        rng = np.random.default_rng(0)
        acciones = 6 if config["drop"] else 5
        metricas = evalua(lambda _: rng.integers(acciones), n, lambda *_: 0.0)
        print(f"Entorno {n} (aleatoria):", {k: round(float(v), 2) for k, v in metricas.items()})
