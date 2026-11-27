"""Evaluación de la política greedy (Proyecto final · RL IMAT).

Mismo esquema que la evaluación de la sesión 1: el agente parte de una lista
fija de posiciones, actúa con su política greedy (sin exploración) y se anota
cómo acaba cada episodio. En el entorno 3 los objetos también se sortean, pero
de forma reproducible: el entorno de evaluación se siembra una sola vez.

Métricas que pide la guía del proyecto: tasa de éxito, tasa de choques, pasos
medios y retorno medio (este último con la recompensa que se esté usando).
"""

from __future__ import annotations

import numpy as np

from caracteristicas import caracteristicas
from env import ENTORNOS, WarehouseEnv

MAX_PASOS_EVALUACION = 500
SEMILLA_VALIDACION = 2627

EXITO, CHOQUE, ENTREGA_FALLIDA, SIN_TERMINAR = (
    "exito", "choque", "entrega_fallida", "sin_terminar",
)


def _recompensa_nula(*_):
    return 0.0


def posiciones_aleatorias(n, seed=SEMILLA_VALIDACION) -> np.ndarray:
    """``n`` posiciones iniciales con la misma distribución que ``env.reset()``."""
    env = WarehouseEnv(recompensa=_recompensa_nula)
    env.reset(seed=seed)
    return np.array([env.reset()[0][:2] for _ in range(n)], dtype=float)


def evalua(agente, entorno, posiciones, funcion_caract=caracteristicas,
           recompensa=_recompensa_nula, max_pasos=MAX_PASOS_EVALUACION,
           seed=SEMILLA_VALIDACION) -> dict:
    """Evalúa ``agente.accion_greedy`` en el entorno ``entorno`` (1, 2 o 3).

    Returns:
        dict con ``tasa_exito``, ``tasa_choque``, ``tasa_entrega_fallida``,
        ``tasa_sin_terminar``, ``pasos_medios`` (de los éxitos),
        ``retorno_medio``, ``pasos`` y ``final`` de cada episodio.
    """
    env = WarehouseEnv(**ENTORNOS[entorno], recompensa=recompensa,
                       max_steps=max_pasos)
    env.reset(seed=seed)  # fija la secuencia de objetos del entorno 3
    pasos = np.zeros(len(posiciones), dtype=int)
    retornos = np.zeros(len(posiciones))
    final = np.empty(len(posiciones), dtype=object)
    for k, posicion in enumerate(posiciones):
        obs, _ = env.reset(options={"posicion": posicion})
        evento = None
        while True:
            accion = agente.accion_greedy(funcion_caract(obs))
            obs, r, terminated, truncated, info = env.step(accion)
            retornos[k] += r
            evento = info["evento"]
            if terminated or truncated:
                break
        pasos[k] = env.steps
        if evento == "choque":
            final[k] = CHOQUE
        elif evento == "entrega_fallida":
            final[k] = ENTREGA_FALLIDA
        elif terminated:  # recogida (entorno 1) o entrega (entornos 2 y 3)
            final[k] = EXITO
        else:
            final[k] = SIN_TERMINAR
    env.close()
    exito = final == EXITO
    return {
        "tasa_exito": float(exito.mean()),
        "tasa_choque": float((final == CHOQUE).mean()),
        "tasa_entrega_fallida": float((final == ENTREGA_FALLIDA).mean()),
        "tasa_sin_terminar": float((final == SIN_TERMINAR).mean()),
        "pasos_medios": float(pasos[exito].mean()) if exito.any() else float("nan"),
        "retorno_medio": float(retornos.mean()),
        "pasos": pasos,
        "final": final.astype(str),
    }


def resumen(resultado) -> str:
    return (
        f"éxito {resultado['tasa_exito']:.1%} · choque {resultado['tasa_choque']:.1%}"
        f" · entrega fallida {resultado['tasa_entrega_fallida']:.1%}"
        f" · sin terminar {resultado['tasa_sin_terminar']:.1%}"
        f" · pasos medios (éxitos) {resultado['pasos_medios']:.1f}"
        f" · retorno medio {resultado['retorno_medio']:.2f}"
    )
