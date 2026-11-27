"""Bucle de entrenamiento de DQN (Proyecto final · RL IMAT).

Une las piezas: entorno (con la recompensa elegida), características x(s) y
agente DQN. Se entrena por PASOS de interacción (lo habitual en DQN), no por
episodios, porque cada paso es un paso de gradiente.

Decisiones que se pasan como argumentos (hiperparámetros): número de pasos,
programa de epsilon, cuándo empezar a aprender, frecuencia de entrenamiento,
n del retorno de n pasos y límite de pasos por episodio en entrenamiento.
"""

from __future__ import annotations

import copy
import random
import time

import numpy as np
import torch

from caracteristicas import caracteristicas
from dqn import AcumuladorNPasos
from env import ENTORNOS, WarehouseEnv
from evaluacion import SEMILLA_VALIDACION, evalua, posiciones_aleatorias, resumen


def epsilon_lineal(paso, pasos_totales, eps_inicial=1.0, eps_final=0.05,
                   fraccion=0.5):
    """Epsilon que baja linealmente de ``eps_inicial`` a ``eps_final`` durante
    la ``fraccion`` inicial del entrenamiento y luego se queda fijo."""
    t = min(1.0, paso / (fraccion * pasos_totales))
    return eps_inicial + t * (eps_final - eps_inicial)


def fija_semillas(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def entrena(agente, entorno, recompensa, pasos_totales,
            funcion_caract=caracteristicas, programa_epsilon=epsilon_lineal,
            empieza_aprender=1000, entrena_cada=1, n_pasos=1,
            max_pasos_episodio=1000, evalua_cada=10_000, num_validacion=100,
            seed=0, verbose=True):
    """Entrena ``agente`` (AgenteDQN) en el entorno ``entorno`` (1, 2 o 3).

    Args:
        recompensa (callable): ``recompensa(obs, accion, nueva_obs, evento)``.
        pasos_totales (int): pasos de interacción con el entorno.
        empieza_aprender (int): pasos aleatorios antes del primer gradiente
            (llenan la memoria).
        entrena_cada (int): un paso de gradiente cada tantos pasos de entorno.
        n_pasos (int): n del retorno de n pasos (1 = DQN estándar).
        max_pasos_episodio (int): truncamiento en entrenamiento (el entorno
            trae 20 000, demasiado para explorar).

    Al acabar, el agente se queda con los pesos de la MEJOR validación (más
    éxito; a igualdad, menos pasos medios), no con los del último paso: DQN
    oscila bastante entre validaciones. La validación usa posiciones distintas
    de las de la evaluación final de ``main.py`` (otra semilla), para que
    elegir el mejor punto de control no sesgue la evaluación final.

    Returns:
        dict con el historial por episodio y la validación periódica
        (``h["mejor"]`` = (paso, éxito, pasos medios) del punto elegido).
    """
    fija_semillas(seed)
    env = WarehouseEnv(**ENTORNOS[entorno], recompensa=recompensa,
                       max_steps=max_pasos_episodio)
    posiciones = posiciones_aleatorias(num_validacion, seed=SEMILLA_VALIDACION + 1)
    mejor, mejores_pesos = None, None
    acumulador = AcumuladorNPasos(n_pasos, agente.gamma)

    h = {"retornos": [], "pasos": [], "finales": [], "epsilons": [],
         "paso_fin": [], "perdidas": [], "validacion": []}
    obs, _ = env.reset(seed=seed)
    x = funcion_caract(obs)
    retorno, pasos_ep = 0.0, 0
    inicio = time.time()

    for paso in range(1, pasos_totales + 1):
        epsilon = programa_epsilon(paso, pasos_totales)
        accion = agente.epsilon_greedy(x, epsilon)
        obs2, r, terminated, truncated, info = env.step(accion)
        x2 = funcion_caract(obs2)

        for t in acumulador.anade(x, accion, r, x2, terminated, truncated):
            agente.memoria.guarda(*t)

        if paso >= empieza_aprender and paso % entrena_cada == 0:
            perdida = agente.aprende()
            if perdida is not None:
                h["perdidas"].append(perdida)

        retorno += r
        pasos_ep += 1
        x = x2

        if terminated or truncated:
            evento = info["evento"]
            if truncated:
                final = "sin_terminar"
            elif evento in ("recogida", "entrega"):
                final = "exito"
            else:
                final = evento  # choque o entrega_fallida
            h["retornos"].append(retorno)
            h["pasos"].append(pasos_ep)
            h["finales"].append(final)
            h["epsilons"].append(epsilon)
            h["paso_fin"].append(paso)
            obs, _ = env.reset()
            x = funcion_caract(obs)
            retorno, pasos_ep = 0.0, 0

        if evalua_cada and paso % evalua_cada == 0:
            res = evalua(agente, entorno, posiciones, funcion_caract,
                         recompensa=recompensa)
            h["validacion"].append((paso, res["tasa_exito"], res["tasa_choque"],
                                    res["pasos_medios"], res["retorno_medio"]))
            pasos_medios = res["pasos_medios"] if res["tasa_exito"] > 0 else np.inf
            clave = (res["tasa_exito"], -pasos_medios)
            if mejor is None or clave > mejor[0]:
                mejor = (clave, paso, res["tasa_exito"], pasos_medios)
                mejores_pesos = copy.deepcopy(agente.q.state_dict())
            if verbose:
                ultimos = h["finales"][-100:]
                exito_train = np.mean([f == "exito" for f in ultimos]) if ultimos else 0
                print(f"[{paso:>8d} pasos · {time.time() - inicio:5.0f} s · "
                      f"eps {epsilon:.2f} · éxito train(100) {exito_train:.0%}] "
                      f"validación: {resumen(res)}")

    env.close()
    if mejores_pesos is not None:
        agente.q.load_state_dict(mejores_pesos)
        agente.q_objetivo.load_state_dict(mejores_pesos)
        h["mejor"] = mejor[1:]
        if verbose:
            print(f"Pesos restaurados de la mejor validación: paso {mejor[1]} "
                  f"(éxito {mejor[2]:.0%}, pasos medios {mejor[3]:.1f})")
    return h
