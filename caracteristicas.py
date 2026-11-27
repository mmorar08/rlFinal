"""Ingeniería de características (Proyecto final · RL IMAT).

El agente NO ve la imagen del almacén: ve un vector de características x(s)
calculado a partir de la observación cruda de 11 componentes.

Este fichero tiene dos partes:

1. Primitivas geométricas (no dependen de ninguna decisión de diseño):
   distancias a objetos, a la zona de entrega y a los obstáculos.
2. ``caracteristicas(obs)``: el vector x(s) que recibe la red. ESTA parte sí
   es una decisión de diseño; la versión de abajo es una primera propuesta
   que se puede ir cambiando (y anotar en el cuaderno de laboratorio).

``WrapperCaracteristicas`` envuelve el entorno para que ``reset`` y ``step``
devuelvan directamente x(s). La observación cruda sigue llegando a la función
de recompensa (la llama ``env.step`` por dentro), así que la recompensa y las
características son independientes.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from env import (
    AGENT_RADIUS,
    DELIVERY_AREA,
    HEIGHT,
    PICKUP_DISTANCE,
    SHELVES,
    WIDTH,
)

ALCANCE = PICKUP_DISTANCE + AGENT_RADIUS  # 0.8 m desde el centro del agente
DIST_MAX_RAYO = 3.0  # los rayos se recortan a esta distancia (m)


# --------------------------------------------------------------------------
# 1. Primitivas geométricas
# --------------------------------------------------------------------------
def posiciones_objetos(obs) -> np.ndarray:
    """Array (3, 2) con la posición de los tres objetos."""
    return np.asarray(obs[2:8], dtype=float).reshape(3, 2)


def objeto_mas_cercano(obs) -> tuple[int, np.ndarray, float]:
    """Índice, vector agente->objeto y distancia del objeto más cercano."""
    agente = np.asarray(obs[0:2], dtype=float)
    vectores = posiciones_objetos(obs) - agente
    distancias = np.hypot(vectores[:, 0], vectores[:, 1])
    i = int(np.argmin(distancias))
    return i, vectores[i], float(distancias[i])


def punto_mas_cercano_zona(x, y) -> np.ndarray:
    """Punto de la zona de entrega más cercano a (x, y) (él mismo si está dentro)."""
    dx, dy, dw, dh = DELIVERY_AREA
    return np.array([np.clip(x, dx, dx + dw), np.clip(y, dy, dy + dh)])


def vector_a_zona(obs) -> tuple[np.ndarray, float]:
    """Vector agente->punto más cercano de la zona de entrega y su norma."""
    agente = np.asarray(obs[0:2], dtype=float)
    v = punto_mas_cercano_zona(*agente) - agente
    return v, float(np.hypot(*v))


def distancia_rayo(x, y, direccion, dist_max=DIST_MAX_RAYO) -> float:
    """Distancia libre que puede recorrer el CENTRO del agente en una dirección
    (``(0, 1)`` arriba, ``(0, -1)`` abajo, ``(-1, 0)`` izquierda, ``(1, 0)``
    derecha) antes de que el agente toque una pared o una estantería.

    Se calcula de forma exacta: cada obstáculo se "infla" con el radio del
    agente (suma de Minkowski), y basta con ver dónde corta el rayo a esos
    rectángulos inflados.
    """
    ux, uy = direccion
    r = AGENT_RADIUS
    # Paredes del recinto
    if ux > 0:
        d = (WIDTH - r) - x
    elif ux < 0:
        d = x - r
    elif uy > 0:
        d = (HEIGHT - r) - y
    else:
        d = y - r
    # Estanterías infladas con el radio del agente
    for sx, sy, sw, sh in SHELVES:
        x0, x1, y0, y1 = sx - r, sx + sw + r, sy - r, sy + sh + r
        if ux != 0 and y0 <= y <= y1:  # rayo horizontal a la altura del estante
            if ux > 0 and x1 >= x and x0 >= x:
                d = min(d, x0 - x)
            elif ux < 0 and x0 <= x and x1 <= x:
                d = min(d, x - x1)
        elif uy != 0 and x0 <= x <= x1:  # rayo vertical a la "anchura" del estante
            if uy > 0 and y0 >= y:
                d = min(d, y0 - y)
            elif uy < 0 and y1 <= y:
                d = min(d, y - y1)
    return float(np.clip(d, 0.0, dist_max))


DIRECCIONES = ((0, 1), (0, -1), (-1, 0), (1, 0))  # mismo orden que las acciones


def rayos(x, y) -> np.ndarray:
    """Distancia libre en las 4 direcciones de movimiento (arriba, abajo, izq., der.)."""
    return np.array([distancia_rayo(x, y, d) for d in DIRECCIONES])


# --------------------------------------------------------------------------
# 2. Vector de características x(s)  -- DECISIÓN DE DISEÑO
# --------------------------------------------------------------------------
NUM_CARACTERISTICAS = 15


def caracteristicas(obs) -> np.ndarray:
    """Primera propuesta de x(s), con todo aproximadamente en [-1, 1].

    Componentes:
        0-1   posición absoluta del agente (x/10, y/10)
        2     lleva objeto (0/1)
        3-5   objetivo actual: vector (dx, dy)/10 y distancia/10. El objetivo
              es el objeto más cercano si no lleva nada y la zona de entrega
              si lleva un objeto. Es la característica que permite
              generalizar en el entorno 3 (objetos en posición variable).
        6     puede coger ahora (objeto a <= 0.8 m del centro y no lleva nada)
        7     está dentro de la zona de entrega
        8-11  distancias libres en las 4 direcciones (rayos) / DIST_MAX_RAYO
        12-14 distancia/10 a cada uno de los tres objetos
    """
    x, y = float(obs[0]), float(obs[1])
    lleva = float(obs[8])
    _, v_obj, d_obj = objeto_mas_cercano(obs)
    v_zona, d_zona = vector_a_zona(obs)
    if lleva:
        v_obj_actual, d_actual = v_zona, d_zona
    else:
        v_obj_actual, d_actual = v_obj, d_obj
    agente = np.array([x, y])
    dist_objetos = np.hypot(*(posiciones_objetos(obs) - agente).T)

    return np.concatenate(
        [
            [x / WIDTH, y / HEIGHT],
            [lleva],
            v_obj_actual / 10.0,
            [d_actual / 10.0],
            [float((not lleva) and d_obj <= ALCANCE)],
            [float(d_zona == 0.0)],
            rayos(x, y) / DIST_MAX_RAYO,
            dist_objetos / 10.0,
        ]
    ).astype(np.float32)


class WrapperCaracteristicas(gym.ObservationWrapper):
    """Entorno que devuelve x(s) en lugar de la observación cruda.

    ``info["obs_cruda"]`` no existe en gymnasium por defecto; si hace falta la
    observación cruda, está en ``self.env.unwrapped._get_obs()``.
    """

    def __init__(self, env, funcion=caracteristicas, dim=NUM_CARACTERISTICAS):
        super().__init__(env)
        self.funcion = funcion
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(dim,), dtype=np.float32
        )

    def observation(self, obs):
        return self.funcion(obs)


if __name__ == "__main__":
    # Comprobaciones rápidas de la geometría
    print("rayos en (1.5, 3):", rayos(1.5, 3.0))  # derecha choca con estante 1
    print("rayos en (2.0, 7):", rayos(2.0, 7.0))  # abajo choca con estante 1
    from env import ENTORNOS, WarehouseEnv

    env = WarehouseEnv(**ENTORNOS[3], recompensa=lambda *_: 0.0)
    obs, _ = env.reset(seed=0)
    print("obs cruda:", np.round(obs, 2))
    print("x(s):     ", np.round(caracteristicas(obs), 2))
