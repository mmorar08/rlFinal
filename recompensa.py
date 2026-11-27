"""Diseño de la recompensa (Práctica 3 · Sesión 2 · RL IMAT).

El entorno llama a ``recompensa`` en cada paso, después de aplicar la acción, y
devuelve lo que esta función calcule como ``reward`` de ``env.step``. Lo que
decidáis aquí define la tarea que el agente aprende de verdad: comprobad que,
en cada entorno, maximizar el retorno coincide con lo que queréis (coger un
objeto, o entregarlo en la zona, sin chocar y en el menor número de pasos).

Seguramente necesitéis una recompensa distinta en cada entorno. Podéis
programar varias funciones con esta misma firma y pasar la que toque al crear
el entorno: ``WarehouseEnv(**ENTORNOS[2], recompensa=mi_recompensa_2)``.

Si necesitáis la geometría del almacén, importadla de ``env`` (``SHELVES``,
``DELIVERY_AREA``, ``FIXED_OBJECTS``, ``WIDTH``, ``HEIGHT``...).

``main.py`` usa ``recompensa_<N>`` para el entorno N si existe.
"""

from __future__ import annotations

import numpy as np

from env import DELIVERY_AREA

# Gamma del agente (``--gamma`` en main.py). El shaping NO lo usa: ver
# ``GAMMA_SHAPING`` y el comentario de ``shaping``.
GAMMA = 0.99
# Experimento 1 (fallido): con GAMMA_SHAPING = GAMMA = 0.99 y Φ = −distancia,
# cada paso sin avanzar daba +(1−γ)·d de shaping (≈ +0,05 a 5 m), más que el
# coste por paso: el agente greedy acababa oscilando izquierda-derecha lejos
# del objeto (E1: 93 % de éxito a 15k pasos → 28 % a 50k, 72 % sin terminar).
# Con GAMMA_SHAPING = 1 una ida y vuelta suma 0 de shaping y solo cuesta pasos.
GAMMA_SHAPING = 1.0


# --------------------------------------------------------------------------
# Potencial para el shaping
# --------------------------------------------------------------------------
def distancia_objeto_mas_cercano(obs) -> float:
    """Distancia del centro del agente al objeto más cercano (m)."""
    agente = np.asarray(obs[0:2], dtype=float)
    objetos = np.asarray(obs[2:8], dtype=float).reshape(3, 2)
    return float(np.min(np.hypot(*(objetos - agente).T)))


def shaping(phi, phi_nuevo, gamma=GAMMA_SHAPING) -> float:
    """Shaping basado en potencial (Ng, Harada y Russell, 1999):
    F(s, s') = γ·Φ(s') − Φ(s).

    Se usa γ = 1: en un episodio que acaba, el shaping total es Φ(final) −
    Φ(inicial), así que no se puede "cobrar" dando vueltas. Con el γ del
    agente la garantía teórica es exacta solo si Φ(terminal) = 0, cosa que
    aquí no se cumple, y en la práctica premiaba quedarse lejos (ver arriba)."""
    return gamma * phi_nuevo - phi


# --------------------------------------------------------------------------
# Entorno 1: coger un objeto (posiciones fijas, sin soltar)
# --------------------------------------------------------------------------
R1_RECOGIDA = 10.0  # éxito: coge un objeto (termina el episodio)
R1_CHOQUE = -10.0  # fracaso: choca con pared o estantería (termina)
# Coste de cada paso. Experimento 2 (fallido): con −0,01 los Q de todas las
# acciones quedaban casi empatados (brecha ≈ 0,1 sobre Q ≈ 11) y la política
# greedy entraba en bucles: E1 94 % de éxito con ε = 0,05 pero 53 % greedy.
# Con −0,1 cada paso de más cuesta 10 veces más y separa las acciones.
R1_PASO = -0.1
R1_COGER_EN_VACIO = -0.1  # extra por intentar coger sin objeto al alcance


def recompensa_1(obs, accion, nueva_obs, evento):
    """Recompensa del entorno 1.

    * +10 al coger un objeto y −10 al chocar (eventos terminales).
    * −0,1 por paso; −0,1 adicional si intenta coger sin nada al alcance.
    * Shaping γ·Φ(s') − Φ(s) con Φ(s) = −distancia al objeto más cercano:
      cada paso que acerca al objeto da ≈ +0,25 y cada paso que aleja ≈ −0,25.

    Al chocar el agente no se mueve, así que Φ(s') = Φ(s) y el shaping es
    casi nulo: no se usa Φ(terminal) = 0 porque daría un premio de +distancia
    por chocar lejos del objeto.
    """
    if evento == "recogida":
        r = R1_RECOGIDA
    elif evento == "choque":
        r = R1_CHOQUE
    elif evento == "sin_efecto":
        r = R1_PASO + R1_COGER_EN_VACIO
    else:  # movimiento
        r = R1_PASO

    phi = -distancia_objeto_mas_cercano(obs)
    phi_nuevo = -distancia_objeto_mas_cercano(nueva_obs)
    return r + shaping(phi, phi_nuevo)


# --------------------------------------------------------------------------
# Entorno 2: coger un objeto y soltarlo en la zona (posiciones fijas)
# --------------------------------------------------------------------------
R2_ENTREGA = 10.0  # éxito: suelta el objeto dentro de la zona (termina)
R2_ENTREGA_FALLIDA = -10.0  # fracaso: lo suelta fuera de la zona (termina)
R2_CHOQUE = -10.0  # fracaso: choca (termina)
R2_RECOGIDA = 1.0  # hito intermedio; solo se puede cobrar una vez por episodio
R2_PASO = -0.1  # mismo motivo que R1_PASO
R2_SIN_EFECTO = -0.1  # coger/soltar sin que pase nada


def distancia_a_zona(x, y) -> float:
    """Distancia de (x, y) al punto más cercano de la zona de entrega (m)."""
    dx, dy, dw, dh = DELIVERY_AREA
    return float(np.hypot(x - np.clip(x, dx, dx + dw), y - np.clip(y, dy, dy + dh)))


def distancia_restante(obs) -> float:
    """Estimación en línea recta de lo que le queda al agente para terminar:

    * sin objeto: min_i [ d(agente, objeto_i) + d(objeto_i, zona) ]
    * con objeto: d(agente, zona)

    Es continua al coger (salvo el radio de alcance, ≤ 0,8 m) y vale 0 tras
    una entrega, porque el objeto soltado queda en la posición del agente.
    """
    x, y = float(obs[0]), float(obs[1])
    if obs[8]:  # lleva objeto
        return distancia_a_zona(x, y)
    objetos = np.asarray(obs[2:8], dtype=float).reshape(3, 2)
    return float(min(np.hypot(ox - x, oy - y) + distancia_a_zona(ox, oy)
                     for ox, oy in objetos))


def recompensa_2(obs, accion, nueva_obs, evento):
    """Recompensa del entorno 2.

    * +10 entrega, −10 entrega fallida, −10 choque (terminales).
    * +1 al coger (hito; no se puede repetir porque soltar termina).
    * −0,1 por paso; −0,1 adicional por coger/soltar sin efecto.
    * Shaping γ·Φ(s') − Φ(s) con Φ(s) = −distancia_restante(s).
    """
    r = {
        "entrega": R2_ENTREGA,
        "entrega_fallida": R2_ENTREGA_FALLIDA,
        "choque": R2_CHOQUE,
        "recogida": R2_RECOGIDA,
        "sin_efecto": R2_PASO + R2_SIN_EFECTO,
    }.get(evento, R2_PASO)
    return r + shaping(-distancia_restante(obs), -distancia_restante(nueva_obs))


# --------------------------------------------------------------------------
# Entorno 3: igual que el 2, pero con objetos en posiciones aleatorias
# --------------------------------------------------------------------------
def recompensa_3(obs, accion, nueva_obs, evento):
    """Recompensa del entorno 3: la misma que la del entorno 2.

    ``distancia_restante`` lee la posición de los objetos de la observación
    en cada paso, así que no depende de que estén en ``FIXED_OBJECTS``: la
    tarea (coger cualquier objeto y entregarlo) y su potencial son los mismos.
    Lo que cambia en el entorno 3 es la generalización, y eso recae en las
    características (vector al objetivo relativo al agente).
    """
    return recompensa_2(obs, accion, nueva_obs, evento)


# --------------------------------------------------------------------------
# Recompensa por defecto del entorno (plantilla)
# --------------------------------------------------------------------------
def recompensa(obs, accion, nueva_obs, evento):
    """Recompensa de una transición.

    Args:
        obs (np.ndarray): observación de 11 componentes antes de la acción.
        accion (int): acción elegida (0-3 moverse, 4 coger, 5 soltar).
        nueva_obs (np.ndarray): observación después de la acción.
        evento (str): lo que ha pasado, uno de ``env.EVENTOS``:
            ``"movimiento"``, ``"choque"``, ``"recogida"``, ``"entrega"``,
            ``"entrega_fallida"`` o ``"sin_efecto"``.

    Returns:
        float: recompensa de la transición.
    """
    # ============================================================
    # START CODE HERE

    # Cada entorno tiene su propia función (recompensa_1, recompensa_2...).
    # No hay una recompensa genérica a propósito: así no se usa por error la
    # de otro entorno.
    raise NotImplementedError(
        "Usa recompensa_<N> del entorno correspondiente (p. ej. recompensa_1)."
    )

    # END CODE HERE
    # ============================================================
