"""Graba en GIF episodios del agente greedy (para la presentación).

Uso:

    python grabar_videos.py --entorno 3 --carga agentes/e3.pt
    python grabar_videos.py --entorno 2 --carga agentes/e2.pt --episodios 3 --fps 10

Guarda ``resultados/e<N>/video.gif`` con varios episodios seguidos, partiendo
de posiciones de la evaluación (``posiciones_aleatorias``). Cada fotograma
lleva el número de episodio, el paso y el evento (en inglés, como las diapositivas).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from PIL import Image  # noqa: E402

from caracteristicas import caracteristicas  # noqa: E402
from dqn import AgenteDQN  # noqa: E402
from env import ENTORNOS, WarehouseEnv  # noqa: E402
from evaluacion import posiciones_aleatorias  # noqa: E402

# títulos de los fotogramas en inglés, como las diapositivas
EVENTOS = {"movimiento": "move", "choque": "collision", "recogida": "pick up",
           "entrega": "delivery", "entrega_fallida": "drop outside", "sin_efecto": "no effect"}


def graba(agente, entorno, episodios, max_pasos=200, seed=1):
    env = WarehouseEnv(**ENTORNOS[entorno], recompensa=lambda *_: 0.0,
                       max_steps=max_pasos, render_mode="rgb_array")
    env.reset(seed=seed)  # en el entorno 3 fija el sorteo de objetos
    fotogramas, finales = [], []
    for k, posicion in enumerate(posiciones_aleatorias(episodios, seed=seed)):
        obs, _ = env.reset(options={"posicion": posicion})
        env.render()
        env._ax.set_title(f"Env {entorno} · episode {k + 1} · step 0")
        fotogramas.append(_captura(env))
        while True:
            obs, _, terminated, truncated, info = env.step(
                agente.accion_greedy(caracteristicas(obs)))
            env.render()
            env._ax.set_title(f"Env {entorno} · episode {k + 1} · "
                              f"step {env.steps} · {EVENTOS[info['evento']]}")
            fotogramas.append(_captura(env))
            if terminated or truncated:
                break
        fotogramas.extend([fotogramas[-1]] * 8)  # pausa al final del episodio
        finales.append((info["evento"], env.steps))
    env.close()
    return fotogramas, finales


def _captura(env):
    env._fig.canvas.draw()
    rgba = env._fig.canvas.buffer_rgba()
    return Image.frombuffer("RGBA", env._fig.canvas.get_width_height(),
                            rgba, "raw", "RGBA", 0, 1).convert("RGB")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--entorno", type=int, choices=[1, 2, 3], required=True)
    p.add_argument("--carga", type=str, required=True)
    p.add_argument("--episodios", type=int, default=4)
    p.add_argument("--fps", type=int, default=12)
    p.add_argument("--salida", type=str, default=None)
    args = p.parse_args()

    agente = AgenteDQN.carga(args.carga)
    fotogramas, finales = graba(agente, args.entorno, args.episodios)
    salida = Path(args.salida or f"resultados/e{args.entorno}/video.gif")
    salida.parent.mkdir(parents=True, exist_ok=True)
    fotogramas[0].save(salida, save_all=True, append_images=fotogramas[1:],
                       duration=int(1000 / args.fps), loop=0, optimize=True)
    for k, (evento, pasos) in enumerate(finales, 1):
        print(f"Episodio {k}: {evento} en {pasos} pasos")
    print(f"Vídeo guardado en {salida} ({len(fotogramas)} fotogramas)")


if __name__ == "__main__":
    main()
