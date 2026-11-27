"""Script principal del proyecto final (RL IMAT).

Uso:

    python main.py --entorno 1 --pasos 100000
    python main.py --entorno 2 --pasos 300000 --n_pasos 3 --graficas
    python main.py --entorno 3 --pasos 500000 --guarda agentes/e3.pt --render 3
    python main.py --entorno 3 --carga agentes/e3.pt --render 5   # solo evaluar

Con ``--resultados DIR`` (por defecto ``resultados/``) se guardan en
``DIR/e<N>/``: ``historial.npz`` (curvas de entrenamiento), ``evaluacion.json``
(métricas del test) y ``entrenamiento.png`` (gráficas).

La recompensa se toma de ``recompensa.py``: si existe ``recompensa_<N>`` para
el entorno N se usa esa; si no, ``recompensa``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import recompensa as modulo_recompensa
from caracteristicas import NUM_CARACTERISTICAS, caracteristicas
from dqn import AgenteDQN
from entrenamiento import entrena, epsilon_lineal
from env import ENTORNOS, WarehouseEnv
from evaluacion import evalua, posiciones_aleatorias, resumen

VENTANA = 100


def build_parser():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--entorno", type=int, choices=[1, 2, 3], required=True)
    p.add_argument("--pasos", type=int, default=100_000)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--capacidad", type=int, default=100_000)
    p.add_argument("--actualiza_objetivo", type=int, default=1000)
    p.add_argument("--sin_double", action="store_true", help="DQN sin Double.")
    p.add_argument("--ocultas", type=int, nargs="+", default=[128, 128])
    p.add_argument("--n_pasos", type=int, default=1)
    p.add_argument("--eps_final", type=float, default=0.05)
    p.add_argument("--eps_fraccion", type=float, default=0.5)
    p.add_argument("--empieza_aprender", type=int, default=1000)
    p.add_argument("--max_pasos_episodio", type=int, default=1000)
    p.add_argument("--evalua_cada", type=int, default=10_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--guarda", type=str, default=None)
    p.add_argument("--carga", type=str, default=None)
    p.add_argument("--graficas", action="store_true",
                   help="Además de guardarlas, muestra las gráficas en pantalla.")
    p.add_argument("--resultados", type=str, default="resultados",
                   help="Carpeta donde guardar historial, evaluación y gráficas.")
    p.add_argument("--render", type=int, default=0, metavar="N")
    return p


def elige_recompensa(entorno):
    return getattr(modulo_recompensa, f"recompensa_{entorno}",
                   modulo_recompensa.recompensa)


def media_movil(v, ventana=VENTANA):
    v = np.asarray(v, dtype=float)
    return v if len(v) < ventana else np.convolve(v, np.ones(ventana) / ventana, "valid")


def dibuja_graficas(h):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    fin = np.array(h["paso_fin"])
    finales = np.array(h["finales"])
    x = fin[VENTANA - 1:] if len(fin) >= VENTANA else fin
    ax[0, 0].plot(x, media_movil(h["retornos"]))
    ax[0, 0].set_title(f"Retorno por episodio (media móvil {VENTANA})")
    for nombre in ("exito", "choque", "entrega_fallida", "sin_terminar"):
        ax[0, 1].plot(x, media_movil(finales == nombre), label=nombre)
    ax[0, 1].set_title("Final de los episodios de entrenamiento")
    ax[0, 1].legend()
    ax[1, 0].plot(media_movil(h["perdidas"], 1000))
    ax[1, 0].set_title("Pérdida de Huber (media móvil 1000)")
    ax[1, 0].set_xlabel("paso de gradiente")
    if h["validacion"]:
        v = np.array(h["validacion"], dtype=float)
        ax[1, 1].plot(v[:, 0], v[:, 1], "o-", label="éxito")
        ax[1, 1].plot(v[:, 0], v[:, 2], "o-", label="choque")
        ax2 = ax[1, 1].twinx()
        ax2.plot(v[:, 0], v[:, 3], "s--", color="gray", label="pasos medios")
        ax2.set_ylabel("pasos medios")
        ax[1, 1].legend(loc="center right")
    ax[1, 1].set_title("Validación de la política greedy")
    for a in (ax[0, 0], ax[0, 1], ax[1, 1]):
        a.set_xlabel("paso de entorno")
    fig.tight_layout()
    return fig


def guarda_resultados(carpeta, h, res, args):
    """Guarda historial, métricas de evaluación y gráficas en ``carpeta``."""
    carpeta = Path(carpeta)
    carpeta.mkdir(parents=True, exist_ok=True)
    if h is not None:
        np.savez(carpeta / "historial.npz",
                 **{k: np.asarray(v) for k, v in h.items() if k != "mejor"},
                 mejor=np.asarray(h.get("mejor", ()), dtype=float))
        import matplotlib
        if not (args.graficas or args.render):
            matplotlib.use("Agg")  # sin ventana: solo se guarda el PNG
        fig = dibuja_graficas(h)
        fig.suptitle(f"Entorno {args.entorno}")
        fig.tight_layout()
        fig.savefig(carpeta / "entrenamiento.png", dpi=150)
    metricas = {k: v for k, v in res.items() if k not in ("pasos", "final")}
    metricas["pasos_medios_todos"] = float(np.mean(res["pasos"]))
    metricas["mejor_punto"] = list(h["mejor"]) if h and "mejor" in h else None
    metricas["config"] = {k: v for k, v in vars(args).items()}
    (carpeta / "evaluacion.json").write_text(
        json.dumps(metricas, indent=2, ensure_ascii=False, default=float),
        encoding="utf-8")
    print(f"Resultados guardados en {carpeta}/")


def visualiza(agente, entorno, n):
    env = WarehouseEnv(**ENTORNOS[entorno], recompensa=lambda *_: 0.0,
                       max_steps=500, render_mode="human")
    env.reset(seed=1)
    for posicion in posiciones_aleatorias(n, seed=1):
        obs, _ = env.reset(options={"posicion": posicion})
        while True:
            obs, _, terminated, truncated, info = env.step(
                agente.accion_greedy(caracteristicas(obs)))
            env.render()
            if terminated or truncated:
                break
        print(f"Desde ({posicion[0]:.2f}, {posicion[1]:.2f}): {env.steps} pasos, "
              f"último evento '{info['evento']}'")
    env.close()


def main():
    args = build_parser().parse_args()
    num_acciones = 6 if ENTORNOS[args.entorno]["drop"] else 5

    if args.carga:
        agente = AgenteDQN.carga(args.carga)
        h = None
    else:
        agente = AgenteDQN(
            NUM_CARACTERISTICAS, num_acciones, gamma=args.gamma, lr=args.lr,
            tam_batch=args.batch, capacidad=args.capacidad,
            actualiza_objetivo=args.actualiza_objetivo,
            double=not args.sin_double, ocultas=args.ocultas, seed=args.seed,
        )
        h = entrena(
            agente, args.entorno, elige_recompensa(args.entorno), args.pasos,
            programa_epsilon=lambda p, T: _eps(p, T, args),
            empieza_aprender=args.empieza_aprender, n_pasos=args.n_pasos,
            max_pasos_episodio=args.max_pasos_episodio,
            evalua_cada=args.evalua_cada, seed=args.seed,
        )

    res = evalua(agente, args.entorno, posiciones_aleatorias(100),
                 recompensa=elige_recompensa(args.entorno))
    print(f"\n=== Entorno {args.entorno} · evaluación final (100 posiciones) ===")
    print(resumen(res))

    if args.guarda:
        Path(args.guarda).parent.mkdir(parents=True, exist_ok=True)
        agente.guarda(args.guarda, **{k: v for k, v in vars(args).items()
                                      if k not in ("guarda", "carga")})
        print(f"Agente guardado en {args.guarda}")
    if args.resultados and h is not None:  # solo al entrenar, no con --carga
        guarda_resultados(Path(args.resultados) / f"e{args.entorno}", h, res, args)
    if args.render:
        visualiza(agente, args.entorno, args.render)
    if args.graficas and h is not None:
        import matplotlib.pyplot as plt

        plt.show()


def _eps(paso, total, args):
    return epsilon_lineal(paso, total, eps_final=args.eps_final,
                          fraccion=args.eps_fraccion)


if __name__ == "__main__":
    main()
