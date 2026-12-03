"""Mapa de valor y política greedy del agente SARSA entregado en la sesión 1 (en inglés).

    uv run python presentacion/figura_sesion1.py
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

S1 = Path(__file__).resolve().parents[1] / "sesion1"
sys.path.insert(0, str(S1))  # el env.py de la sesión 1, no el de la 2
from agente import AgenteLineal  # noqa: E402
from env import AGENT_STEP, OBSTACLES, TARGET_AREA, in_target, is_collision  # noqa: E402

agente = AgenteLineal.carga(S1 / "entrega/G2_sarsa.npz")
xs = np.arange(0.05, 10, 0.1)
valor = np.full((len(xs), len(xs)), np.nan)
for i, y in enumerate(xs):
    for j, x in enumerate(xs):
        if not is_collision(x, y) and not in_target(x, y):
            valor[i, j] = agente.q((x, y)).max()

plt.rcParams.update({"font.family": "Helvetica", "font.size": 13})
fig, ax = plt.subplots(figsize=(7, 6))
im = ax.imshow(valor, origin="lower", extent=(0, 10, 0, 10), cmap="Blues_r")
cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
cb.set_label("max_a q̂(s, a)   (lighter = closer to the goal)")
cb.outline.set_visible(False)
for ox, oy, ow, oh in OBSTACLES:
    ax.add_patch(Rectangle((ox, oy), ow, oh, color="#8c8b85"))
tx, ty, tw, th = TARGET_AREA
ax.add_patch(Rectangle((tx, ty), tw, th, color="#1baf7a"))
ax.text(tx + tw / 2, ty + th / 2, "goal", va="center", ha="center", rotation=90, fontsize=12, color="white", fontweight="bold")
d = {0: (0, 1), 1: (0, -1), 2: (-1, 0), 3: (1, 0)}
for x in np.arange(0.5, 10, 0.5):
    for y in np.arange(0.5, 10, 0.5):
        if not is_collision(x, y) and not in_target(x, y):
            u, v = d[agente.accion_greedy((x, y))]
            ax.arrow(x, y, u * AGENT_STEP, v * AGENT_STEP, head_width=0.08, color="#0b0b0b", lw=0.6)
ax.set_xticks([]), ax.set_yticks([])
ax.set_title("Session 1 · SARSA (8×8 tiles, 16 tilings): value and greedy policy", loc="left",
             fontsize=12, fontweight="bold")
fig.savefig(Path(__file__).with_name("figuras") / "sesion1.png", dpi=200, bbox_inches="tight", facecolor="white")


# Curvas de validación de la sesión 1 (de los logs del entrenamiento entregado) -------------
import re  # noqa: E402

fig, ax = plt.subplots(figsize=(7, 4.2))
for nombre, color, etiqueta in (("sarsa", "#2a78d6", "SARSA (8×8 tiles, 16 tilings)"),
                                ("q", "#eb6834", "Q-learning (8×8 tiles, 8 tilings)")):
    texto = (S1 / f"entrega/log_{nombre}.txt").read_text(encoding="utf-8", errors="ignore")
    puntos = re.findall(r"^\s*(\d+):\s+([\d.]+)%", texto, flags=re.M)
    ep, ok = zip(*[(int(a), float(b)) for a, b in puntos])
    ax.plot(ep, ok, color=color, lw=2, marker="o", ms=4, label=etiqueta)
ax.set_xlabel("training episodes"), ax.set_ylabel("greedy validation success")
ax.set_ylim(0, 105), ax.set_yticks([0, 25, 50, 75, 100], ["0 %", "25 %", "50 %", "75 %", "100 %"])
ax.yaxis.grid(True, color="#e6e5e0"), ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(frameon=False, loc="lower right", fontsize=11)
ax.set_title("Session 1 · learning curves (100 validation positions)", loc="left", fontsize=12, fontweight="bold")
fig.savefig(Path(__file__).with_name("figuras") / "sesion1_curvas.png", dpi=200, bbox_inches="tight", facecolor="white")
