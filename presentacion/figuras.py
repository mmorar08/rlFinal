"""Figuras de la presentación (a partir de resultados/ y presentacion/datos.npz).

    uv run python presentacion/datos.py      # una vez (≈ 3 min)
    uv run python presentacion/figuras.py
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from caracteristicas import ALCANCE, DIRECCIONES, distancia_rayo  # noqa: E402
from env import DELIVERY_AREA, FIXED_OBJECTS, SHELVES, is_collision  # noqa: E402
from recompensa import distancia_restante  # noqa: E402

OUT = Path(__file__).with_name("figuras")
OUT.mkdir(exist_ok=True)
D = np.load(Path(__file__).with_name("datos.npz"), allow_pickle=True)

AZUL, NARANJA, AQUA, AMARILLO = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
TEXTO, TEXTO2, GRIS, REJILLA = "#0b0b0b", "#52514e", "#a9a8a2", "#e6e5e0"
ESTANTE, ZONA = "#8c8b85", "#cfe9dc"
plt.rcParams.update({
    "font.family": "Helvetica", "font.size": 13, "axes.edgecolor": GRIS,
    "axes.labelcolor": TEXTO2, "xtick.color": TEXTO2, "ytick.color": TEXTO2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 15,
    "axes.titleweight": "bold", "axes.titlecolor": TEXTO, "legend.frameon": False,
})


def almacen(ax, objetos=FIXED_OBJECTS, numeros=True):
    ax.set_xlim(0, 10), ax.set_ylim(0, 10), ax.set_aspect("equal")
    ax.set_xticks([]), ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True), s.set_color(TEXTO2), s.set_linewidth(2)
    dx, dy, dw, dh = DELIVERY_AREA
    ax.add_patch(Rectangle((dx, dy), dw, dh, color=ZONA, zorder=0))
    for sx, sy, sw, sh in SHELVES:
        ax.add_patch(Rectangle((sx, sy), sw, sh, color=ESTANTE, zorder=1))
    for k, o in enumerate(objetos or []):
        ax.add_patch(Circle(o, 0.2, color=TEXTO2, zorder=3))
        if numeros:
            ax.text(o[0] + 0.35, o[1], str(k + 1), va="center", color=TEXTO2, fontsize=12)


def guarda(fig, nombre):
    fig.savefig(OUT / nombre, dpi=200, bbox_inches="tight", transparent=False, facecolor="white")
    plt.close(fig)


# 1 · El almacén y los tres entornos ------------------------------------------
fig, axs = plt.subplots(1, 3, figsize=(15, 5.4))
titulos = ["Entorno 1 · coger", "Entorno 2 · coger y entregar", "Entorno 3 · objetos aleatorios"]
for e, (ax, t) in enumerate(zip(axs, titulos), 1):
    almacen(ax, None if e == 3 else FIXED_OBJECTS)
    ax.set_title(t, loc="left")
    if e > 1:
        ax.text(5, 9.5, "zona de entrega", ha="center", va="center", color=TEXTO2, fontsize=12)
    if e == 3:
        for sx, sy, sw, sh in SHELVES:
            for f in (0.25, 0.75):
                ax.plot([sx + f * sw] * 2, [sy + 0.5, sy + sh - 0.5], color=TEXTO2, lw=5,
                        alpha=0.35, solid_capstyle="round", zorder=2)
        ax.text(5.0, 7.9, "cada objeto aparece en un punto\nal azar de su franja", fontsize=11,
                color=TEXTO2, ha="center")
    ax.add_patch(Circle((7.0, 7.2), 0.2, color=NARANJA, zorder=4))
    ax.text(7.35, 7.2, "agente", va="center", color=TEXTO2, fontsize=12)
guarda(fig, "almacen.png")

# 2 · Características x(s) ------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.4, 6.4))
almacen(ax)
ag = np.array([3.4, 4.2])
for (ux, uy) in DIRECCIONES:
    d = distancia_rayo(*ag, (ux, uy))
    ax.annotate("", ag + np.array([ux, uy]) * d, ag, arrowprops=dict(arrowstyle="-|>", color=AQUA, lw=2))
ax.text(ag[0] + 0.15, 6.9, "rayos: espacio libre\nen cada dirección", color=TEXTO, fontsize=12, ha="left")
obj = np.array(FIXED_OBJECTS[0])
ax.annotate("", obj + (ag - obj) / np.linalg.norm(ag - obj) * 0.25, ag,
            arrowprops=dict(arrowstyle="-|>", color=AZUL, lw=2.5))
ax.text(3.55, 3.0, "vector al\nobjetivo", color=TEXTO, fontsize=12, ha="left")
ax.add_patch(Circle(obj, ALCANCE, fill=False, ls="--", color=TEXTO2, lw=1.2))
ax.text(1.0, 1.75, "alcance 0,8 m", color=TEXTO2, fontsize=11, ha="center")
ax.add_patch(Circle(ag, 0.2, color=NARANJA, zorder=4))
guarda(fig, "caracteristicas.png")

# 3 · Potencial del shaping (entorno 2, sin objeto) ----------------------------
xs = np.linspace(0.05, 9.95, 200)
X, Y = np.meshgrid(xs, xs)
phi = np.full(X.shape, np.nan)
for i in range(len(xs)):
    for j in range(len(xs)):
        if not is_collision(X[i, j], Y[i, j]):
            o = np.zeros(11)
            o[0:2] = X[i, j], Y[i, j]
            o[2:8] = np.ravel(FIXED_OBJECTS)
            phi[i, j] = -distancia_restante(o)
fig, ax = plt.subplots(figsize=(7.4, 6.2))
im = ax.imshow(phi, origin="lower", extent=(0, 10, 0, 10), cmap="Blues", zorder=0)
almacen(ax)
ax.patches[0].set_alpha(0.0)
cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
cb.set_label("Φ(s) = −distancia restante (m)")
cb.outline.set_visible(False)
ax.set_title("Más oscuro = más cerca de terminar", loc="left")
guarda(fig, "potencial.png")

# 4 · Lo que no funcionó (entorno 1, validación greedy en 100 posiciones) ------
etiquetas = ["Coste por paso −0,01", "Shaping con γ = 0,99", "Sin guardar la mejor validación",
             "Versión final"]
valores = [53, 28, 88, 99]
fig, ax = plt.subplots(figsize=(7.2, 4.2))
colores = [GRIS, GRIS, GRIS, AZUL]
y = np.arange(len(valores))[::-1]
ax.barh(y, valores, color=colores, height=0.55)
for yi, v in zip(y, valores):
    ax.text(v + 1.5, yi, f"{v} %", va="center", color=TEXTO, fontsize=14, fontweight="bold")
ax.set_yticks(y, etiquetas, fontsize=13)
ax.set_xlim(0, 110), ax.set_xticks([0, 25, 50, 75, 100], ["0 %", "25 %", "50 %", "75 %", "100 %"])
ax.tick_params(axis="y", length=0)
ax.xaxis.grid(True, color=REJILLA), ax.set_axisbelow(True)
ax.set_title("Entorno 1 · éxito de la política greedy", loc="left")
guarda(fig, "fallidos.png")

# 5 · Curvas de entrenamiento -------------------------------------------------
fig, axs = plt.subplots(1, 3, figsize=(12.5, 4.2), sharey=True)
for e, ax in enumerate(axs, 1):
    h = np.load(RAIZ / f"resultados/e{e}/historial.npz", allow_pickle=True)
    fin, exito = h["paso_fin"], (h["finales"] == "exito").astype(float)
    w = 100
    mm = np.convolve(exito, np.ones(w) / w, "valid")
    ax.plot(fin[w - 1:] / 1000, 100 * mm, color=NARANJA, lw=2, label="entrenamiento (ε-greedy)")
    v = h["validacion"]
    ax.plot(v[:, 0] / 1000, 100 * v[:, 1], color=AZUL, lw=2, marker="o", ms=6, label="validación (greedy)")
    total = fin[-1]
    ax.axvline(total * 0.5 / 1000, color=GRIS, ls=":", lw=1.5)
    ax.text(total * 0.5 / 1000, 4, " ε llega a 0,05", color=TEXTO2, fontsize=11)
    m = h["mejor"]
    ax.plot(m[0] / 1000, 100 * m[1], marker="*", ms=18, color=AZUL, mec="white", zorder=5)
    ax.set_title(f"Entorno {e}", loc="left")
    ax.set_xlabel("miles de pasos de entrenamiento")
    ax.set_ylim(0, 105), ax.yaxis.grid(True, color=REJILLA), ax.set_axisbelow(True)
axs[0].set_yticks([0, 25, 50, 75, 100], ["0 %", "25 %", "50 %", "75 %", "100 %"])
axs[0].set_ylabel("episodios con éxito")
handles, labels = axs[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper right", ncol=2, bbox_to_anchor=(1.0, 1.08), fontsize=13)
guarda(fig, "curvas.png")

# 6 · Pasos de más respecto al óptimo -----------------------------------------
fig, ax = plt.subplots(figsize=(8.6, 3.0))
cats = ["camino óptimo", "+1 o +2 pasos", "+3 pasos o más", "no termina / choca"]
col = ["#1c5aa3", "#6ea3e3", "#bcd4f2", GRIS]
for k, e in enumerate((3, 2, 1)):
    f, p, o = D[f"e{e}_finales"], D[f"e{e}_pasos"], D[f"e{e}_optimos"]
    ok = f == "exito"
    ex = p - o
    partes = [np.mean(ok & (ex == 0)), np.mean(ok & (ex >= 1) & (ex <= 2)), np.mean(ok & (ex >= 3)), np.mean(~ok)]
    izq = 0
    for c, (val, color) in enumerate(zip(partes, col)):
        ax.barh(k, 100 * val, left=izq, color=color, height=0.6, edgecolor="white", linewidth=2,
                label=cats[c] if k == 0 else None)
        if val > 0.06:
            ax.text(izq + 50 * val, k, f"{100 * val:.0f} %", ha="center", va="center",
                    color="white" if c == 0 else TEXTO, fontsize=13, fontweight="bold")
        izq += 100 * val
ax.set_yticks([0, 1, 2], ["Entorno 3", "Entorno 2", "Entorno 1"])
ax.set_xlim(0, 100), ax.set_xticks([])
for s in ("left", "bottom"):
    ax.spines[s].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.legend(ncol=4, loc="upper left", bbox_to_anchor=(-0.02, 1.25), fontsize=11.5, handlelength=1.2, columnspacing=1.2)
guarda(fig, "pasos.png")

# 7 · Trayectorias de la política greedy --------------------------------------
fig, axs = plt.subplots(1, 3, figsize=(15, 5.4))
elegidos = {1: [0, 3, 7, 12, 21, 30], 2: [0, 4, 9, 15], 3: [1, 5, 8]}
for e, ax in enumerate(axs, 1):
    almacen(ax, None if e == 3 else FIXED_OBJECTS, numeros=False)
    for k in elegidos[e]:
        t = D[f"e{e}_tray"][k]
        lleva = t[:, 2] > 0.5
        if e == 3:
            for o in D["e3_objetos"][k]:
                ax.add_patch(Circle(o, 0.12, color=TEXTO2, alpha=0.5, zorder=2))
        idx = np.argmax(lleva) if lleva.any() else len(t)
        ax.plot(t[: idx + 1, 0], t[: idx + 1, 1], color=AZUL, lw=2, zorder=3)
        if lleva.any():
            ax.plot(t[idx:, 0], t[idx:, 1], color=NARANJA, lw=2, zorder=3)
        ax.plot(*t[0, :2], "o", color=AZUL, ms=8, mec="white", zorder=4)
    ax.set_title(f"Entorno {e}", loc="left")
axs[0].plot([], [], color=AZUL, lw=2, label="va a por el objeto")
axs[0].plot([], [], color=NARANJA, lw=2, label="lo lleva a la zona")
fig.legend(loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.04), fontsize=13)
guarda(fig, "trayectorias.png")

# 8 · Dónde falla (entorno 1) -------------------------------------------------
fig, ax = plt.subplots(figsize=(6.4, 6.4))
almacen(ax)
f = D["e1_finales"]
fallos = np.where(f != "exito")[0]
p0 = D["posiciones"]
ax.plot(p0[f == "exito", 0], p0[f == "exito", 1], ".", color=AZUL, ms=4, alpha=0.35)
ax.plot(p0[fallos, 0], p0[fallos, 1], "X", color=NARANJA, ms=11, mec="white")
t = D["e1_tray"][fallos[0]]
ax.plot(t[:60, 0], t[:60, 1], color=NARANJA, lw=1.5, alpha=0.8)
ax.set_title("Entorno 1 · inicios que fallan (cruces)", loc="left")
guarda(fig, "fallos_e1.png")
print("fallos e1 (inicio, final):", [(tuple(np.round(p0[i], 2)), f[i]) for i in fallos])
for e in (2, 3):
    ff = D[f"e{e}_finales"]
    print(f"fallos e{e}:", [(tuple(np.round(p0[i], 2)), ff[i]) for i in np.where(ff != "exito")[0]])
print("figuras en", OUT)
