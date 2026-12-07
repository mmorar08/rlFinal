"""Deep Q-Network (Proyecto final · RL IMAT).

Traducción del pseudocódigo de DQN (Mnih et al., 2015) con dos extensiones
opcionales vistas en clase:

* Double DQN (van Hasselt et al., 2016): reduce el sesgo de sobreestimación
  del ``max``.
* Retornos de n pasos: el target usa n recompensas reales antes de hacer
  bootstrap. Es la versión "hacia delante" de las trazas de elegibilidad
  (n-step TD, Sutton & Barto cap. 7 y 12) y es compatible con experience
  replay, cosa que las trazas hacia atrás no son.

Pseudocódigo (DQN con experience replay y red objetivo):

    Inicializa la memoria de repetición D con capacidad N
    Inicializa q̂(s, a; θ) con pesos aleatorios y la red objetivo θ⁻ <- θ
    para cada episodio:
        s <- reset()
        repetir:
            a <- epsilon-greedy sobre q̂(s, ·; θ)
            s', r, terminal <- step(a)
            guarda (s, a, r, s', terminal) en D
            muestrea un minibatch de D
            y_j = r_j                                   si s'_j es terminal
            y_j = r_j + γ max_a' q̂(s'_j, a'; θ⁻)        en otro caso
            paso de descenso de gradiente sobre (y_j - q̂(s_j, a_j; θ))²
            cada C pasos: θ⁻ <- θ
            s <- s'

Este fichero no depende de la recompensa ni de las características: solo de
su dimensión y del número de acciones.
"""

from __future__ import annotations

from collections import deque

import numpy as np
import torch
from torch import nn


# --------------------------------------------------------------------------
# Red que aproxima q̂(s, ·; θ): una salida por acción
# --------------------------------------------------------------------------
class RedQ(nn.Module):
    """Perceptrón multicapa: x(s) -> [q̂(s, a_0), ..., q̂(s, a_{k-1})]."""

    def __init__(self, dim_entrada, num_acciones, ocultas=(128, 128)):
        super().__init__()
        capas, d = [], dim_entrada
        for h in ocultas:
            capas += [nn.Linear(d, h), nn.ReLU()]
            d = h
        capas.append(nn.Linear(d, num_acciones))
        self.red = nn.Sequential(*capas)

    def forward(self, x):
        return self.red(x)


# --------------------------------------------------------------------------
# Memoria de repetición (experience replay)
# --------------------------------------------------------------------------
class MemoriaRepeticion:
    """Buffer circular de transiciones ``(s, a, R, s', terminal, γ^n)``.

    Se guarda el descuento de cada transición (``γ^k``) porque con retornos de
    n pasos las transiciones del final del episodio tienen menos de n pasos.
    """

    def __init__(self, capacidad, dim_estado, rng):
        self.capacidad = int(capacidad)
        self.rng = rng
        self.s = np.zeros((self.capacidad, dim_estado), dtype=np.float32)
        self.a = np.zeros(self.capacidad, dtype=np.int64)
        self.r = np.zeros(self.capacidad, dtype=np.float32)
        self.s2 = np.zeros((self.capacidad, dim_estado), dtype=np.float32)
        self.terminal = np.zeros(self.capacidad, dtype=np.float32)
        self.descuento = np.zeros(self.capacidad, dtype=np.float32)
        self.indice = 0
        self.tamano = 0

    def guarda(self, s, a, r, s2, terminal, descuento):
        i = self.indice
        self.s[i], self.a[i], self.r[i] = s, a, r
        self.s2[i], self.terminal[i], self.descuento[i] = s2, terminal, descuento
        self.indice = (i + 1) % self.capacidad
        self.tamano = min(self.tamano + 1, self.capacidad)

    def muestrea(self, n):
        idx = self.rng.integers(0, self.tamano, size=n)
        return (
            torch.from_numpy(self.s[idx]),
            torch.from_numpy(self.a[idx]),
            torch.from_numpy(self.r[idx]),
            torch.from_numpy(self.s2[idx]),
            torch.from_numpy(self.terminal[idx]),
            torch.from_numpy(self.descuento[idx]),
        )

    def __len__(self):
        return self.tamano


class AcumuladorNPasos:
    """Convierte transiciones de 1 paso en transiciones de n pasos.

    Con n = 1 es DQN normal. Con n > 1 guarda
    ``(s_t, a_t, r_{t+1} + γ r_{t+2} + ... + γ^{n-1} r_{t+n}, s_{t+n}, ...)``.

    Al acabar el episodio se vacía: las transiciones que quedan tienen menos de
    n recompensas. Si el episodio acaba por ``terminated``, s' es terminal (no
    hay bootstrap); si acaba por ``truncated``, sí lo hay.
    """

    def __init__(self, n, gamma):
        self.n, self.gamma = int(n), float(gamma)
        self.cola = deque()

    def _emite(self, s2, terminal):
        R = sum(self.gamma**k * r for k, (_, _, r) in enumerate(self.cola))
        s, a, _ = self.cola.popleft()
        k = len(self.cola) + 1  # recompensas acumuladas
        return (s, a, R, s2, float(terminal), self.gamma**k)

    def anade(self, s, a, r, s2, terminated, truncated):
        """Devuelve la lista de transiciones listas para la memoria."""
        self.cola.append((s, a, r))
        listas = []
        if terminated or truncated:
            while self.cola:
                listas.append(self._emite(s2, terminated))
        elif len(self.cola) == self.n:
            listas.append(self._emite(s2, False))
        return listas


# --------------------------------------------------------------------------
# Agente DQN
# --------------------------------------------------------------------------
class AgenteDQN:
    """Red online θ, red objetivo θ⁻, memoria y regla de actualización.

    Args:
        dim_estado (int): dimensión de x(s).
        num_acciones (int): acciones del entorno (5 en el entorno 1, 6 en 2 y 3).
        gamma (float): factor de descuento.
        lr (float): tasa de aprendizaje de Adam.
        tam_batch (int): tamaño del minibatch.
        capacidad (int): tamaño de la memoria de repetición.
        actualiza_objetivo (int): C, cada cuántos pasos de gradiente θ⁻ <- θ.
        double (bool): usar el target de Double DQN.
        ocultas (tuple[int]): neuronas de las capas ocultas.
        seed (int): semilla de la red y del muestreo.
    """

    def __init__(
        self,
        dim_estado,
        num_acciones,
        gamma=0.99,
        lr=5e-4,
        tam_batch=64,
        capacidad=100_000,
        actualiza_objetivo=1000,
        double=True,
        ocultas=(128, 128),
        seed=0,
    ):
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.num_acciones = int(num_acciones)
        self.gamma = float(gamma)
        self.tam_batch = int(tam_batch)
        self.actualiza_objetivo = int(actualiza_objetivo)
        self.double = bool(double)
        self.config = dict(dim_estado=dim_estado, num_acciones=num_acciones,
                           ocultas=tuple(ocultas))

        self.q = RedQ(dim_estado, num_acciones, ocultas)
        self.q_objetivo = RedQ(dim_estado, num_acciones, ocultas)
        self.q_objetivo.load_state_dict(self.q.state_dict())
        self.q_objetivo.eval()
        self.optimizador = torch.optim.Adam(self.q.parameters(), lr=lr)
        self.memoria = MemoriaRepeticion(capacidad, dim_estado, self.rng)
        self.pasos_gradiente = 0

    # ------------------------------------------------------------ política
    def valores_q(self, x) -> np.ndarray:
        with torch.no_grad():
            return self.q(torch.as_tensor(x, dtype=torch.float32)[None])[0].numpy()

    def accion_greedy(self, x) -> int:
        return int(np.argmax(self.valores_q(x)))

    def epsilon_greedy(self, x, epsilon) -> int:
        if self.rng.random() < epsilon:
            return int(self.rng.integers(self.num_acciones))
        return self.accion_greedy(x)

    # ------------------------------------------------------- aprendizaje
    def aprende(self) -> float | None:
        """Un paso de gradiente sobre un minibatch. Devuelve la pérdida."""
        if len(self.memoria) < self.tam_batch:
            return None
        s, a, r, s2, terminal, descuento = self.memoria.muestrea(self.tam_batch)

        # q̂(s_j, a_j; θ)
        q_sa = self.q(s).gather(1, a[:, None])[:, 0]

        # Target y_j (sin gradiente: semi-gradiente, como en SARSA/Q-learning)
        with torch.no_grad():
            if self.double:
                # La red online ELIGE la acción, la red objetivo la EVALÚA
                a2 = self.q(s2).argmax(dim=1, keepdim=True)
                q_s2 = self.q_objetivo(s2).gather(1, a2)[:, 0]
            else:
                q_s2 = self.q_objetivo(s2).max(dim=1).values
            y = r + descuento * (1.0 - terminal) * q_s2

        # Pérdida de Huber: cuadrática con errores pequeños, lineal con grandes
        perdida = nn.functional.smooth_l1_loss(q_sa, y)
        self.optimizador.zero_grad()
        perdida.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), 10.0)
        self.optimizador.step()

        self.pasos_gradiente += 1
        if self.pasos_gradiente % self.actualiza_objetivo == 0:
            self.q_objetivo.load_state_dict(self.q.state_dict())
        return float(perdida.item())

    # ------------------------------------------------------- persistencia
    def guarda(self, ruta, **metadatos):
        torch.save({"pesos": self.q.state_dict(), "config": self.config,
                    "metadatos": metadatos}, ruta)

    def guarda_npz(self, ruta):
        """Pesos en .npz (formato de la entrega): una matriz por capa + la forma de la red."""
        pesos = {k: v.cpu().numpy() for k, v in self.q.state_dict().items()}
        np.savez(ruta, dim_estado=self.config["dim_estado"],
                 num_acciones=self.config["num_acciones"],
                 ocultas=np.array(self.config["ocultas"]), **pesos)

    @classmethod
    def carga(cls, ruta):
        """Carga un agente guardado con ``guarda`` (.pt) o con ``guarda_npz`` (.npz)."""
        if str(ruta).endswith(".npz"):
            z = np.load(ruta)
            datos = {"config": dict(dim_estado=int(z["dim_estado"]),
                                    num_acciones=int(z["num_acciones"]),
                                    ocultas=tuple(int(n) for n in z["ocultas"])),
                     "pesos": {k: torch.from_numpy(z[k]) for k in z.files
                               if k.startswith("red.")}}
        else:
            datos = torch.load(ruta, weights_only=False)
        c = datos["config"]
        agente = cls(c["dim_estado"], c["num_acciones"], ocultas=c["ocultas"])
        agente.q.load_state_dict(datos["pesos"])
        agente.q_objetivo.load_state_dict(datos["pesos"])
        return agente
