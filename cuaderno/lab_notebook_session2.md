# Lab notebook · Lab 3 · Session 2 (warehouse)

Group 2: Marcos Morán and Alejandro Camahort. It covers the work from 20/11 to 04/12/2026, based on the group's
change log (`REGISTRO.md`), the training logs, the comments in `recompensa.py` and the evaluations. "100 pos."
figures: evaluation in `main.py` (100 positions, seed 2627). "1000 pos." figures: `presentacion/datos.py`
(seed 777).

## 1. Environment analysis (before training)

- Actions 0–3 move 0.25 m, 4 pick up, 5 drop (it does not exist in environment 1). An object can be picked up
  within 0.8 m of the agent's centre, from either side of the shelf. Dropping outside the zone ends in failure.
- Observation of 11 unnormalized values; `collision` and `delivery` are only 1 at the end, so they are useless
  as inputs.
- Optimal steps (BFS on the 0.25 m grid, 200 starts, including pick-up and drop): mean 12.7 / 37.8 / 34.2.
- Random policy (3000 episodes, cut at 500 steps): ≈ 9 % success in environment 1 and **0 deliveries** in 2 and
  3. Conclusion: exploration is the main difficulty.

## 2. State design: x(s) with 15 features (`caracteristicas.py`)

Normalized position (2), carrying an object (1), vector to the current target (2) and its distance (1) — the
target is the nearest object or the zone, depending on the phase —, can pick up (1), in the zone (1), 4 free-space
rays (clipped at 3 m) and distance to each object (3). Everything in [−1, 1].

- Vector **relative to the agent**: "go towards the target" is represented the same way even if the object moves
  (environment 3).
- Rays: the failure of session 1 was tiles crossing the shelves; the rays give the free space.
- "Can pick up" makes the 0.8 m threshold explicit.
- The image is not used (the handout forbids it).

## 3. Algorithm: our own DQN (`dqn.py`, `entrenamiento.py`)

Network 15 → 128 → 128 → |A| (ReLU), Adam 5·10⁻⁴, minibatch 64, Huber loss, gradient clipping at 10, replay of
100,000, target network copied every 1000 steps, Double DQN, γ = 0.99, ε linear from 1 to 0.05 over 50 % of the
steps, learning starts after 1000 steps. Greedy validation on 100 positions (seed 2628) every 5000 / 20,000 /
25,000 steps. A single agent per environment.

## 4. Reward design (`recompensa.py`)

- ±10 at the end (pick-up in 1, delivery in 2 and 3; collision or drop outside: −10).
- −0.1 per step and an extra −0.1 for picking up or dropping with no effect. +1 for picking up in 2 and 3 (once
  per episode).
- Potential-based shaping F = γ_s·Φ(s′) − Φ(s), Φ = −remaining distance, with γ_s = 1.

## 5. Experiments (one row per change, in order)

| # | Env. | Change | Result | Decision |
|---|---|---|---|---|
| 1 | 1 | Shaping with γ_s = γ = 0.99 | 93 % at 15k steps → **28 %** at 50k (72 % unfinished). Each step without progress gave +(1−γ)·d ≈ +0.05 at 5 m, more than the step cost: it oscillated far from the object | discarded |
| 2 | 1 | γ_s = 1 | A round trip adds 0 shaping | kept |
| 3 | 1 | Step cost −0.01 | **53 %** greedy (94 % with ε = 0.05): the Q-values of the actions were almost tied (≈ 0.1 over ≈ 11) → loops | discarded |
| 4 | 1 and 2 | Step cost −0.1 | Environment 1: 53 % → 88 % | kept |
| 5 | 1 and 2 | Keep the weights of the best validation | Environment 1: 88 % → 99 %; environment 2: 87 % → 99 % | kept |
| 6 | 2 and 3 | 3-step returns (n = 3) | The final reward propagates sooner | kept |

The logs and weights of the failed experiments are kept in the group's repository (`logs/fallidos/`,
`agentes/fallidos/`); they are not submitted.

## 6. Final agents (seed 0)

| Env. | Steps · episodes | Time | Best validation | 100 pos. | 1000 pos. (success · collisions · steps / optimal) |
|---|---|---|---|---|---|
| 1 | 60k · 2608 | 10 min | step 60,000 (98 %) | 99 % | 97.8 % · 0 % · 13.0 / 12.2 |
| 2 | 300k · 7509 | 38 min | step 200,000 (100 %) | 99 % | 99.1 % · 0 % · 38.0 / 37.3 |
| 3 | 500k · 13,498 | 56 min | step 500,000 (99 %) | 97 % | 98.8 % · 0.1 % · 35.3 / 34.9 |

- Environments 2 and 3: the first success arrives at steps 74,901 and 93,110 (exploration).
- Environment 1: validation drops to 13 % between 25,000 and 35,000 steps and recovers (DQN instability).
- Failures are 2-step loops of the greedy policy (next to the 0.8 m threshold or where two paths cost almost the
  same), not collisions.
- `e3` evaluated in environment 2: 99.2 % success and 0.5 % collisions (1000 pos.): it generalizes to fixed objects.
- Re-evaluated on Marcos's Mac (2026-11-27): same figures as on Alejandro's computer.

## 7. Submission

Weights in `.npz` (`G2_entornoN.npz`, one matrix per network layer), in the `pesos/` folder. From `codigo/` they
are loaded with `python main.py --entorno N --carga ../pesos/G2_entornoN.npz`; they give the same Q-values as the
original `.pt` files (difference 0).

## 8. Possible improvements

Repeat with 3 seeds (now only seed 0); prioritized replay, Dueling DQN and an anti-loop rule in evaluation.
