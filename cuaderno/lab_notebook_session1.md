# Lab notebook · Lab 3 · Session 1 (navigation with tile coding)

Group 2: Marcos Morán and Alejandro Camahort.

> The handout asks us to record everything, including the preparatory work: designs, experiments (also the ones
> that did not work) and results.

## 1. Preparatory work: area of influence

Point (5, 7.5), except in `pared.png` (4.6, 3). d = n·(nx+1)·(ny+1).

| Figure    | n_tiles | Tilings | Offset     | d    | Tile (m) | Area (m²) | Observations |
|-----------|---------|---------|------------|------|----------|-----------|--------------|
| t1.png    | 10×10   | 1       | asymmetric | 121  | 1×1      | 1.0       | Tabular by cells: influence = 1 inside the tile and 0 outside. Sharp discontinuity at the edges |
| nt2.png   | 10×10   | 2       | asymmetric | 242  | 1×1      | 1.8       | Only 3 levels (0, ½, 1): very poor resolution |
| base.png  | 10×10   | 8       | asymmetric | 968  | 1×1      | 3.1       | Reference. Influence decreases with distance, almost isotropic |
| nt16.png  | 10×10   | 16      | asymmetric | 1936 | 1×1      | 3.4       | Almost the same area as with 8 tilings, but a smoother, finer profile |
| n4.png    | 4×4     | 8       | asymmetric | 200  | 2.5×2.5  | 18.9      | Huge generalization: it reaches the goal area and the central obstacle |
| n20.png   | 20×20   | 8       | asymmetric | 3528 | 0.5×0.5  | 0.8       | Very specific: it barely generalizes and needs much more experience |
| unif.png  | 10×10   | 8       | uniform    | 968  | 1×1      | 2.9       | Anisotropic shape, with diagonal artifacts (fig. 9.11 in S&B) |
| pared.png | 10×10   | 8       | asymmetric | 968  | 1×1      | 3.1       | The influence **crosses the obstacle**: what is learned on one side leaks to the other |

Conclusions (specificity vs generalization):

- **The tile size sets the reach of generalization** (≈ 2× the tile width in each direction). Large tiles
  generalize a lot (fast learning) but lose the ability to discriminate (resolution).
- **The number of tilings sets the resolution**, i.e. how finely two positions are told apart (≈ tile width / n).
  It barely changes the area of influence but makes the profile smoother. It costs more memory and computation.
- **The asymmetric offset (1, 3)** gives a more homogeneous generalization in every direction than the uniform
  one (1, 1), which biases it diagonally.
- **Risk in this environment**: the walls are 0.2 m wide. If the tiles are wider, the value "jumps" the wall:
  positions on both sides share weights although they are not connected, which causes value and policy errors
  near the obstacles (`pared.png`). Avoiding collisions needs fine resolution near the walls.
- Since `n` tiles are active, the effective step of an update at `s` is α·n times the TD error. That is why we use
  α = α₀ / n (S&B, eq. 9.19).

## 2. Reward design

Function (version 1, 2026-11-12):

| Situation                  | Reward |
|----------------------------|--------|
| Collision (wall/obstacle)  | −100   |
| Reaches the goal           | 0      |
| Normal step                | −1     |

Justification:

- **Shortest path**: each step costs −1, so the return of arriving in N steps is
  G = −(1 − γ^(N−1)) / (1 − γ) ≈ −(N−1), which grows as N decreases. γ < 1 reinforces the same thing.
- **Reaching the goal = 0**: no prize is needed; arriving is good because it stops the −1 drain.
- **No collisions**: the worst path (≤ 60 steps according to `evaluacion.py`) is worth
  G ≈ −(1 − 0.99^59)/0.01 ≈ −45. For crashing never to pay off, the collision must be < −45. With
  −100 = −1/(1−γ) it is also worse than wandering forever (bound −100), so crashing is always the worst option.
- **−5 for a collision was discarded**: from any point more than ~6 steps from the goal, crashing (−5) gave a
  higher return than arriving → the agent learns to crash.
- With q0 = 0 and rewards ≤ 0 the initialization is **optimistic** → it favours exploration.

### Ideas left for later (not tested in this session)

- Collision −50 / −200: with a large penalty the agent may take detours far from the walls (especially SARSA) →
  worse steps ranking. With a small penalty (> −45) we risk the agent crashing on purpose.
- Check whether a large penalty forces a smaller α (large TD errors).
- Potential-based reward shaping F = γΦ(s′) − Φ(s) (Ng et al., 1999), e.g. Φ = −distance to the goal. The
  Euclidean distance is misleading because of the obstacles. We used it in session 2 (see that notebook).
- Look at the value map (`--mapa`): it should look like a "funnel" towards the goal, with values ≈ −(steps left).

## 3. ε schedules

- SARSA: linear from 0.3 to 0 over the first 80 % of the episodes; the last 20 % with ε = 0 (pure greedy policy
  → SARSA learns the optimal deterministic policy, GLIE).
- Q-learning: linear from 0.3 to 0 over the first 30 % of the episodes (chosen in sweep 3, section 4).

Test of ε schedules for SARSA (10×10, 8 tilings, α = 0.1/8, γ = 0.99, 2000 ep., seed 0). Greedy validation on
100 positions:

| Schedule                     | 500 | 1000 | 1500 | 2000 | Outcomes at 2000 |
|------------------------------|-----|------|------|------|------------------|
| Fixed 0.1                    | 28% | 42%  | 63%  | 70%  | 70 goal, 30 not arrived |
| Exponential 0.3 → 0.001      | 27% | 42%  | 71%  | 70%  | 70 goal, 30 not arrived |
| **Linear 0.3 → 0 (80 %)**    | 26% | 55%  | 65%  | **75%** | 75 goal, 24 not arrived, 1 collision |

Almost all failures are **"not arrived"**: the greedy policy gets stuck in loops and almost never crashes. The
ε schedule has little influence; α and the tile coding probably matter more (sweeps in section 4).

## 4. Experiments

| # | Algorithm | α | n_tiles | Tilings | q0 | ε | Val. success | Mean steps | Notes |
|---|-----------|---|---------|---------|----|---|--------------|------------|-------|
| 1 | SARSA | 0.0125 (0.1/8) | 10×10 | 8 | 0 | linear 0.3→0 (80 %) | 75 % | 20.1 | 1 collision, 24 not arrived. Training: 99.5 % in the last 200. Figures `claude/figuras/sarsa_v1_*.png` |
| 2 | Q-learning | 0.0125 (0.1/8) | 10×10 | 8 | 0 | linear 0.3→0 (80 %) | 62 % | 17.7 | 1 collision, 37 not arrived. Training: 100 % in the last 200 (36.7 steps). Figures `claude/figuras/v1_*.png` |

**Exp. 1, observations:**
- The "not arrived" failures are concentrated **at the bottom** (y < 2.5) and on the right strip: the area
  farthest from the goal, which the value reaches by propagating backwards from the goal and where it has not
  converged yet (values ≈ −35/−40). There the policy forms loops (opposite arrows).
- **Training 99.5 % vs validation 75 %, both with ε = 0**: during training the agent keeps **learning within the
  episode**. If it enters a loop, every lap subtracts −1, the weights decrease and it eventually gets out. In
  validation the weights are frozen and the loop is endless.
- The curves are still rising at the end → not enough learning: try a larger α, larger tiles (more
  generalization) or more tilings.

### Sweep 1 · α (2026-11-17)

Fixed config.: 10×10, 8 tilings, γ = 0.99, q0 = 0, ε linear 0.3→0 (80 %), 2000 episodes. 3 seeds (0, 1, 2).
Greedy evaluation on the 100 validation positions **and on 1000 new positions** (seed 777), closer to the
leaderboard.

| α | α₀ = α·8 | SARSA val. (s0/s1/s2) | SARSA 1000 pos. (mean ± sd) | Q-learning val. | Q-learning 1000 pos. |
|---|---|---|---|---|---|
| 0.0125 | 0.1 | 75 / 80 / 73 | 832 ± 29 | 62 / 69 / 68 | 714 ± 36 |
| 0.025  | 0.2 | 97 / 97 / 97 | 981 ± 1  | 83 / 83 / 78 | 871 ± 14 |
| 0.05   | 0.4 | 99 / 100 / 100 | 987 ± 12 | 85 / 87 / 87 | 917 ± 7 |
| **0.1** | **0.8** | **99 / 100 / 100** | **997 ± 2** | **97 / 96 / 88** | **962 ± 7** |
| 0.2    | 1.6 | 0 / 0 / 2 | 0–38 (all collisions and loops) | diverges (ep. 203–241) | diverges |
| 0.4    | 3.2 | diverges (ep. 128–224) | diverges | diverges (ep. 316–443) | diverges |

Failures (1000 pos., sum over the 3 seeds):
- SARSA: "not arrived" 485 → 52 → 31 → **0** as α goes from 0.0125 to 0.1. Collisions 19 → 5 → 9 → 10 (always few).
- Q-learning: "not arrived" 847 → 385 → 240 → 111. Collisions ≤ 8.

Steps: the mean rises with α (≈ 20 → 23.5) only because **farther positions now arrive**. On the 901 positions
that all agents with α = 0.1 reach: SARSA 22.5–22.8 and Q-learning 22.4–22.6 (almost equal). On common positions,
SARSA lengthens the path slightly as α grows (17.6 → 18.0); Q-learning does not change (≈ 15.5).

**Conclusions:**
- The hypothesis holds: with α₀ = 0.1 learning was too slow. The value did not reach the far area and loops
  appeared. They disappear as α increases.
- **Cliff between α₀ = 0.8 and 1.6.** With tile coding, one update moves q̂(S,A) by α·n·δ = α₀·δ. With α₀ > 1 it
  **overshoots the target**, and together with bootstrapping the error grows episode after episode →
  divergence. Theory predicts it (S&B eq. 9.19): α₀ ≤ 1.
- Q-learning gets closer to the cliff. With α₀ = 0.8 its validation curve stalls at ≈ 17–22 % between episodes
  400 and 1200 and only recovers when ε → 0 (off-policy instability, deadly triad). SARSA with α₀ = 0.8 is stable.
- The difference SARSA > Q-learning holds with 3 seeds: it was not noise.
- Next: try α₀ between 0.8 and 1.6 (e.g. 1.0 and 1.2) and move to the tile sweep with α ≈ 0.1 as reference
  (sweep 2).

### Sweep 2 · Extreme values (2026-11-17)

Evaluation on 1000 positions (seed 777). **Extra steps** = steps − shortest path, computed with BFS on the 0.25 m
step grid (max 57, mean 23.0). It is metric 2 of the leaderboard. Format: arrivals (collisions, not arrived, extra
steps) per seed.

**A · α at the limit** (10×10, 8 tilings):

| α₀ | SARSA | Q-learning |
|---|---|---|
| 0.8 | 994 / 997 / 999 (extra 0.4–0.8) | 964 / 969 / 952 (extra 0.4–0.5) |
| 1.0 | **992 / 1000 / 996** (extra 0.4–2.2) | **0 / 0 / 0** (all loops) |
| 1.2 | 2 / 0 / 0 (collisions and loops) | 4 / 23 / 52 |

→ SARSA holds up to α₀ = 1; Q-learning already breaks at α₀ = 1. The theoretical limit α₀ ≤ 1 holds. Q-learning
(off-policy) is more fragile.

**B · Extreme tile coding** (α₀ = 0.8, α = 0.8/tilings, seeds 0 and 1):

| n_tiles | Tilings | SARSA arrivals | SARSA extra | Q-l. arrivals | Q-l. extra |
|---|---|---|---|---|---|
| 4×4 | 8 | 982 / 982 (18 coll.) | 0.2–0.3 | 990 / 986 (10–14 coll.) | 0.4–0.6 |
| 4×4 | 16 | 986 / 989 (11–14 coll.) | 0.2–0.5 | 989 / 992 | 0.2 |
| 4×4 | 32 | 990 / 993 (7–10 coll.) | 0.1–1.0 | 992 / 990 | 0.2 |
| 6×6 | 8 | 999 / 988 | 0.2–0.6 | 990 / **996** | 0.5 |
| 6×6 | 16 | 997 / 991 | 0.8 | 996 / 975 | 0.3 |
| 6×6 | 32 | 997 / 986 | 0.8 | 969 / 989 | 0.2–0.4 |
| 8×8 | 8 | 999 / 995 | 0.6–0.9 | **995 / 991** | 0.4 |
| **8×8** | **16** | **1000 / 1000** (0 coll.) | 0.6–1.0 | 980 / 982 | 0.2–0.4 |
| 8×8 | 32 | 999 / 1000 | 0.7–0.9 | 978 / 978 | 0.1–0.4 |
| 10×10 | 8 | 994 / 997 / 999 | 0.4–0.8 | 964 / 969 / 952 | 0.4–0.5 |
| 12×12 | 8–32 | 995–999 | 1.0–1.5 | 914–963 | 0.2–1.0 |
| 16×16 | 8–32 | 986–993 | 0.9–1.7 | 861–900 | 0.3–0.5 |
| 20×20 | 8–32 | 961–975 | 1.1–1.6 | 784–839 | 0.3–0.4 |

**Conclusions:**
- **The tile size matters much more than the number of tilings.** Changing the tilings (8 → 32) barely moves the
  results.
- **Large tiles (4×4) → collisions** (7–18 out of 1000): the value jumps the 0.2 m walls (`pared.png`). But they
  **do not take detours**: extra steps ≈ 0.2.
- **Small tiles (≥ 12×12) → loops** ("not arrived"): there is no time to propagate the value in 2000 episodes.
  Q-learning suffers much more (20×20: ~800 arrivals).
- **Sweet spot: tiles of 1.25–1.7 m (6×6 to 8×8).** SARSA 8×8×16 arrives **1000/1000 with both seeds and 0
  collisions**. Q-learning 8×8×8 and 6×6×8 reach 991–996 (previously 962).
- **Q-learning gives shorter paths than SARSA** (extra ≈ 0.2–0.5 vs 0.6–1.5). It is the *cliff walking* effect:
  SARSA learns about its ε-greedy policy and keeps away from the walls; Q-learning learns the greedy policy and
  goes close to them.
- For the leaderboard: SARSA for the arrivals ranking and Q-learning for the steps ranking.

### Sweep 3 · ε schedule in Q-learning

Q-learning 8×8, 8 tilings, α = 0.1, 2000 episodes; only the ε schedule changes. 3 seeds, greedy evaluation on
1000 positions (seed 777); "extra" = extra steps over the shortest path (BFS), in the episodes that arrive.
Script: `claude/barrido_eps.py . fraccion`. The results of the first run were not written down: it was repeated
on 2026-12-08 with the same code.

| ε schedule | Arrivals (s0 / s1 / s2) | Mean | Collisions (total) | Mean extra |
|---|---|---|---|---|
| 0.3 → 0 over 80 % (base) | 995 / 991 / 982 | 989.3 | 6 | 0.45 |
| 0.3 → 0 over 60 % | 993 / 986 / 991 | 990.0 | 4 | 0.30 |
| 0.3 → 0 over 50 % | 986 / 999 / 995 | 993.3 | 2 | 0.22 |
| 0.3 → 0 over 40 % | 986 / 1000 / 990 | 992.0 | 3 | 0.34 |
| **0.3 → 0 over 30 %** | **997 / 992 / 995** | **994.7** | **2** | **0.21** |
| 0.1 → 0 over 50 % | 989 / 989 / 991 | 989.7 | 4 | 0.29 |

**Conclusion:** Q-learning benefits from stopping exploration earlier. With ε reaching 0 at 30 % (episode 600) it
arrives more often and with half the extra steps of the 80 % schedule. Q-learning learns the greedy policy even
while it explores, so it does not need a long exploration phase; more greedy episodes refine the paths. The
differences between seeds (up to 14 arrivals) are of the same order as between schedules: 30 % is the best on
average, not in every seed. We chose 0.3 → 0 over 30 % for the submitted Q-learning agent.

## 5. SARSA vs Q-learning comparison

**First comparison (exp. 1 and 2: same config., seed 0)**

| | SARSA | Q-learning |
|---|---|---|
| Greedy validation | **75 %** | 62 % |
| Mean steps of the arrivals | 20.1 | 17.7 (*not comparable*: mean over a different subset of positions, closer ones) |
| Mean return while training | −68.8 | −72.8 |
| Total experience steps | 96,992 | 103,234 |
| Failures | almost all "not arrived" (loops) | same, more on the right strip and at the top right |

- During the 80 % with ε > 0, Q-learning has a worse training return, as theory predicts (it learns the greedy
  policy, not the one it follows).
- With ε = 0 (last 20 %), both are almost the same algorithm: SARSA's greedy A′ matches Q-learning's `max`
  except for ties.
- **Only one seed**: the 13 % difference may be noise. To conclude, repeat with several seeds (done in sweeps 1–3).

## 6. Submitted agents

Configurations chosen from the sweeps in section 4 (γ = 0.99, 2000 episodes, collision −100, step −1). Weights in
`sesion1/entrega/` and training output in `log_sarsa.txt` and `log_q.txt`.

| | SARSA (`G2_sarsa.npz`) | Q-learning (`G2_q_learning.npz`) |
|---|---|---|
| Tile coding | 8×8 tiles, 16 tilings (d = 1296) | 8×8 tiles, 8 tilings (d = 648) |
| α | 0.05 | 0.1 |
| ε | linear 0.3 → 0 over 80 % | linear 0.3 → 0 over 30 % |
| Training | 70,852 steps, 11 s; last 200 episodes: 99 % success, 23.9 steps | 72,359 steps, 12 s; last 200: 100 %, 23.5 steps |
| Greedy validation (100 pos.) | 100 / 100, 25.6 steps | 100 / 100, 24.8 steps |
| Evaluation (1000 pos., seed 777) | **100 %**, 24.0 steps | **99.7 %**, 23.1 steps |

SARSA for the arrivals ranking and Q-learning for the steps ranking, as concluded in sweep 2; the ε of Q-learning
comes from sweep 3.
