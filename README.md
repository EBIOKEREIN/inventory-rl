# Retail Inventory Replenishment as a Sequential Decision Problem

**Okerein Emmanuel Ebipade — Student ID 261267897**

This project frames daily inventory replenishment for a single product as a
Markov Decision Process and solves it with tabular Q-learning, measured against
two standard inventory heuristics. A DQN agent is included as an optional
extension. Everything runs and reproduces from one command in about a minute.

The short version of the result: a tuned **(s, S) rule is the best policy here**.
Q-learning learns the same structure on its own and gets to roughly 90% of it,
but never overtakes it, and both learning agents break down under a supply
disruption they were never trained on. That outcome is what the
[memo](MEMO.md) is built around — shadow the agent, don't deploy it.

```
$ python run_all.py          # ~1 min on a laptop; regenerates everything below
```

---

## 1. The MDP

A store reviews one SKU once a day and decides how much to reorder. Stock arrives
after a fixed lead time, demand is random and runs higher on weekends, anything
the store can't fill is lost, and holding stock costs money. The goal is profit
over a 90-day quarter — not service level.

| Element | Definition |
|---|---|
| State `s` | `(on_hand, pipeline, day_of_week)` — units on the shelf, units ordered but not yet arrived, and the weekday (weekends see more demand). |
| Action `a` | Order quantity `q ∈ {0, 4, 8, …, 40}` — 11 case-pack sizes. Every policy uses this same grid, so none of them gets a continuous-action advantage the others don't have. |
| Reward `r` | Period profit: `price·sales − (cost·q + K·[q>0]) − h·on_hand_end − g·lost`. See §2. |
| Transition | An order placed at *t* arrives at *t + L*. Demand `D ~ Poisson(λ)`, `λ_weekday = 6`, `λ_weekend = 13`. `sales = min(on_hand, D)`; leftover demand is lost. |
| Horizon | Episodic, `H = 90` periods (one quarter). |
| Guard-rail | Orders are clipped so `on_hand + pipeline + q ≤ capacity (50)`. The agent can't order past what the warehouse holds. |

Economics (the defaults in `InvConfig`): price 10, unit cost 4 (margin 6),
fixed order cost `K = 8`, holding `h = 1`/unit/period, goodwill penalty `g = 3`
per lost unit, lead time `L = 2`, capacity 50.

A few words on why the dynamics look like this:

Demand is lost rather than back-ordered, which is the normal retail case and the
harder one — a stockout is gone, so the agent has to plan across the lead time
instead of reacting after the fact.

The fixed order cost `K` is the choice that shapes everything else. Once placing
an order costs something regardless of size, ordering a few units every day is
wasteful, and the optimal policy stops being "top up to a target daily"
(base-stock) and becomes (s, S): let stock fall to a reorder point `s`, then jump
it back up to `S`. That gives a strong, well-understood baseline to hold the
learner against.

Weekend seasonality is in there on purpose. A single fixed (s, S) can't react to
the calendar; a context-aware learner can. That is the one place a learned policy
has room to win, and the evaluation checks whether it actually does.

---

## 2. Reward design

```
reward_t = price · sales
         − (unit_cost · q + K · 1[q > 0])     # variable + fixed ordering cost
         − holding_cost · on_hand_end          # capital tied up on the shelf
         − goodwill_penalty · lost_units       # ill-will beyond the lost margin
```

Three things about this are easy to get wrong, so they're worth being explicit
about:

There's no double-count on lost margin. Revenue only lands on actual sales, so a
lost sale already costs the store its margin. The `g` term is therefore goodwill
only — lost future business — not a second charge for the same margin.

The service target isn't a dial I set; it falls out of the costs. The newsvendor
critical ratio here is `9 / (9 + 1) = 0.9` (under-stocking costs margin 6 plus
goodwill 3; over-stocking costs roughly the holding cost of 1). So a policy that
maximises profit should serve about 90% of demand, and the tuned (s, S) lands at
0.91 without being told to.

Service level is not the objective, and the numbers make that concrete. The
Random policy posts the highest fill rate in the whole study (0.997) and one of
the lowest profits (1,423), because it just overstocks. Any reward built around
fill rate would have paid for exactly that waste. This is the same trap the
reward-hacking experiment in §6 walks into deliberately.

---

## 3. Baselines

The baselines live in `src/baselines.py`. Both heuristics are grid-tuned on the
training seeds, so the learner is being measured against good versions of them
rather than weak ones.

- **Random** — uniform over the action grid. A floor.
- **Base-stock `S`** — order up to `S` every period; ignores the fixed cost. Best
  tuned value: `S = 32`.
- **(s, S)** — if position `≤ s`, order up to `S`, otherwise don't order.
  Near-optimal once there's a fixed order cost. Best tuned value: `(24, 34)`.

---

## 4. The agents

### Tabular Q-learning (`src/q_learning.py`) — the main agent

I used tabular Q-learning because the value of this assignment is in the
reasoning, not the compute. A small table trains in seconds, reproduces exactly
from a seed, and — the part I cared about most — produces a policy you can read
off and plot directly, so you can check whether it found the structure theory
says is optimal.

The choices that mattered:

State is aggregated to `(inventory_position, is_weekend)`, where
`inventory_position = on_hand + pipeline`. Position is the classic sufficient
statistic for replenishment under a lead time (Scarf, 1960) — the right amount
to order depends on position, not on how it splits between on-hand and in-transit.
Keying on it gives the agent the correct inductive bias, drops the table to about
100 states, and lets the learned policy sit on the same axes as (s, S).
`is_weekend` is the only calendar feature that moves demand, so it stays; the rest
of the weekday index goes.

The learning rate is `α = 1/(N+1)^0.6` per state-action (Robbins–Monro). A
constant rate never stops bouncing on a noisy reward; the count-based schedule
lets the states that get visited settle down. This single change did most of the
work in turning a jagged order curve into a readable one.

Training uses exploring starts — each episode begins from a uniformly sampled
inventory position — so the low-stock reorder states actually get visited, which
on-policy trajectories almost never do on their own.

The reported policy is the checkpoint with the best held-out validation profit,
not the final one. That's ordinary early stopping, and it stops the grade from
depending on whichever noisy snapshot happens to land on the last episode.

`γ = 0.99`; ε decays from 1.0 to 0.05 over the first 60% of training.

### DQN (`src/dqn.py`) — optional extension

Same Gymnasium environment, a 64×64 MLP, 250k steps through Stable-Baselines3.
It's here to frame the problem for deep RL and to show that on a 100-state
problem the neural network buys nothing — it finishes last among the learners.
The trained model is saved to `results/dqn_model.zip`, so it doesn't need
retraining.

---

## 5. Results

### Learning curve
![learning curve](results/learning_curve.png)

Q-learning climbs off the floor (~1,400) to a noisy plateau around 2,000–2,200,
and stays under the tuned heuristics (~2,450) the whole way. The bounce in the
greedy evaluation is real: in the sparse weekend / low-stock states two order
sizes have nearly equal value, so the argmax flips between them from checkpoint to
checkpoint. That instability matters later.

### Head-to-head, 1,000 held-out episodes

Seed bands don't overlap (train/tune `0–199`, validation `10k–10k+60`, test
`20k–21k`), so these are out-of-sample.

| Policy | Profit / episode | p10 (bad day) | Fill rate | Avg on-hand | Stockout rate | Order freq |
|---|---:|---:|---:|---:|---:|---:|
| Random | 1,423 ± 256 | 1,094 | 0.997 | 23.7 | 0.006 | 0.91 |
| Base-stock (S=32) | 2,439 ± 169 | 2,225 | 0.949 | 9.5 | 0.104 | 0.93 |
| (s, S) = (24, 34) | 2,464 ± 161 | 2,259 | 0.910 | 9.7 | 0.141 | 0.53 |
| Q-learning | 2,211 ± 177 | 1,974 | 0.851 | 9.1 | 0.204 | 0.40 |
| DQN | 1,790 ± 194 | 1,542 | 0.788 | 10.8 | 0.329 | — |

![policy comparison](results/policy_comparison.png)

A few things stand out. (s, S) wins, and it wins partly by ordering less often —
53% of days against base-stock's 93% — accepting a few more stockouts to avoid
paying the fixed cost `K` so frequently. That's the (s, S) economy doing what it's
supposed to.

Random's 0.997 fill rate is the cautionary number, not the good one: top service,
near-bottom profit, and 71% of its orders had to be clipped at the capacity limit.

Q-learning gets to about 90% of the best heuristic and holds a comparably lean
inventory (9.1 vs 9.7), so it learned a tight policy — but it under-serves at
0.851 fill because its order sizes are noisy. DQN comes last: more machinery, less
profit.

### What the agent actually learned
![learned policy](results/learned_policy.png)

Plotting greedy order quantity against inventory position, the weekday policy
follows the tuned (s, S) curve — large orders when stock is low, falling to zero
past the reorder point near 24. Nobody handed the agent that shape; it found it.
The catch is visible too: the per-state noise grows exactly where the training
data thins out (the grey density band), which is the honest qualifier on "it
learned (s, S)."

### A demand spike
![edge episode](results/edge_episode.png)

A scripted episode — normal, then a 3× spike across days 40–50, then normal.
Both policies draw down through the spike, but Q-learning's lumpy ordering leaves
its inventory swinging (overshoots past 30, then empties), and over the quarter
it loses about 290 units to stockouts against (s, S)'s 200 — under-serving in the
spike and in ordinary weeks alike.

### Robustness

The same policies, frozen, run on demand and lead-time regimes they never saw in
training. This is the result the deployment decision turns on.

| Regime | Base-stock | (s, S) | Q-learning | DQN |
|---|---:|---:|---:|---:|
| Training distribution | 2,439 | 2,464 | 2,211 | 1,790 |
| Demand surge 1.5× | 3,311 | 3,090 | 2,330 | 1,892 |
| Supplier delay L = 4 | 1,679 | 1,489 | 971 | 758 |

![robustness](results/robustness.png)

The gap to the heuristic widens once conditions shift. Under the supplier delay,
Q-learning sheds 56% of its profit while (s, S) loses 40% — the agent had baked
the `L = 2` timing into its values and couldn't cope when deliveries slowed. The
heuristics, which only look at inventory position, bend instead of break. This is
overfitting to the training dynamics, and it's the main reason not to put the
agent in charge of ordering.

---

## 6. Failure analysis

**A mis-specified holding cost.** I trained an agent on a reward whose holding
cost was set ten times too low (`h = 0.1` instead of `1.0` — the kind of mistake
that happens when someone forgets the true cost of capital or spoilage), then
scored it on the real economics:

| | Avg inventory | Fill rate | True profit |
|---|---:|---:|---:|
| Q-learning (correct reward) | 9.1 | 0.851 | 2,211 |
| (s, S) | 9.7 | 0.910 | 2,464 |
| Hacked (cheap holding) | 22.7 | 0.996 | 1,532 |

The hacked agent sits on 2.5× the inventory and runs a 99.6% service level. It
would look excellent on any dashboard, and it quietly burns about 30% of true
profit in tied-up capital. It did exactly what the reward asked; the reward was
wrong. That's the whole risk in one table.

The other failure modes, discussed in the [memo](MEMO.md):

- Distribution shift — the supplier-delay collapse above.
- Policy instability — the noisy greedy argmax in low-data states, which
  Robbins–Monro and checkpointing reduce but don't remove.
- Sim-to-real gap — the simulator has no promotions, substitution, supplier
  unreliability, or spoilage, so a policy that's optimal in here can still be
  wrong in a store. The capacity guard-rail is the one safety net that actually
  fired (5% of Q-learning's orders, 71% of Random's).

---

## 7. Reproducibility

Every random draw is seeded through `numpy.random.default_rng`, and the train,
tune, validation, and test seed bands are disjoint and hard-coded in
`src/experiments.py`. `python run_all.py` rebuilds `results/metrics.json`,
`q_table.npy`, `learning_curve.csv`, and all five figures from scratch in about a
minute. Every number in this README comes straight out of `results/metrics.json`
(core) and `results/dqn_results.json` (DQN); both files are included. The core
pipeline runs in well under two minutes on a laptop CPU, inside the assignment's
limit; the DQN adds a couple of minutes and ships with a saved model so it doesn't
have to be rerun.

```bash
pip install -r requirements.txt        # numpy, matplotlib, gymnasium
python run_all.py                      # tune -> train -> evaluate -> plot

# optional DQN (needs torch + stable-baselines3):
pip install torch stable-baselines3
python -m src.dqn
```

---

## 8. Layout
```
inventory-rl/
├── README.md
├── MEMO.md                   # deploy / shadow / reject memo
├── requirements.txt
├── run_all.py                # one-command reproduction
├── src/
│   ├── env.py                # InventoryEnv (Gymnasium): the MDP / simulator
│   ├── baselines.py          # random, base-stock, (s,S) + tuning
│   ├── q_learning.py         # tabular Q-learning agent
│   ├── dqn.py                # SB3 DQN (optional)
│   ├── experiments.py        # tune -> train -> eval -> stress -> reward-hacking
│   └── plots.py              # figures
└── results/
    ├── metrics.json          # core numbers
    ├── dqn_results.json      # DQN numbers
    ├── q_table.npy           # trained policy
    ├── dqn_model.zip         # trained DQN
    ├── learning_curve.csv
    └── *.png                 # five figures
```

## 9. Notes from building it

The first version keyed the state on `(on_hand, pipeline)` separately, ran to
5,000-plus states, trained slowly, and stalled about 20% under the heuristic.
Moving to inventory position was the biggest single improvement.

A constant learning rate of 0.2 gave a saw-toothed, non-monotone order curve;
the count-based schedule cleaned it up.

I left the result where it is rather than tuning toward a nicer Q-learning number.
A few reasonable tweaks would narrow the gap to (s, S), but the conclusion that
matters — a good domain heuristic beats tabular RL here, and RL is the more
fragile of the two under shift — holds across them, and it's the conclusion the
deployment decision should rest on.

This uses the assignment's default domain (retail inventory replenishment), so no
environment-substitution sign-off was needed.
