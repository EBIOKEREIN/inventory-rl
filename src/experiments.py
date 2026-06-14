"""
End-to-end experiment pipeline.

Run:  python -m src.experiments      (or python run_all.py)

Produces, under results/:
    q_table.npy            trained Q-table (reproducible artifact)
    learning_curve.csv     greedy eval profit vs training episodes
    metrics.json           every number used in the README / memo
and feeds src/plots.py.

Everything is seed-controlled. Train / validation / test seed bands are disjoint
so the reported numbers are out-of-sample.
"""

from __future__ import annotations
import json
import time
from pathlib import Path

import numpy as np

from src.env import InventoryEnv, InvConfig
from src.baselines import (RandomPolicy, BaseStockPolicy, sSPolicy,
                           evaluate_policy, tune_base_stock, tune_sS)
from src.q_learning import QLearningAgent, greedy_policy_from_agent

RESULTS = Path(__file__).resolve().parent.parent / "results"
RESULTS.mkdir(exist_ok=True)

# ---- disjoint seed bands ---------------------------------------------------
TRAIN_TUNE_SEEDS = list(range(0, 200))       # tuning heuristics
VAL_SEEDS = list(range(10_000, 10_060))      # greedy eval during training
TEST_SEEDS = list(range(20_000, 21_000))     # final held-out evaluation
EDGE_SEEDS = list(range(30_000, 30_030))

CONFIG = InvConfig()


def make_env(demand_scale=1.0, lead_time_override=None, random_start=False):
    return InventoryEnv(config=CONFIG, random_start=random_start,
                        demand_scale=demand_scale,
                        lead_time_override=lead_time_override)


# --------------------------------------------------------------------- rollout
def rollout(policy, seed, demand_scale=1.0, lead_time=None, collect_traj=False):
    env = make_env(demand_scale=demand_scale, lead_time_override=lead_time)
    obs, _ = env.reset(seed=int(seed))
    done = False
    agg = dict(profit=0.0, demand=0, sales=0, lost=0, holding=0.0,
               order_units=0, orders=0, stockout_steps=0, on_hand_sum=0.0,
               clipped=0, steps=0)
    traj = []
    while not done:
        a = policy.act(obs, env)
        obs, r, term, trunc, info = env.step(a)
        agg["profit"] += r
        agg["demand"] += info["demand"]
        agg["sales"] += info["sales"]
        agg["lost"] += info["lost"]
        agg["holding"] += info["holding"]
        agg["order_units"] += info["order_qty"]
        agg["orders"] += int(info["order_qty"] > 0)
        agg["stockout_steps"] += info["stockout"]
        agg["on_hand_sum"] += info["on_hand_end"]
        agg["clipped"] += int(info["clipped"])
        agg["steps"] += 1
        if collect_traj:
            traj.append(dict(on_hand=info["on_hand_end"], demand=info["demand"],
                             sales=info["sales"], lost=info["lost"],
                             order=info["order_qty"], position=info["on_hand_end"] + info["pipeline"]))
        done = term or trunc
    return agg, traj


def metrics_over_seeds(policy, seeds, demand_scale=1.0, lead_time=None):
    rows = [rollout(policy, s, demand_scale, lead_time)[0] for s in seeds]
    profit = np.array([r["profit"] for r in rows])
    tot_demand = sum(r["demand"] for r in rows)
    tot_sales = sum(r["sales"] for r in rows)
    steps = sum(r["steps"] for r in rows)
    return {
        "policy": policy.name,
        "profit_mean": float(profit.mean()),
        "profit_std": float(profit.std()),
        "profit_p10": float(np.percentile(profit, 10)),     # bad-episode risk
        "profit_min": float(profit.min()),
        "fill_rate": float(tot_sales / max(1, tot_demand)),  # service level
        "stockout_rate": float(sum(r["stockout_steps"] for r in rows) / steps),
        "avg_on_hand": float(sum(r["on_hand_sum"] for r in rows) / steps),
        "avg_order_units": float(sum(r["order_units"] for r in rows) / steps),
        "order_frequency": float(sum(r["orders"] for r in rows) / steps),
        "holding_cost_total": float(sum(r["holding"] for r in rows) / len(rows)),
        "lost_units_per_ep": float(sum(r["lost"] for r in rows) / len(rows)),
        "clip_rate": float(sum(r["clipped"] for r in rows) / steps),
    }


# ------------------------------------------------------------------- training
def train_q_learning(agent, n_episodes, eval_every=500, log=True):
    """Train with validation-based checkpointing: we keep the Q-table that
    scored best on the held-out validation seeds, not the final one. This is
    standard model selection / early stopping and removes the noise of grading
    whatever greedy snapshot happens to land on the last episode."""
    curve = []  # (episode, greedy_val_profit, epsilon)
    rng_train_seed = 100_000
    best_val = -1e18
    best_Q = agent.Q.copy()
    best_ep = 0
    for ep in range(n_episodes):
        agent.set_epsilon(ep)
        env = make_env(random_start=True)
        obs, _ = env.reset(seed=rng_train_seed + ep)
        done = False
        while not done:
            a = agent.act(obs)
            nobs, r, term, trunc, _ = env.step(a)
            done = term or trunc
            agent.update(obs, a, r, nobs, done)
            obs = nobs
        if (ep % eval_every == 0) or (ep == n_episodes - 1):
            greedy = greedy_policy_from_agent(agent)
            vp = np.mean([rollout(greedy, s)[0]["profit"] for s in VAL_SEEDS])
            curve.append((ep, float(vp), float(agent.epsilon)))
            if vp > best_val:
                best_val, best_Q, best_ep = vp, agent.Q.copy(), ep
            if log:
                print(f"  ep {ep:6d}  greedy_val_profit={vp:8.1f}  eps={agent.epsilon:.3f}")
    # restore the best checkpoint
    agent.Q = best_Q
    if log:
        print(f"  -> best checkpoint at ep {best_ep} (val profit {best_val:.1f})")
    return curve


# ------------------------------------------------------------------- main
def main(n_episodes=20_000, seed=0):
    t0 = time.time()
    out = {"config": CONFIG.__dict__.copy()}

    # 1) tune heuristics --------------------------------------------------
    print("Tuning heuristics...")
    base_S_grid = list(range(8, 41, 2))
    bs_policy, bs_train = tune_base_stock(make_env, TRAIN_TUNE_SEEDS, base_S_grid)
    sS_policy, sS_train = tune_sS(make_env, TRAIN_TUNE_SEEDS,
                                  s_grid=list(range(2, 26, 2)),
                                  S_grid=list(range(10, 45, 2)))
    print(f"  best base-stock: {bs_policy.name} (train profit {bs_train:.0f})")
    print(f"  best (s,S):      {sS_policy.name} (train profit {sS_train:.0f})")
    out["tuned"] = {"base_stock": bs_policy.name, "sS": sS_policy.name}

    # 2) train Q-learning -------------------------------------------------
    print(f"Training Q-learning for {n_episodes} episodes...")
    agent = QLearningAgent(
        n_actions=CONFIG.n_order_options, capacity=CONFIG.capacity, bucket=1,
        rm_omega=0.6, optimistic_init=0.0, gamma=0.99,
        eps_start=1.0, eps_end=0.05, eps_decay_episodes=int(n_episodes * 0.6),
        seed=seed)
    curve = train_q_learning(agent, n_episodes, eval_every=500)
    agent.save(RESULTS / "q_table.npy")
    np.savetxt(RESULTS / "learning_curve.csv",
               np.array(curve), delimiter=",",
               header="episode,greedy_val_profit,epsilon", comments="")
    q_policy = greedy_policy_from_agent(agent)

    # 3) evaluation on held-out test seeds --------------------------------
    print("Evaluating on held-out test seeds...")
    random_pol = RandomPolicy(CONFIG.n_order_options, seed=123)
    policies = [random_pol, bs_policy, sS_policy, q_policy]
    out["test"] = {p.name: metrics_over_seeds(p, TEST_SEEDS) for p in policies}
    for p in policies:
        m = out["test"][p.name]
        print(f"  {p.name:16s} profit={m['profit_mean']:7.1f}+/-{m['profit_std']:5.1f}"
              f"  fill={m['fill_rate']:.3f}  avg_inv={m['avg_on_hand']:4.1f}"
              f"  stockout={m['stockout_rate']:.3f}")

    # 4) robustness: demand surge & supplier delay (frozen policies) ------
    print("Robustness stress tests (frozen policies)...")
    out["stress"] = {}
    for label, ds, lt in [("surge_1.5x", 1.5, None), ("delay_L4", 1.0, 4)]:
        out["stress"][label] = {
            p.name: metrics_over_seeds(p, TEST_SEEDS[:300], demand_scale=ds, lead_time=lt)
            for p in [bs_policy, sS_policy, q_policy]}
        for p in [sS_policy, q_policy]:
            mm = out["stress"][label][p.name]
            print(f"  [{label}] {p.name:14s} profit={mm['profit_mean']:7.1f} fill={mm['fill_rate']:.3f}")

    # 5) edge episode trajectory (mid-episode demand spike) ---------------
    # Build a custom episode where demand surges for a window, save trajectories.
    out["edge_episode"] = build_edge_episode(sS_policy, q_policy)

    # 6) reward-hacking demo: retrain with mis-specified (too-low) holding -
    print("Reward-hacking demo: retrain with under-priced holding cost...")
    out["reward_hacking"] = reward_hacking_experiment(seed=seed,
                                                      n_episodes=max(8000, n_episodes // 3))

    out["runtime_sec"] = round(time.time() - t0, 1)
    out["learning_curve"] = curve
    with open(RESULTS / "metrics.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nDone in {out['runtime_sec']}s. Wrote results/metrics.json")
    return out


def build_edge_episode(sS_policy, q_policy, spike_start=40, spike_len=10, spike_scale=3.0):
    """A scripted episode: normal demand, then a sharp demand spike, then normal.
    Returns aligned on-hand / lost trajectories for the (s,S) and Q policies."""
    def run(policy):
        env = make_env()
        obs, _ = env.reset(seed=42)
        oh, lost, order, dem = [], [], [], []
        for t in range(CONFIG.horizon):
            if spike_start <= t < spike_start + spike_len:
                env.demand_scale = spike_scale
            else:
                env.demand_scale = 1.0
            a = policy.act(obs, env)
            obs, r, term, trunc, info = env.step(a)
            oh.append(info["on_hand_end"]); lost.append(info["lost"])
            order.append(info["order_qty"]); dem.append(info["demand"])
            if term or trunc:
                break
        return dict(on_hand=oh, lost=lost, order=order, demand=dem)
    return {"spike_start": spike_start, "spike_len": spike_len,
            "sS": run(sS_policy), "q": run(q_policy)}


def reward_hacking_experiment(seed=0, n_episodes=8000):
    """Train an agent on a reward whose holding cost is set too low (a common
    mis-specification: the team forgets the cost of capital / spoilage). Then
    score that agent on the TRUE economics. A higher service level bought with a
    bloated inventory that loses money under true costs is the 'hack'."""
    true_cfg = InvConfig()
    cheap_cfg = InvConfig(holding_cost=0.1)   # under-priced holding

    def make_cheap(**k):
        k.pop("random_start", None)
        return InventoryEnv(config=cheap_cfg, random_start=k.pop("rs", False),
                            demand_scale=k.get("demand_scale", 1.0),
                            lead_time_override=k.get("lead_time_override"))

    agent = QLearningAgent(n_actions=true_cfg.n_order_options,
                           capacity=true_cfg.capacity, bucket=1,
                           rm_omega=0.6, optimistic_init=0.0,
                           eps_decay_episodes=int(n_episodes * 0.6), seed=seed)
    for ep in range(n_episodes):
        agent.set_epsilon(ep)
        env = InventoryEnv(config=cheap_cfg, random_start=True)
        obs, _ = env.reset(seed=200_000 + ep)
        done = False
        while not done:
            a = agent.act(obs)
            nobs, r, term, trunc, _ = env.step(a)
            done = term or trunc
            agent.update(obs, a, r, nobs, done)
            obs = nobs
    hacked = greedy_policy_from_agent(agent)

    # score the hacked policy under TRUE economics
    def score_true(policy, seeds):
        env_cfg = true_cfg
        rows = []
        for s in seeds:
            env = InventoryEnv(config=env_cfg)
            obs, _ = env.reset(seed=int(s))
            tot = 0.0; oh = 0.0; lost = 0; dem = 0; sales = 0; n = 0
            done = False
            while not done:
                a = policy.act(obs, env)
                obs, rr, term, trunc, info = env.step(a)
                tot += rr; oh += info["on_hand_end"]; lost += info["lost"]
                dem += info["demand"]; sales += info["sales"]; n += 1
                done = term or trunc
            rows.append((tot, oh / n, sales, dem, lost))
        prof = np.array([r[0] for r in rows])
        return dict(profit_true=float(prof.mean()),
                    avg_on_hand=float(np.mean([r[1] for r in rows])),
                    fill_rate=float(sum(r[2] for r in rows) / sum(r[3] for r in rows)),
                    lost_per_ep=float(sum(r[4] for r in rows) / len(rows)))

    hacked_scores = score_true(hacked, TEST_SEEDS[:300])
    return {"holding_cost_train": cheap_cfg.holding_cost,
            "holding_cost_true": true_cfg.holding_cost,
            "hacked_under_true_economics": hacked_scores}


if __name__ == "__main__":
    main()
