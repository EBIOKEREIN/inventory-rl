"""
Baseline policies.

All policies expose the same interface:  act(obs, env) -> action_index
so they slot into the same evaluation loop as the learned agents. Every
heuristic snaps its desired order quantity onto the SAME discrete case-pack
grid the RL agents use, so no policy gets an unfair continuous-action edge.

The heuristics are grid-searched on the training seed band so the comparison
is fair: the learned agent is up against well-tuned versions of them, not weak
ones.
"""

from __future__ import annotations
import numpy as np


def _snap(qty: float, step: int, max_action: int) -> int:
    """Map a desired order quantity to the nearest feasible action index."""
    a = int(round(qty / step))
    return int(np.clip(a, 0, max_action))


class RandomPolicy:
    name = "Random"

    def __init__(self, n_actions: int, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.n = n_actions

    def act(self, obs, env):
        return int(self.rng.integers(0, self.n))


class BaseStockPolicy:
    """Order-up-to S: q = S - inventory_position (ignores fixed cost)."""
    def __init__(self, S: int):
        self.S = S
        self.name = f"BaseStock(S={S})"

    def act(self, obs, env):
        position = int(obs[0] + obs[1])
        desired = max(0, self.S - position)
        return _snap(desired, env.cfg.order_step, env.action_space.n - 1)


class sSPolicy:
    """(s, S) policy: if position <= s, order up to S, else order nothing.

    Near-optimal for the lost-sales problem WITH a fixed ordering cost, which
    is why it is the heuristic the learned agent must beat."""
    def __init__(self, s: int, S: int):
        self.s, self.S = s, S
        self.name = f"(s,S)=({s},{S})"

    def act(self, obs, env):
        position = int(obs[0] + obs[1])
        if position <= self.s:
            desired = max(0, self.S - position)
            return _snap(desired, env.cfg.order_step, env.action_space.n - 1)
        return 0


# --------------------------------------------------------------------- tuning
def evaluate_policy(policy, make_env, seeds, demand_scale=1.0, lead_time=None):
    """Mean total profit of `policy` across `seeds` (fresh episodes)."""
    totals = []
    for sd in seeds:
        env = make_env(demand_scale=demand_scale, lead_time_override=lead_time)
        obs, _ = env.reset(seed=int(sd))
        total = 0.0
        done = False
        while not done:
            a = policy.act(obs, env)
            obs, r, term, trunc, _ = env.step(a)
            total += r
            done = term or trunc
        totals.append(total)
    return float(np.mean(totals)), float(np.std(totals))


def tune_base_stock(make_env, seeds, S_grid):
    best, best_S = -1e18, None
    for S in S_grid:
        m, _ = evaluate_policy(BaseStockPolicy(S), make_env, seeds)
        if m > best:
            best, best_S = m, S
    return BaseStockPolicy(best_S), best


def tune_sS(make_env, seeds, s_grid, S_grid):
    best, best_pair = -1e18, None
    for s in s_grid:
        for S in S_grid:
            if S <= s:
                continue
            m, _ = evaluate_policy(sSPolicy(s, S), make_env, seeds)
            if m > best:
                best, best_pair = m, (s, S)
    return sSPolicy(*best_pair), best
