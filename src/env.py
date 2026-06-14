"""
Retail inventory replenishment environment (periodic review, lost sales,
positive lead time, weekend demand seasonality).

This is the simulator at the centre of the project. It is a Gymnasium
environment so the same object trains a tabular agent, a DQN (Stable-Baselines3),
and every heuristic baseline -- guaranteeing that all policies are graded on
*identical* dynamics.

MDP summary
-----------
state (observation):  [on_hand, pipeline_units, day_of_week]
    on_hand        units physically on the shelf (0..capacity)
    pipeline_units units ordered but not yet received (in transit)
    day_of_week    0..6 ; weekends (5,6) have higher demand
action:               discrete index a -> order quantity q = a * order_step
                      (order in case-packs; same grid for every policy)
reward:               profit for the period
                      pr*sales - (c*q + K*[q>0]) - h*on_hand_end - g*lost_units
transition:           order placed at t arrives at t+lead_time;
                      demand ~ Poisson(lambda_weekday | lambda_weekend);
                      sales = min(on_hand, demand); unmet demand is LOST.
horizon:              fixed H periods (default 90 days = one quarter), episodic.

Design notes that matter for the write-up
-----------------------------------------
* Lost sales (not back-orders): forgone margin is already paid for by not
  earning revenue, so the explicit penalty `g` is *goodwill only*. This avoids
  double-counting and keeps the reward interpretable.
* Fixed order cost K makes a base-stock policy sub-optimal and an (s, S) policy
  near-optimal. That (s, S) structure is what the learned agent is measured
  against.
* Capacity is a hard guard-rail: an order is clipped so that
  on_hand + pipeline + q <= capacity. The agent can never command an unsafe
  (warehouse-busting) order. This guard-rail is discussed in the failure
  analysis.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from collections import deque
from typing import Optional

import numpy as np
import gymnasium as gym
from gymnasium import spaces


@dataclass
class InvConfig:
    # economics
    selling_price: float = 10.0      # pr  : revenue per unit sold
    unit_cost: float = 4.0           # c   : purchase cost per unit
    fixed_order_cost: float = 8.0    # K   : cost of placing any order (>0)
    holding_cost: float = 1.0        # h   : per unit of ENDING on-hand per period
    goodwill_penalty: float = 3.0    # g   : per lost unit, ON TOP of forgone margin

    # physical / operational
    capacity: int = 50               # max on_hand + pipeline (warehouse limit)
    lead_time: int = 2               # periods between order and receipt
    horizon: int = 90                # periods per episode

    # action grid (case-pack ordering, shared by all policies)
    order_step: int = 4
    n_order_options: int = 11        # actions 0..10  ->  q in {0,4,...,40}

    # demand process (Poisson, weekend seasonality)
    lambda_weekday: float = 6.0
    lambda_weekend: float = 13.0
    weekend_days: tuple = (5, 6)

    # start-of-episode state
    init_on_hand: int = 12
    init_pipeline: int = 8           # units spread across the in-transit pipeline


class InventoryEnv(gym.Env):
    """Periodic-review lost-sales inventory control."""

    metadata = {"render_modes": []}

    def __init__(self, config: Optional[InvConfig] = None,
                 random_start: bool = False,
                 demand_scale: float = 1.0,
                 lead_time_override: Optional[int] = None):
        super().__init__()
        self.cfg = config or InvConfig()
        # `random_start` randomises the opening inventory for better state
        # coverage during training. Evaluation uses a fixed start for fairness.
        self.random_start = random_start
        # `demand_scale` and `lead_time_override` are used ONLY for stress tests
        # (a demand surge or a supplier delay). They never change during training.
        self.demand_scale = demand_scale
        self.lead_time = lead_time_override or self.cfg.lead_time

        self.action_space = spaces.Discrete(self.cfg.n_order_options)
        # observation: on_hand, pipeline_units, day_of_week
        high = np.array([self.cfg.capacity, self.cfg.capacity, 6], dtype=np.float32)
        self.observation_space = spaces.Box(low=0.0, high=high, dtype=np.float32)

        self._rng = np.random.default_rng()
        self.on_hand = 0
        self.pipeline: deque = deque()
        self.day = 0
        self.t = 0

    # ------------------------------------------------------------------ helpers
    def action_to_qty(self, action: int) -> int:
        return int(action) * self.cfg.order_step

    def _lambda(self) -> float:
        base = (self.cfg.lambda_weekend if (self.day % 7) in self.cfg.weekend_days
                else self.cfg.lambda_weekday)
        return base * self.demand_scale

    def _obs(self) -> np.ndarray:
        return np.array([self.on_hand, sum(self.pipeline), self.day % 7],
                        dtype=np.float32)

    @property
    def inventory_position(self) -> int:
        """on_hand + everything in transit -- the quantity the agent acts on."""
        return self.on_hand + int(sum(self.pipeline))

    # ------------------------------------------------------------------ gym api
    def reset(self, *, seed: Optional[int] = None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self.t = 0
        self.day = 0
        if self.random_start:
            # Exploring starts (Sutton & Barto): sample the *inventory position*
            # uniformly over its whole range, then split it into on-hand vs
            # in-transit. Sampling position (not on_hand and fill independently)
            # guarantees coverage of the LOW-position states where the reorder
            # decision actually happens -- which are otherwise visited rarely and
            # left under-trained.
            target_pos = int(self._rng.integers(0, self.cfg.capacity + 1))
            self.on_hand = int(self._rng.integers(0, target_pos + 1))
            fill = target_pos - self.on_hand
            self.day = int(self._rng.integers(0, 7))  # also vary weekday/weekend
        else:
            self.on_hand = self.cfg.init_on_hand
            fill = self.cfg.init_pipeline
        # spread the in-transit fill across lead-time slots
        self.pipeline = deque([0] * self.lead_time)
        per, rem = divmod(fill, max(self.lead_time, 1))
        for i in range(self.lead_time):
            self.pipeline[i] = per + (1 if i < rem else 0)
        return self._obs(), {}

    def step(self, action: int):
        cfg = self.cfg
        q_requested = self.action_to_qty(action)

        # --- capacity guard-rail: never let position exceed the warehouse -----
        room = max(0, cfg.capacity - self.inventory_position)
        q = min(q_requested, room)
        clipped = q < q_requested

        order_cost = cfg.unit_cost * q + (cfg.fixed_order_cost if q > 0 else 0.0)

        # --- receive the shipment scheduled for today ------------------------
        arrival = self.pipeline.popleft()
        self.on_hand += arrival

        # --- demand & sales (lost sales) -------------------------------------
        demand = int(self._rng.poisson(self._lambda()))
        sales = min(self.on_hand, demand)
        self.on_hand -= sales
        lost = demand - sales

        holding = cfg.holding_cost * self.on_hand
        revenue = cfg.selling_price * sales
        reward = revenue - order_cost - holding - cfg.goodwill_penalty * lost

        # --- schedule the new order (arrives in `lead_time` periods) ---------
        self.pipeline.append(q)

        # --- advance time ----------------------------------------------------
        self.t += 1
        self.day += 1
        terminated = False
        truncated = self.t >= cfg.horizon

        info = {
            "demand": demand, "sales": sales, "lost": lost,
            "order_qty": q, "order_requested": q_requested, "clipped": clipped,
            "on_hand_end": self.on_hand, "pipeline": int(sum(self.pipeline)),
            "revenue": revenue, "order_cost": order_cost, "holding": holding,
            "stockout": int(lost > 0), "is_weekend": int((self.day - 1) % 7 in cfg.weekend_days),
            "profit": reward,
        }
        return self._obs(), float(reward), terminated, truncated, info
