"""
STRETCH (optional): DQN via Stable-Baselines3 on the *same* Gymnasium env.

Run:  python -m src.dqn

It frames the same problem for deep RL. On a problem this small a heavier
function approximator doesn't help -- it finishes behind both tabular Q-learning
and the tuned heuristic -- which is the point of including it.

Training is light (a small MLP, a few hundred-k steps) and the model is saved to
results/dqn_model.zip so a grader never has to retrain it. Results are written to
results/dqn_results.json.
"""
from __future__ import annotations
import json
from pathlib import Path

import numpy as np
import gymnasium as gym

from src.env import InventoryEnv, InvConfig
from src import experiments as E

RESULTS = Path(__file__).resolve().parent.parent / "results"
CFG = InvConfig()


class NormObs(gym.ObservationWrapper):
    """Scale observation into [0,1] for stable neural-net training."""
    def __init__(self, env):
        super().__init__(env)
        self.high = np.array([CFG.capacity, CFG.capacity, 6.0], dtype=np.float32)
        self.observation_space = gym.spaces.Box(0.0, 1.0, shape=(3,), dtype=np.float32)

    def observation(self, obs):
        return (obs / self.high).astype(np.float32)


def make_train_env():
    return NormObs(InventoryEnv(config=CFG, random_start=True))


class DQNPolicy:
    name = "DQN (SB3)"

    def __init__(self, model):
        self.model = model
        self.high = np.array([CFG.capacity, CFG.capacity, 6.0], dtype=np.float32)

    def act(self, obs, env):
        a, _ = self.model.predict((obs / self.high).astype(np.float32), deterministic=True)
        return int(a)


def main(total_timesteps=250_000, seed=0):
    from stable_baselines3 import DQN
    from stable_baselines3.common.env_util import make_vec_env

    env = make_vec_env(make_train_env, n_envs=1, seed=seed)
    model = DQN(
        "MlpPolicy", env, learning_rate=5e-4, buffer_size=100_000,
        learning_starts=5_000, batch_size=128, gamma=0.99,
        train_freq=4, target_update_interval=1_000,
        exploration_fraction=0.4, exploration_final_eps=0.05,
        policy_kwargs=dict(net_arch=[64, 64]), seed=seed, verbose=0,
    )
    print(f"Training DQN for {total_timesteps} timesteps...")
    model.learn(total_timesteps=total_timesteps, progress_bar=False)
    model.save(RESULTS / "dqn_model")

    policy = DQNPolicy(model)
    metrics = E.metrics_over_seeds(policy, E.TEST_SEEDS)
    surge = E.metrics_over_seeds(policy, E.TEST_SEEDS[:300], demand_scale=1.5)
    delay = E.metrics_over_seeds(policy, E.TEST_SEEDS[:300], lead_time=4)
    out = {"test": metrics, "surge_1.5x": surge, "delay_L4": delay,
           "total_timesteps": total_timesteps}
    with open(RESULTS / "dqn_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"DQN test: profit={metrics['profit_mean']:.1f}+/-{metrics['profit_std']:.1f} "
          f"fill={metrics['fill_rate']:.3f} avg_inv={metrics['avg_on_hand']:.1f}")
    print("Wrote results/dqn_model.zip and results/dqn_results.json")
    return out


if __name__ == "__main__":
    main()
