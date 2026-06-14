"""
Generate every figure used in the README / memo from results/metrics.json
and results/q_table.npy.  Run after src/experiments.py:

    python -m src.plots
"""
from __future__ import annotations
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.env import InvConfig
from src.q_learning import QLearningAgent

RESULTS = Path(__file__).resolve().parent.parent / "results"
CFG = InvConfig()

# muted, print-friendly palette
C = {"Random": "#9aa0a6", "BaseStock": "#4c8bb0", "sS": "#e08214",
     "Q": "#2c7d59", "hack": "#b2182b"}
plt.rcParams.update({"figure.dpi": 130, "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False})


def load():
    with open(RESULTS / "metrics.json") as f:
        return json.load(f)


def _policy_name(m, key):
    return {k: v for k, v in m["test"].items()}[key]


def plot_learning_curve(m):
    curve = np.array(m["learning_curve"])
    ep, prof = curve[:, 0], curve[:, 1]
    sS_name = m["tuned"]["sS"]
    bs_name = m["tuned"]["base_stock"]
    sS_prof = m["test"][sS_name]["profit_mean"]
    bs_prof = m["test"][bs_name]["profit_mean"]
    rnd_prof = m["test"]["Random"]["profit_mean"]

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(ep, prof, color=C["Q"], lw=2, marker="o", ms=3, label="Q-learning (greedy eval)")
    ax.axhline(sS_prof, color=C["sS"], ls="--", lw=1.6, label=f"Tuned {sS_name}")
    ax.axhline(bs_prof, color=C["BaseStock"], ls="--", lw=1.4, label=f"Tuned {bs_name}")
    ax.axhline(rnd_prof, color=C["Random"], ls=":", lw=1.4, label="Random")
    ax.set_xlabel("Training episodes")
    ax.set_ylabel("Mean profit per 90-day episode")
    ax.set_title("Learning curve: Q-learning vs tuned heuristics")
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    fig.tight_layout(); fig.savefig(RESULTS / "learning_curve.png"); plt.close(fig)


def plot_policy_comparison(m):
    names = list(m["test"].keys())
    profit = [m["test"][n]["profit_mean"] for n in names]
    err = [m["test"][n]["profit_std"] for n in names]
    fill = [m["test"][n]["fill_rate"] for n in names]
    inv = [m["test"][n]["avg_on_hand"] for n in names]
    colors = [C["Random"], C["BaseStock"], C["sS"], C["Q"]][:len(names)]

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
    axes[0].bar(range(len(names)), profit, yerr=err, color=colors, capsize=3)
    axes[0].set_title("Profit per episode (mean ± std)")
    axes[1].bar(range(len(names)), fill, color=colors)
    axes[1].set_title("Service level (fill rate)")
    axes[1].set_ylim(0, 1.0)
    axes[2].bar(range(len(names)), inv, color=colors)
    axes[2].set_title("Avg on-hand inventory")
    short = [n.split("(")[0].strip() for n in names]
    for ax in axes:
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(short, rotation=20, ha="right", fontsize=8)
    fig.suptitle("Held-out test performance (1,000 episodes)", y=1.02)
    fig.tight_layout(); fig.savefig(RESULTS / "policy_comparison.png", bbox_inches="tight"); plt.close(fig)


def plot_learned_policy(m):
    agent = QLearningAgent(n_actions=CFG.n_order_options, capacity=CFG.capacity, bucket=1)
    agent.load(RESULTS / "q_table.npy")
    sS_name = m["tuned"]["sS"]
    s, S = [int(x) for x in sS_name.split("=")[-1].strip("()").split(",")]

    xmax = 40  # operationally-relevant range; positions above S are transient
    positions = np.arange(0, xmax + 1)
    order_wd, order_we, visits = [], [], []
    for p in positions:
        order_wd.append(agent.act(np.array([p, 0, 1]), greedy=True) * CFG.order_step)
        order_we.append(agent.act(np.array([p, 0, 5]), greedy=True) * CFG.order_step)
        visits.append(int(agent.N[min(p, CFG.capacity)].sum()))
    sS_order = [(max(0, S - p) if p <= s else 0) for p in positions]
    vis = np.array(visits, dtype=float)
    vis_norm = vis / vis.max() if vis.max() > 0 else vis

    fig, ax = plt.subplots(figsize=(7.6, 4.5))
    # visit density behind the curves (where the policy is data-supported)
    axb = ax.twinx()
    axb.fill_between(positions, vis_norm, color="#000000", alpha=0.10, step="mid")
    axb.set_ylabel("state visit density (training)", color="#999999", fontsize=8)
    axb.tick_params(axis="y", labelsize=7, colors="#999999")
    axb.set_ylim(0, 1.05)

    ax.step(positions, order_wd, where="mid", color=C["Q"], lw=2, label="Q-learning (weekday)")
    ax.step(positions, order_we, where="mid", color="#7fbf9b", lw=1.6, label="Q-learning (weekend)")
    ax.step(positions, sS_order, where="mid", color=C["sS"], lw=2, ls="--", label=f"Tuned {sS_name}")
    ax.axvline(s, color="#bbbbbb", ls=":", lw=1)
    ax.text(s + 0.4, 38, f"reorder point s={s}", fontsize=8, color="#777777")
    ax.set_zorder(axb.get_zorder() + 1); ax.patch.set_visible(False)
    ax.set_xlabel("Inventory position (on-hand + in-transit)")
    ax.set_ylabel("Order quantity")
    ax.set_xlim(0, xmax)
    ax.set_title("Learned policy vs (s,S): order-up-to structure recovered\n"
                 "(grey = where training data is dense; per-state noise grows where it is sparse)",
                 fontsize=10)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    fig.tight_layout(); fig.savefig(RESULTS / "learned_policy.png"); plt.close(fig)


def plot_edge_episode(m):
    e = m["edge_episode"]
    H = len(e["sS"]["on_hand"])
    t = np.arange(H)
    s0, s1 = e["spike_start"], e["spike_start"] + e["spike_len"]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 5.2), sharex=True)
    ax1.axvspan(s0, s1, color="#f2d6a2", alpha=0.5, label="demand spike (3×)")
    ax1.plot(t, e["sS"]["demand"], color="#bbbbbb", lw=1, label="demand")
    ax1.plot(t, e["sS"]["on_hand"], color=C["sS"], lw=1.8, label="(s,S) on-hand")
    ax1.plot(t, e["q"]["on_hand"], color=C["Q"], lw=1.8, label="Q-learning on-hand")
    ax1.set_ylabel("units"); ax1.legend(frameon=False, fontsize=8, ncol=2)
    ax1.set_title("Edge episode: behaviour through a 3× demand spike")

    ax2.axvspan(s0, s1, color="#f2d6a2", alpha=0.5)
    ax2.plot(t, np.cumsum(e["sS"]["lost"]), color=C["sS"], lw=1.8, label="(s,S) cumulative lost sales")
    ax2.plot(t, np.cumsum(e["q"]["lost"]), color=C["Q"], lw=1.8, label="Q-learning cumulative lost sales")
    ax2.set_ylabel("cumulative lost units"); ax2.set_xlabel("day")
    ax2.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(RESULTS / "edge_episode.png"); plt.close(fig)


def plot_robustness(m):
    labels = ["Train dist.", "Surge 1.5×", "Delay L=4"]
    sS_name = m["tuned"]["sS"]
    pol_keys = {sS_name: C["sS"], "Q-learning": C["Q"]}
    base = {sS_name: m["test"][sS_name]["profit_mean"],
            "Q-learning": m["test"]["Q-learning"]["profit_mean"]}
    surge = m["stress"]["surge_1.5x"]; delay = m["stress"]["delay_L4"]

    fig, ax = plt.subplots(figsize=(7, 4.2))
    width = 0.36
    x = np.arange(len(labels))
    for i, (name, color) in enumerate(pol_keys.items()):
        vals = [base[name], surge[name]["profit_mean"], delay[name]["profit_mean"]]
        ax.bar(x + (i - 0.5) * width, vals, width, color=color, label=name)
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("Mean profit per episode")
    ax.set_title("Robustness under distribution shift (frozen policies)")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout(); fig.savefig(RESULTS / "robustness.png"); plt.close(fig)


def main():
    m = load()
    plot_learning_curve(m)
    plot_policy_comparison(m)
    plot_learned_policy(m)
    plot_edge_episode(m)
    plot_robustness(m)
    print("Wrote figures to results/:")
    for p in ["learning_curve", "policy_comparison", "learned_policy",
              "edge_episode", "robustness"]:
        print(f"  {p}.png")


if __name__ == "__main__":
    main()
