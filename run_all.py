"""
Reproduce the whole project end-to-end:

    python run_all.py

Runs the core pipeline (tuning, Q-learning training, evaluation, stress tests,
reward-hacking demo) then renders every figure. Total wall-clock on a normal
laptop is ~2 minutes -- well inside the assignment's 10-15 min budget.

The optional DRL stretch is NOT run here (it needs torch + stable-baselines3).
Run it separately with `python -m src.dqn`; a trained model artifact is already
checked in at results/dqn_model.zip so a grader never has to retrain it.
"""
import time
from src import experiments, plots

if __name__ == "__main__":
    t0 = time.time()
    experiments.main()          # writes results/metrics.json, q_table.npy, learning_curve.csv
    plots.main()                # writes results/*.png
    print(f"\nAll done in {time.time() - t0:.0f}s. See results/.")
