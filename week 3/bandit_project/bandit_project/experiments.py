"""
experiments.py -- every evaluation the brief asks for, plus two it doesn't.

Required:
  1. Cumulative regret over time          (Bernoulli and Gaussian, K=10, T=1e4)
  2. Frequency of best-arm selection
  3. Confidence bounds vs observed rewards
  4. Adversarial setting                  (Exp3, Weighted Majority)
  5. Contextual setting                   (LinUCB)
  6. Best-arm identification              (Halving, LUCB, KL-LUCB, lil'UCB)
  7. Summary comparison table

Added:
  8. ETC budget sweep -- makes the exploration/exploitation trade-off visible
     as a U-shape rather than a sentence.
  9. Non-stationary regime -- the case that actually matters if you ever point
     one of these at a market.

Every curve is averaged over N_RUNS independent seeds. A single bandit run is
enormously noisy and comparing algorithms on one trajectory is how people
convince themselves of things that are not true. Where it is cheap the plots
also show the inter-quartile band, so the reader can see whether a gap
between two algorithms is real or is within run-to-run variation.
"""

import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from algorithms import (ContextBlindUCB, DiscountedUCB, EpsilonGreedy, Exp3,
                        ExploreThenCommit, KLLUCB, KLUCB, LUCB, LilUCB,
                        LinEpsilonGreedy, LinUCB, SequentialHalving,
                        ThompsonSampling, UCB1, WeightedMajority)
from environments import (AdversarialBandit, LinearContextualBandit,
                          NonStationaryBandit, default_bernoulli,
                          default_gaussian, hard_bernoulli,
                          moderate_bernoulli)

RESULTS = "results"
K = 10
T = 10_000
N_RUNS = 10          # raise for smoother curves; KL-UCB dominates the cost
PALETTE = ["#1f4e79", "#b03a2e", "#1e8449", "#7d3c98", "#b9770e",
           "#17a2b8", "#6c757d"]


def _save(fig, name):
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, name)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  [plot] {path}")
    return path


def run_one(algo, env, horizon, track_arm=None):
    """Single trajectory. Returns per-step regret and best-arm indicator."""
    regret = np.empty(horizon)
    chose_best = np.zeros(horizon, dtype=bool)
    algo.reset()
    for t in range(horizon):
        a = algo.select_arm()
        r = env.pull(a, t)
        algo.update(a, r)
        regret[t] = env.optimal_reward(t) - env.expected_reward(a, t)
        chose_best[t] = (env.expected_reward(a, t) >= env.optimal_reward(t) - 1e-12)
    return regret, chose_best


def average_runs(make_algo, make_env, horizon, n_runs=N_RUNS):
    cum = np.zeros((n_runs, horizon))
    best = np.zeros((n_runs, horizon))
    for i in range(n_runs):
        rng = np.random.default_rng(1000 + i)
        env = make_env(rng)
        algo = make_algo(rng)
        reg, ch = run_one(algo, env, horizon)
        cum[i] = np.cumsum(reg)
        best[i] = ch
    return cum, best


# ============================================================ 1, 2. STOCHASTIC

def experiment_stochastic(env_name="bernoulli"):
    print(f"\n[1/9] cumulative regret -- {env_name}")
    if env_name == "bernoulli":
        make_env = lambda rng: default_bernoulli(K, rng)
        rtype = "bernoulli"
    else:
        make_env = lambda rng: default_gaussian(K, rng)
        rtype = "gaussian"

    builders = {
        "eps-greedy (0.1)": lambda r: EpsilonGreedy(K, 0.1, rng=r),
        "eps-greedy (decay)": lambda r: EpsilonGreedy(K, decay=True, rng=r),
        "ETC (m=100)": lambda r: ExploreThenCommit(K, m=100, rng=r),
        "UCB1": lambda r: UCB1(K, alpha=2.0, rng=r),
        "Thompson": lambda r: ThompsonSampling(K, reward_type=rtype, rng=r),
    }
    if env_name == "bernoulli":
        builders["KL-UCB"] = lambda r: KLUCB(K, rng=r)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    rows = []
    for i, (label, build) in enumerate(builders.items()):
        t0 = time.time()
        cum, best = average_runs(build, make_env, T)
        colour = PALETTE[i % len(PALETTE)]

        mean = cum.mean(axis=0)
        axes[0].plot(mean, label=label, color=colour, linewidth=1.4)
        axes[0].fill_between(np.arange(T),
                             np.percentile(cum, 25, axis=0),
                             np.percentile(cum, 75, axis=0),
                             color=colour, alpha=0.13, linewidth=0)

        # smoothed best-arm frequency
        w = 200
        freq = np.convolve(best.mean(axis=0), np.ones(w) / w, mode="valid")
        axes[1].plot(np.arange(len(freq)), freq, label=label,
                     color=colour, linewidth=1.4)

        rows.append({"environment": env_name, "algorithm": label,
                     "final_regret": mean[-1],
                     "regret_p25": np.percentile(cum[:, -1], 25),
                     "regret_p75": np.percentile(cum[:, -1], 75),
                     "best_arm_freq_final": best[:, -1000:].mean(),
                     "seconds": time.time() - t0})
        print(f"  {label:22s} regret {mean[-1]:8.1f}  "
              f"best-arm {best[:, -1000:].mean():5.1%}  "
              f"({time.time() - t0:.1f}s)")

    axes[0].set_title(f"Cumulative regret -- {env_name}, K={K}, T={T:,}, "
                      f"{N_RUNS} runs")
    axes[0].set_xlabel("t")
    axes[0].set_ylabel("cumulative regret")
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].grid(alpha=0.25)

    axes[1].axhline(1.0, color="black", linewidth=0.8, linestyle=":")
    axes[1].set_title("Frequency of best-arm selection (200-step window)")
    axes[1].set_xlabel("t")
    axes[1].set_ylabel("P(best arm)")
    axes[1].set_ylim(0, 1.05)
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].grid(alpha=0.25)

    _save(fig, f"regret_{env_name}.png")
    return rows


# ================================================== 3. CONFIDENCE BOUNDS

def experiment_confidence_bounds():
    print("\n[3/9] confidence bounds vs observed rewards")
    rng = np.random.default_rng(7)
    env = default_bernoulli(K, rng)
    ucb, klucb = UCB1(K, rng=rng), KLUCB(K, rng=rng)

    hist = {"ucb_hi": [], "kl_hi": [], "emp": []}
    for t in range(3000):
        a = ucb.select_arm(); ucb.update(a, env.pull(a, t))
        a = klucb.select_arm(); klucb.update(a, env.pull(a, t))
        if t > K:
            hist["ucb_hi"].append((ucb.values + ucb.confidence_width())[env.best_arm])
            hist["kl_hi"].append((klucb.values + klucb.confidence_width())[env.best_arm])
            hist["emp"].append(ucb.values[env.best_arm])

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    x = np.arange(len(hist["emp"]))
    axes[0].plot(x, np.clip(hist["ucb_hi"], 0, 1.6), label="UCB1 upper bound",
                 color=PALETTE[0], linewidth=1.2)
    axes[0].plot(x, np.clip(hist["kl_hi"], 0, 1.6), label="KL-UCB upper bound",
                 color=PALETTE[1], linewidth=1.2)
    axes[0].plot(x, hist["emp"], label="empirical mean", color=PALETTE[2],
                 linewidth=1.2)
    axes[0].axhline(env.best_mean, color="black", linestyle="--", linewidth=1.0,
                    label=f"true mu = {env.best_mean:.2f}")
    axes[0].set_title("Optimistic index on the best arm")
    axes[0].set_xlabel("pulls of that arm (approx)")
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].grid(alpha=0.25)

    # interval width vs pull count, both bounds, all arms
    ns = np.arange(2, 4000)
    hoeff = np.sqrt(2 * np.log(3000) / ns)
    axes[1].plot(ns, hoeff, color=PALETTE[0], label="UCB1 (Hoeffding) half-width")
    for mu, style in [(0.9, "-"), (0.5, "--")]:
        kl_w = []
        solver = KLUCB(K)
        for n in ns[::40]:
            kl_w.append(solver._solve(mu, n, np.log(3000)) - mu)
        axes[1].plot(ns[::40], kl_w, style, color=PALETTE[1],
                     label=f"KL-UCB half-width (mu={mu})")
    axes[1].set_yscale("log"); axes[1].set_xscale("log")
    axes[1].set_title("Why KL-UCB wins: interval width vs samples")
    axes[1].set_xlabel("n pulls"); axes[1].set_ylabel("upper bound - mean")
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].grid(alpha=0.25, which="both")

    _save(fig, "confidence_bounds.png")
    return [{"environment": "bernoulli", "algorithm": "bounds-study",
             "final_regret": np.nan, "best_arm_freq_final": np.nan}]


# ==================================================== 4. ADVERSARIAL

def experiment_adversarial():
    print("\n[4/9] adversarial setting")
    horizon = 5000
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))

    # --- bandit feedback: Exp3 vs UCB1 vs Thompson ---
    builders = {
        "Exp3": lambda r: Exp3(K, horizon=horizon, rng=r),
        "UCB1": lambda r: UCB1(K, rng=r),
        "Thompson": lambda r: ThompsonSampling(K, rng=r),
    }
    for i, (label, build) in enumerate(builders.items()):
        cum = np.zeros((N_RUNS, horizon))
        for run in range(N_RUNS):
            rng = np.random.default_rng(500 + run)
            env = AdversarialBandit(K, horizon, "trap", 500, rng=rng)
            reg, _ = run_one(build(rng), env, horizon)
            cum[run] = np.cumsum(reg)
        axes[0].plot(cum.mean(axis=0), label=label, color=PALETTE[i],
                     linewidth=1.4)
        rows.append({"environment": "adversarial", "algorithm": label,
                     "final_regret": cum.mean(axis=0)[-1],
                     "best_arm_freq_final": np.nan})
        print(f"  {label:22s} regret {cum.mean(axis=0)[-1]:8.1f}")

    axes[0].set_title("Adversarial trap -- bandit feedback")
    axes[0].set_xlabel("t"); axes[0].set_ylabel("regret vs best in hindsight")
    axes[0].legend(frameon=False, fontsize=8); axes[0].grid(alpha=0.25)

    # --- full information: Weighted Majority ---
    for i, eta in enumerate([0.05, 0.1, 0.3]):
        cum = np.zeros((N_RUNS, horizon))
        for run in range(N_RUNS):
            rng = np.random.default_rng(600 + run)
            env = AdversarialBandit(K, horizon, "oscillating", 500, rng=rng)
            wm = WeightedMajority(K, eta=eta, horizon=horizon, rng=rng)
            reg = np.empty(horizon)
            for t in range(horizon):
                a = wm.select_arm()
                rewards = env.rewards[t]
                wm.update_full(1.0 - rewards)      # full-information losses
                reg[t] = env.optimal_reward() - rewards[a]
            cum[run] = np.cumsum(reg)
        axes[1].plot(cum.mean(axis=0), label=f"WM (eta={eta})",
                     color=PALETTE[i], linewidth=1.4)
        rows.append({"environment": "adversarial-full-info",
                     "algorithm": f"WeightedMajority(eta={eta})",
                     "final_regret": cum.mean(axis=0)[-1],
                     "best_arm_freq_final": np.nan})
        print(f"  WM(eta={eta}){'':11s} regret {cum.mean(axis=0)[-1]:8.1f}")

    axes[1].set_title("Weighted Majority -- FULL information (not comparable)")
    axes[1].set_xlabel("t"); axes[1].set_ylabel("regret")
    axes[1].legend(frameon=False, fontsize=8); axes[1].grid(alpha=0.25)

    _save(fig, "adversarial.png")
    return rows


# ===================================================== 5. CONTEXTUAL

def experiment_contextual(dim=6, horizon=5000):
    print("\n[5/9] contextual setting")
    builders = {
        "LinUCB (a=1.0)": lambda r: LinUCB(K, dim, alpha=1.0, rng=r),
        "LinUCB (a=0.25)": lambda r: LinUCB(K, dim, alpha=0.25, rng=r),
        "Lin eps-greedy": lambda r: LinEpsilonGreedy(K, dim, 0.1, rng=r),
        "UCB1 (context-blind)": lambda r: ContextBlindUCB(K, dim, rng=r),
    }
    n_runs = max(5, N_RUNS // 2)
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    rows = []

    for i, (label, build) in enumerate(builders.items()):
        cum = np.zeros((n_runs, horizon))
        for run in range(n_runs):
            rng = np.random.default_rng(300 + run)
            env = LinearContextualBandit(K, dim, sigma=0.1, rng=rng)
            algo = build(rng)
            reg = np.empty(horizon)
            for t in range(horizon):
                x = env.new_context()
                a = algo.select_arm(x)
                r = env.pull(a, t)
                algo.update(a, x, r)
                reg[t] = env.optimal_reward() - env.expected_reward(a)
            cum[run] = np.cumsum(reg)
        ax.plot(cum.mean(axis=0), label=label, color=PALETTE[i], linewidth=1.4)
        rows.append({"environment": "contextual", "algorithm": label,
                     "final_regret": cum.mean(axis=0)[-1],
                     "best_arm_freq_final": np.nan})
        print(f"  {label:22s} regret {cum.mean(axis=0)[-1]:8.1f}")

    ax.set_title(f"Contextual linear bandit -- K={K}, d={dim}, {n_runs} runs")
    ax.set_xlabel("t"); ax.set_ylabel("cumulative regret")
    ax.legend(frameon=False, fontsize=8); ax.grid(alpha=0.25)
    _save(fig, "contextual.png")
    return rows


# =============================================== 6. BEST-ARM IDENTIFICATION

def experiment_best_arm(n_runs=20):
    print("\n[6/9] best-arm identification")
    rows, raw = [], []

    for name, build, fixed_budget in [
        ("SequentialHalving", lambda rng: SequentialHalving(K, 20000, rng), True),
        ("LUCB", lambda rng: LUCB(K, delta=0.1, max_samples=120_000, rng=rng), False),
        ("KL-LUCB", lambda rng: KLLUCB(K, delta=0.1, max_samples=120_000, rng=rng), False),
        ("lil'UCB", lambda rng: LilUCB(K, delta=0.1, max_samples=120_000, rng=rng), False),
    ]:
        correct, samples, capped = 0, [], 0
        t0 = time.time()
        for run in range(n_runs):
            rng = np.random.default_rng(900 + run)
            env = moderate_bernoulli(K, rng)
            out = build(rng).run(env)
            correct += int(out["best_arm"] == env.best_arm)
            samples.append(out["samples"])
            capped += int(out["samples"] >= 120_000)
        acc = correct / n_runs
        rows.append({"environment": "best-arm-id", "algorithm": name,
                     "accuracy": acc, "mean_samples": float(np.mean(samples)),
                     "setting": "fixed budget" if fixed_budget else "fixed confidence",
                     "final_regret": np.nan, "best_arm_freq_final": acc})
        raw.append((name, acc, np.mean(samples)))
        print(f"  {name:22s} accuracy {acc:5.1%}  "
              f"mean samples {np.mean(samples):9,.0f}  ({time.time() - t0:.1f}s)")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    names = [r[0] for r in raw]
    axes[0].bar(names, [r[1] for r in raw], color=PALETTE[:len(raw)])
    axes[0].axhline(0.95, linestyle="--", color="black", linewidth=0.9,
                    label="1 - delta = 0.95")
    axes[0].set_ylim(0, 1.05); axes[0].set_ylabel("P(correct arm)")
    axes[0].set_title("Identification accuracy")
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].tick_params(axis="x", rotation=15)

    axes[1].bar(names, [r[2] for r in raw], color=PALETTE[:len(raw)])
    axes[1].set_yscale("log"); axes[1].set_ylabel("samples used (log)")
    axes[1].set_title("Sample cost -- NOT directly comparable\n"
                      "(Halving is fixed-budget, the rest fixed-confidence)",
                      fontsize=9)
    axes[1].tick_params(axis="x", rotation=15)
    _save(fig, "best_arm_identification.png")
    return rows


# ====================================================== 8. ETC SWEEP

def experiment_etc_sweep():
    print("\n[8/9] ETC exploration-budget sweep")
    ms = [5, 10, 25, 50, 100, 200, 400, 800]
    finals = []
    for m in ms:
        cum, _ = average_runs(lambda r, m=m: ExploreThenCommit(K, m=m, rng=r),
                              lambda rng: default_bernoulli(K, rng), T,
                              n_runs=max(10, N_RUNS // 2))
        finals.append(cum.mean(axis=0)[-1])
        print(f"  m={m:4d}  regret {finals[-1]:8.1f}")

    ucb, _ = average_runs(lambda r: UCB1(K, rng=r),
                          lambda rng: default_bernoulli(K, rng), T,
                          n_runs=max(10, N_RUNS // 2))

    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    ax.plot(ms, finals, "o-", color=PALETTE[0], label="ETC")
    ax.axhline(ucb.mean(axis=0)[-1], linestyle="--", color=PALETTE[1],
               label="UCB1 (adaptive)")
    ax.set_xscale("log")
    ax.set_xlabel("m = pulls per arm during exploration")
    ax.set_ylabel(f"cumulative regret at T={T:,}")
    ax.set_title("ETC: too little exploration commits to the wrong arm,\n"
                 "too much wastes pulls. The optimum needs the gap you don't know.",
                 fontsize=9)
    ax.legend(frameon=False); ax.grid(alpha=0.25)
    _save(fig, "etc_sweep.png")
    return [{"environment": "bernoulli", "algorithm": f"ETC(m={m})",
             "final_regret": f_, "best_arm_freq_final": np.nan}
            for m, f_ in zip(ms, finals)]


# ================================================= 9. NON-STATIONARY

def experiment_nonstationary(horizon=9000):
    print("\n[9/9] non-stationary regime")
    schedule = [
        np.array([0.8] + [0.4] * (K - 1)),
        np.array([0.3] * 5 + [0.85] + [0.3] * (K - 6)),
        np.array([0.5] * (K - 1) + [0.9]),
    ]
    changes = [3000, 6000]

    builders = {
        "UCB1": lambda r: UCB1(K, rng=r),
        "Thompson": lambda r: ThompsonSampling(K, rng=r),
        "Exp3": lambda r: Exp3(K, horizon=horizon, rng=r),
        "D-UCB (g=0.995)": lambda r: DiscountedUCB(K, gamma=0.995, rng=r),
        "D-UCB (g=0.9999)": lambda r: DiscountedUCB(K, gamma=0.9999, rng=r),
    }
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    rows = []
    for i, (label, build) in enumerate(builders.items()):
        cum = np.zeros((N_RUNS, horizon))
        for run in range(N_RUNS):
            rng = np.random.default_rng(700 + run)
            env = NonStationaryBandit(schedule, changes, rng=rng)
            reg, _ = run_one(build(rng), env, horizon)
            cum[run] = np.cumsum(reg)
        ax.plot(cum.mean(axis=0), label=label, color=PALETTE[i], linewidth=1.4)
        rows.append({"environment": "non-stationary", "algorithm": label,
                     "final_regret": cum.mean(axis=0)[-1],
                     "best_arm_freq_final": np.nan})
        print(f"  {label:22s} regret {cum.mean(axis=0)[-1]:8.1f}")

    for cp in changes:
        ax.axvline(cp, color="black", linestyle=":", linewidth=1.0)
    ax.set_title("Non-stationary: means jump at the dotted lines.\n"
                 "Note UCB1 is MORE robust here than its stationary analysis "
                 "suggests -- see the report.", fontsize=9)
    ax.set_xlabel("t"); ax.set_ylabel("cumulative regret")
    ax.legend(frameon=False, fontsize=8); ax.grid(alpha=0.25)
    _save(fig, "nonstationary.png")
    return rows


# ============================================================== DRIVER

def main():
    os.makedirs(RESULTS, exist_ok=True)
    t0 = time.time()
    rows = []
    rows += experiment_stochastic("bernoulli")
    rows += experiment_stochastic("gaussian")
    rows += experiment_confidence_bounds()
    rows += experiment_adversarial()
    rows += experiment_contextual()
    rows += experiment_best_arm()
    rows += experiment_etc_sweep()
    rows += experiment_nonstationary()

    df = pd.DataFrame(rows)
    path = os.path.join(RESULTS, "summary.csv")
    df.to_csv(path, index=False)
    print(f"\n[out ] {path}")
    print(f"[done] total {time.time() - t0:.0f}s")
    return df


if __name__ == "__main__":
    main()
