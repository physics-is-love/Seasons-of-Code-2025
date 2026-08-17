# Assignment 3 — Bandit Algorithms

Twelve multi-armed bandit algorithms implemented from scratch in NumPy. No
scikit-learn, no `mab`, no RL libraries — the core logic of every algorithm
is in this repository.

## Structure

```
bandit_project/
├── algorithms/
│   ├── stochastic.py         Epsilon-Greedy, ETC, UCB1, KL-UCB, Thompson, D-UCB
│   ├── adversarial.py        Weighted Majority, Exp3, Exp3.P
│   ├── contextual.py         LinUCB, Lin-eps-greedy, context-blind UCB1
│   └── pure_exploration.py   Sequential Halving, LUCB, KL-LUCB, lil'UCB
├── environments.py           Bernoulli, Gaussian, adversarial, non-stationary, linear
├── experiments.py            all nine experiments + plots + summary table
├── make_report.py            builds report.pdf from the actual results
├── results/                  plots, summary.csv, run.log, report.pdf
└── README.md
```

## Running

```bash
pip install numpy scipy matplotlib pandas reportlab
python experiments.py        # ~2 minutes, writes everything to results/
python make_report.py        # builds results/report.pdf
```

Or in one step:

```bash
python run_all.py
```

`N_RUNS` at the top of `experiments.py` controls averaging (default 10). Raise
it for smoother curves; KL-UCB dominates the runtime.

## Algorithm coverage

| # | Algorithm | Setting | File |
|---|---|---|---|
| 1 | Epsilon-Greedy (fixed + decaying) | stochastic | `stochastic.py` |
| 2 | Explore-Then-Commit | stochastic | `stochastic.py` |
| 3 | UCB1 | stochastic | `stochastic.py` |
| 4 | KL-UCB | stochastic | `stochastic.py` |
| 5 | Thompson Sampling (Bernoulli + Gaussian) | stochastic | `stochastic.py` |
| 6 | Weighted Majority | full information | `adversarial.py` |
| 7 | Exp3 (+ Exp3.P) | adversarial bandit | `adversarial.py` |
| 8 | LinUCB | contextual | `contextual.py` |
| 9 | Sequential Halving | fixed budget BAI | `pure_exploration.py` |
| 10 | LUCB | fixed confidence BAI | `pure_exploration.py` |
| 11 | KL-LUCB | fixed confidence BAI | `pure_exploration.py` |
| 12 | lil'UCB | fixed confidence BAI | `pure_exploration.py` |

Discounted UCB and Exp3.P are extras, used in the non-stationary experiment.

## Experiments

1. **Cumulative regret** — Bernoulli, K=10, T=10⁴, averaged over independent seeds
2. **Cumulative regret** — Gaussian, same setup
3. **Best-arm selection frequency** — 200-step rolling window
4. **Confidence bounds vs observed rewards** — UCB1 and KL-UCB index tracking
5. **Adversarial** — Exp3 vs UCB1 vs Thompson on a trap sequence
6. **Full information** — Weighted Majority at three learning rates
7. **Contextual** — LinUCB vs baselines vs a context-blind control
8. **Best-arm identification** — all four pure-exploration algorithms
9. **ETC budget sweep** and **non-stationary regime** (beyond the brief)

## Headline results

Bernoulli, K=10, T=10⁴, regret at horizon (lower is better):

| Algorithm | Regret | Best-arm freq |
|---|---|---|
| Thompson Sampling | **57** | 99.7% |
| KL-UCB | 101 | 99.1% |
| eps-greedy (decaying) | 252 | 99.0% |
| UCB1 | 357 | 94.3% |
| ETC (m=100) | 449 | 100% |
| eps-greedy (0.1) | 512 | 91.3% |

The ordering tracks how tightly each algorithm quantifies uncertainty.
KL-UCB beats UCB1 because the Bernoulli KL bound is tighter than Hoeffding's
distribution-free one, so it wastes fewer pulls ruling out bad arms. Thompson
beats both by sidestepping worst-case bounds entirely.

Best-arm identification on a solvable instance (Δ=0.15, δ=0.1):

| Algorithm | Accuracy | Mean samples |
|---|---|---|
| KL-LUCB | 100% | **4,374** |
| lil'UCB | 100% | 8,456 |
| LUCB | 100% | 9,708 |
| Sequential Halving | 100% | 15,000 (fixed budget) |

Sequential Halving is **not** directly comparable — it is a fixed-budget
algorithm and spends whatever you give it. The other three are fixed
confidence and stop when the evidence is sufficient.

## Notes on things that bite

Three bugs found while building this, all of which produce plausible-looking
output:

- **Epsilon decay constant.** `eps_t = min(1, cK/(d²t))` with the textbook
  c=5, K=10, d=0.1 gives 5000/t — epsilon pinned at 1 for the first 5000
  steps, i.e. uniform random search. The "improved" variant lost to the fixed
  one. Whenever a theoretically-better method underperforms, check the
  constants before the theory.
- **Degenerate adversarial instance.** Rotating leadership over all K arms
  with a period dividing T gives every arm identical cumulative reward, so
  best-in-hindsight equals the average and regret collapses to ~0 for every
  algorithm. The benchmark measured nothing.
- **Unsolvable BAI instance.** With Δ=0.02 and δ=0.05 every fixed-confidence
  algorithm exhausts any sane budget and reports the cap — so the experiment
  measures the cap, not the algorithm.

## Honest finding on non-stationarity

The textbook expectation is that UCB1 and Thompson fail under regime change
while discounted variants adapt. That is **not** what the experiment shows.
UCB1's logarithmic exploration keeps it revisiting abandoned arms, so it
recovers from piecewise shifts quickly (regret 393). Thompson Sampling, which
concentrates far harder, degrades three times worse (1,310). Discounted UCB
only matches UCB1 when γ is tuned to the change frequency — at γ=0.995 it is
*seven times worse* than plain UCB1, because a 200-step effective window
cannot estimate ten arms.

The lesson is not "use discounting". It is that the forgetting rate is
another hyperparameter you do not know, and getting it wrong costs more than
not forgetting at all.
