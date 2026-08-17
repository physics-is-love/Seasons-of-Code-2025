"""
algorithms/adversarial.py -- Weighted Majority and Exp3.

These two are often taught together and are constantly confused, so the
distinction is worth being blunt about:

  WEIGHTED MAJORITY is a FULL-INFORMATION algorithm. After acting you observe
  what EVERY expert would have earned. That is a much stronger feedback model
  than the bandit one, and it buys a much better bound: regret O(sqrt(T ln K))
  with no dependence on K beyond the log.

  EXP3 is the BANDIT version of the same idea. You observe only the arm you
  pulled. It recovers the missing information with an importance-weighted
  estimator -- divide the observed reward by the probability of having picked
  that arm, which is unbiased but high variance -- and pays for it with an
  extra sqrt(K): regret O(sqrt(TK ln K)).

Putting WM on a bandit problem would be cheating, and putting Exp3 on a
full-information problem would be leaving information on the table. The
experiments keep them in their own settings and say so.
"""

import numpy as np


class WeightedMajority:
    """
    Randomised Weighted Majority over K experts, full information.

    w_i <- w_i * (1 - eta * loss_i), act by sampling proportional to w.

    The multiplicative update is the entire algorithm: an expert's weight
    decays exponentially in its cumulative loss, so the distribution
    concentrates on whoever has been right, at a rate set by eta. eta =
    sqrt(ln K / T) is the standard tuning and balances how fast you can adapt
    against how badly a single bad round can mislead you.
    """

    def __init__(self, n_experts, eta=None, horizon=None, rng=None):
        self.n_experts = n_experts
        self.horizon = horizon
        self.rng = rng or np.random.default_rng()
        self.eta = eta if eta is not None else \
            min(0.5, np.sqrt(np.log(max(n_experts, 2)) / max(horizon or 1000, 1)))
        self.name = f"WeightedMajority(eta={self.eta:.3f})"
        self.reset()

    def reset(self):
        self.weights = np.ones(self.n_experts)
        self.t = 0
        self.counts = np.zeros(self.n_experts, dtype=int)

    def probabilities(self):
        return self.weights / self.weights.sum()

    def select_arm(self):
        return int(self.rng.choice(self.n_experts, p=self.probabilities()))

    def update_full(self, losses):
        """losses: length-K vector in [0,1]. Full-information update."""
        losses = np.clip(np.asarray(losses, dtype=float), 0.0, 1.0)
        self.weights *= (1.0 - self.eta * losses)
        # Renormalise to stop the weights underflowing over a long horizon.
        self.weights = np.maximum(self.weights, 1e-300)
        self.weights /= self.weights.max()
        self.t += 1

    def update(self, arm, reward):
        self.counts[arm] += 1


class Exp3:
    """
    Exponential-weight algorithm for Exploration and Exploitation.

    p_i = (1 - gamma) * w_i / sum(w) + gamma / K
    on pulling arm a with reward x:  xhat_a = x / p_a,  w_a *= exp(gamma * xhat_a / K)

    Two things carry the whole algorithm. The gamma/K floor guarantees every
    arm keeps a minimum selection probability, which bounds the variance of
    the importance-weighted estimate -- without it, dividing by a tiny p_a
    would blow up. And the estimator is unbiased by construction: E[xhat_a] =
    p_a * (x / p_a) = x, so the weights track true cumulative reward in
    expectation even though only one arm is ever observed.
    """

    def __init__(self, n_arms, gamma=None, horizon=None, rng=None):
        self.n_arms = n_arms
        self.horizon = horizon
        self.rng = rng or np.random.default_rng()
        if gamma is None:
            T = max(horizon or 10000, 2)
            # gamma = sqrt(K ln K / ((e-1) T)), the Auer et al. tuning
            gamma = min(1.0, np.sqrt(n_arms * np.log(n_arms)
                                     / ((np.e - 1) * T)))
        self.gamma = gamma
        self.name = f"Exp3(g={self.gamma:.3f})"
        self.reset()

    def reset(self):
        # Work in log-space: raw weights overflow within a few thousand steps.
        self.log_weights = np.zeros(self.n_arms)
        self.counts = np.zeros(self.n_arms, dtype=int)
        self.values = np.zeros(self.n_arms)
        self.t = 0
        self._probs = np.full(self.n_arms, 1.0 / self.n_arms)

    def probabilities(self):
        lw = self.log_weights - self.log_weights.max()
        w = np.exp(lw)
        w /= w.sum()
        self._probs = (1 - self.gamma) * w + self.gamma / self.n_arms
        return self._probs

    def select_arm(self):
        return int(self.rng.choice(self.n_arms, p=self.probabilities()))

    def update(self, arm, reward):
        self.t += 1
        self.counts[arm] += 1
        n = self.counts[arm]
        self.values[arm] += (reward - self.values[arm]) / n

        p = max(self._probs[arm], 1e-12)
        estimated = reward / p                      # unbiased estimate
        self.log_weights[arm] += self.gamma * estimated / self.n_arms
        self.log_weights -= self.log_weights.max()  # keep it numerically sane


class Exp3P(Exp3):
    """
    Exp3.P -- Exp3 with an optimistic bonus added to the reward estimate.

    Exp3 controls regret in EXPECTATION; a single unlucky run can still be
    bad. Exp3.P adds beta/p_a to the estimate, which makes the bound hold
    with high probability instead. Included because 'works on average' is not
    a property anyone deploying capital should be satisfied with.
    """

    def __init__(self, n_arms, gamma=None, beta=None, horizon=None, rng=None):
        super().__init__(n_arms, gamma, horizon, rng)
        T = max(horizon or 10000, 2)
        self.beta = beta if beta is not None else np.sqrt(np.log(n_arms / 0.05) / (n_arms * T))
        self.name = f"Exp3.P(g={self.gamma:.3f})"

    def update(self, arm, reward):
        self.t += 1
        self.counts[arm] += 1
        n = self.counts[arm]
        self.values[arm] += (reward - self.values[arm]) / n

        p = np.maximum(self._probs, 1e-12)
        estimated = np.zeros(self.n_arms)
        estimated[arm] = reward / p[arm]
        estimated += self.beta / p                  # high-probability bonus
        self.log_weights += self.gamma * estimated / self.n_arms
        self.log_weights -= self.log_weights.max()
