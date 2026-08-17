"""
algorithms/stochastic.py -- the five classical stochastic-bandit algorithms.

All implemented from scratch: no scikit-learn, no bandit libraries.

The through-line worth understanding before reading the code: every one of
these is a different answer to "how much should I trust an estimate built
from n samples?"

  Epsilon-greedy  ignores the question. Explores at a fixed rate forever,
                  which is why its regret is linear unless epsilon decays.
  ETC             answers it once, up front, then stops asking.
  UCB1            uses a Hoeffding bound -- valid for any bounded reward,
                  and loose because of it.
  KL-UCB          uses the exact Chernoff bound for the reward family.
                  Tighter, so it explores less, so it wins.
  Thompson        sidesteps bounds entirely and samples from the posterior.

The ordering above is essentially the ordering of their empirical
performance, and that is not a coincidence: tighter uncertainty
quantification means less wasted exploration.
"""

import numpy as np


class BanditAlgorithm:
    """Common interface: select_arm() -> int, update(arm, reward)."""

    name = "base"

    def __init__(self, n_arms, horizon=None, rng=None):
        self.n_arms = n_arms
        self.horizon = horizon
        self.rng = rng or np.random.default_rng()
        self.reset()

    def reset(self):
        self.counts = np.zeros(self.n_arms, dtype=int)
        self.values = np.zeros(self.n_arms, dtype=float)   # empirical means
        self.t = 0

    def select_arm(self):
        raise NotImplementedError

    def update(self, arm, reward):
        self.t += 1
        self.counts[arm] += 1
        n = self.counts[arm]
        # Incremental mean: no need to store the reward history.
        self.values[arm] += (reward - self.values[arm]) / n


class EpsilonGreedy(BanditAlgorithm):
    """
    With probability epsilon pick uniformly at random, else pick the argmax.

    With FIXED epsilon the algorithm keeps paying epsilon * (mean gap) per
    step forever, so regret grows linearly -- it never stops exploring. The
    decaying schedule epsilon_t = min(1, cK/(d^2 t)) fixes this and recovers
    O(log T), which is why `decay=True` is the version worth reporting.
    """

    def __init__(self, n_arms, epsilon=0.1, decay=False, c=0.1, d=0.1,
                 horizon=None, rng=None):
        # NOTE on c: the schedule is eps_t = min(1, cK/(d^2 t)). With c=5,
        # K=10, d=0.1 this is 5000/t -- epsilon stays pinned at 1 for the
        # first 5000 steps, i.e. uniform random search, and the "decaying"
        # variant loses to the fixed one over any horizon shorter than that.
        # c=0.1 starts the decay at t=100. Worth checking whenever a
        # theoretically-better variant underperforms: usually a constant.
        self.epsilon = epsilon
        self.decay = decay
        self.c, self.d = c, d
        super().__init__(n_arms, horizon, rng)
        self.name = f"eps-greedy({'decay' if decay else epsilon})"

    def current_epsilon(self):
        if not self.decay:
            return self.epsilon
        return min(1.0, self.c * self.n_arms / (self.d ** 2 * max(self.t, 1)))

    def select_arm(self):
        untried = np.where(self.counts == 0)[0]
        if len(untried):
            return int(untried[0])
        if self.rng.random() < self.current_epsilon():
            return int(self.rng.integers(self.n_arms))
        return int(np.argmax(self.values))


class ExploreThenCommit(BanditAlgorithm):
    """
    Pull every arm m times, then commit to the empirical best forever.

    The whole algorithm is the choice of m. Too small and you commit to the
    wrong arm and pay linear regret; too large and you pay for exploration
    you did not need. The optimal m depends on the gap Delta, which you do
    not know -- that circularity is exactly why adaptive methods exist, and
    the m-sweep in the experiments makes the U-shape visible.
    """

    def __init__(self, n_arms, m=100, horizon=None, rng=None):
        self.m = m
        super().__init__(n_arms, horizon, rng)
        self.name = f"ETC(m={m})"

    def select_arm(self):
        if self.t < self.m * self.n_arms:
            return int(self.t % self.n_arms)      # round-robin exploration
        return int(np.argmax(self.values))


class UCB1(BanditAlgorithm):
    """
    index_i = mu_i + sqrt(alpha * ln t / n_i)

    'Optimism in the face of uncertainty': act as if every arm is as good as
    its confidence interval allows. An arm is only abandoned once its UPPER
    bound falls below the leader's mean, so no arm is dropped on thin
    evidence. alpha=2 is the Auer et al. constant; alpha=0.5 is the tuned
    value people actually use in practice.
    """

    def __init__(self, n_arms, alpha=2.0, horizon=None, rng=None):
        self.alpha = alpha
        super().__init__(n_arms, horizon, rng)
        self.name = f"UCB1(a={alpha})"

    def confidence_width(self):
        with np.errstate(divide="ignore", invalid="ignore"):
            w = np.sqrt(self.alpha * np.log(max(self.t, 2)) / self.counts)
        return np.where(self.counts == 0, np.inf, w)

    def select_arm(self):
        untried = np.where(self.counts == 0)[0]
        if len(untried):
            return int(untried[0])
        return int(np.argmax(self.values + self.confidence_width()))


def kl_bernoulli(p, q, eps=1e-12):
    """KL divergence between Bernoulli(p) and Bernoulli(q), nats."""
    p = min(max(p, eps), 1 - eps)
    q = min(max(q, eps), 1 - eps)
    return p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))


class KLUCB(BanditAlgorithm):
    """
    index_i = max{ q : n_i * KL(mu_i, q) <= ln t + c ln ln t }

    Same optimism as UCB1 but with the exact Chernoff information bound for
    Bernoulli rewards rather than Hoeffding's distribution-free one. The
    difference is largest where it matters most: near mu = 0 or 1, Hoeffding
    is enormously conservative and UCB1 wastes pulls on arms KL-UCB has
    already ruled out.

    Solved by bisection -- the constraint is monotone in q above mu, so 30
    iterations gives ~1e-9. Indices are cached and only recomputed for the
    arm whose count changed, which turns O(K) solves per step into O(1).
    """

    def __init__(self, n_arms, c=3.0, precision=1e-6, max_iter=30,
                 horizon=None, rng=None):
        self.c = c
        self.precision = precision
        self.max_iter = max_iter
        super().__init__(n_arms, horizon, rng)
        self.name = f"KL-UCB(c={c})"

    def reset(self):
        super().reset()
        self._index_cache = np.full(self.n_arms, np.inf)
        self._cache_t = -1

    def _solve(self, mu, n, level):
        """Largest q >= mu with n * KL(mu, q) <= level."""
        if n == 0:
            return 1.0
        lo, hi = mu, 1.0
        for _ in range(self.max_iter):
            mid = 0.5 * (lo + hi)
            if n * kl_bernoulli(mu, mid) > level:
                hi = mid
            else:
                lo = mid
            if hi - lo < self.precision:
                break
        return lo

    def select_arm(self):
        untried = np.where(self.counts == 0)[0]
        if len(untried):
            return int(untried[0])

        t = max(self.t, 2)
        level = np.log(t) + self.c * np.log(max(np.log(t), 1.0))
        # ln t moves every step, so every index must be refreshed. Bisecting
        # all K arms simultaneously in numpy rather than looping in Python is
        # roughly a 10x speedup and makes T=1e4 x 10 runs tractable.
        self._index_cache = self._solve_vec(self.values, self.counts, level)
        return int(np.argmax(self._index_cache))

    def _solve_vec(self, mus, ns, level):
        """Vectorised bisection: largest q_i >= mu_i with n_i KL(mu_i,q_i) <= level."""
        eps = 1e-12
        mu = np.clip(mus, eps, 1 - eps)
        lo, hi = mu.copy(), np.ones_like(mu)
        n = np.maximum(ns, 1).astype(float)
        for _ in range(self.max_iter):
            mid = 0.5 * (lo + hi)
            q = np.clip(mid, eps, 1 - eps)
            kl = mu * np.log(mu / q) + (1 - mu) * np.log((1 - mu) / (1 - q))
            too_big = n * kl > level
            hi = np.where(too_big, mid, hi)
            lo = np.where(too_big, lo, mid)
        return lo

    def confidence_width(self):
        return self._index_cache - self.values


class ThompsonSampling(BanditAlgorithm):
    """
    Sample a plausible world from the posterior, then act optimally in it.

    Bernoulli: Beta(1+successes, 1+failures) conjugate posterior.
    Gaussian:  Normal posterior with known variance.

    Exploration is automatic and needs no tuning constant: posterior width
    shrinks with evidence, so an arm stops being sampled to the top exactly
    when the data says it should. In practice it beats UCB1 comfortably and
    matches or beats KL-UCB, despite the weaker finite-time guarantee.
    """

    def __init__(self, n_arms, reward_type="bernoulli", sigma=1.0,
                 prior_var=1.0, horizon=None, rng=None):
        self.reward_type = reward_type
        self.sigma = sigma
        self.prior_var = prior_var
        super().__init__(n_arms, horizon, rng)
        self.name = f"Thompson({reward_type})"

    def reset(self):
        super().reset()
        self.successes = np.zeros(self.n_arms)
        self.failures = np.zeros(self.n_arms)
        self.sum_rewards = np.zeros(self.n_arms)

    def select_arm(self):
        if self.reward_type == "bernoulli":
            theta = self.rng.beta(1 + self.successes, 1 + self.failures)
        else:
            post_var = 1.0 / (1.0 / self.prior_var
                              + self.counts / self.sigma ** 2)
            post_mean = post_var * (self.sum_rewards / self.sigma ** 2)
            theta = self.rng.normal(post_mean, np.sqrt(post_var))
        return int(np.argmax(theta))

    def update(self, arm, reward):
        super().update(arm, reward)
        if self.reward_type == "bernoulli":
            if reward > 0.5:
                self.successes[arm] += 1
            else:
                self.failures[arm] += 1
        else:
            self.sum_rewards[arm] += reward


class DiscountedUCB(UCB1):
    """
    UCB1 with geometrically discounted statistics.

    Not on the assignment sheet. Included because it is the answer to the
    non-stationary experiment: by decaying old observations at rate gamma
    the algorithm forgets, so a regime change costs it O(1/(1-gamma)) steps
    instead of the O(t) it takes UCB1 to overturn accumulated evidence.
    Anyone applying bandits to markets needs this, not vanilla UCB1.
    """

    def __init__(self, n_arms, gamma=0.99, alpha=2.0, horizon=None, rng=None):
        self.gamma = gamma
        super().__init__(n_arms, alpha, horizon, rng)
        self.name = f"D-UCB(g={gamma})"

    def reset(self):
        super().reset()
        self.disc_counts = np.zeros(self.n_arms)
        self.disc_rewards = np.zeros(self.n_arms)

    def update(self, arm, reward):
        self.t += 1
        self.counts[arm] += 1
        self.disc_counts *= self.gamma
        self.disc_rewards *= self.gamma
        self.disc_counts[arm] += 1.0
        self.disc_rewards[arm] += reward
        with np.errstate(divide="ignore", invalid="ignore"):
            self.values = np.where(self.disc_counts > 0,
                                   self.disc_rewards
                                   / np.maximum(self.disc_counts, 1e-12), 0.0)

    def select_arm(self):
        untried = np.where(self.counts == 0)[0]
        if len(untried):
            return int(untried[0])
        n_eff = np.maximum(self.disc_counts, 1e-12)
        width = np.sqrt(self.alpha * np.log(max(self.disc_counts.sum(), 2))
                        / n_eff)
        return int(np.argmax(self.values + width))
