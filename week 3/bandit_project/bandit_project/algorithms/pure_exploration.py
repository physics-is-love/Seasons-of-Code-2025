"""
algorithms/pure_exploration.py -- best-arm identification.

A different objective from everything else in this project. Regret
minimisation asks "how much reward do I lose while learning?"; best-arm
identification asks "how many samples until I can NAME the best arm?" You
are allowed to burn reward freely, so the algorithms behave nothing like
UCB1 -- they deliberately over-sample arms that are still ambiguous, which
a regret-minimising algorithm would never do.

Two problem formulations appear here:

  FIXED BUDGET      you get exactly T pulls; maximise P(correct).
                    -> Sequential Halving.
  FIXED CONFIDENCE  achieve P(correct) >= 1 - delta; minimise pulls.
                    -> LUCB, KL-LUCB, lil'UCB.

They are not directly comparable and the report should not pretend they
are: one takes the budget as given and reports accuracy, the others take
accuracy as given and report the budget spent.
"""

import numpy as np

from .stochastic import kl_bernoulli


class SequentialHalving:
    """
    Karnin et al., 2013. Fixed budget T.

    Run ceil(log2 K) rounds. In each, split the remaining budget evenly over
    the surviving arms, then discard the worse half by empirical mean.

    The elegance is that the per-arm sample count roughly doubles each round
    while the number of arms halves, so total spend stays at T/log2(K) per
    round -- budget is automatically concentrated on the arms that are still
    plausible, with no confidence bound and no tuning constant anywhere.
    """

    name = "SequentialHalving"

    def __init__(self, n_arms, budget, rng=None):
        self.n_arms = n_arms
        self.budget = budget
        self.rng = rng or np.random.default_rng()

    def run(self, env):
        S = list(range(self.n_arms))
        R = max(1, int(np.ceil(np.log2(self.n_arms))))
        counts = np.zeros(self.n_arms, dtype=int)
        sums = np.zeros(self.n_arms)
        used = 0

        for r in range(R):
            per_arm = max(1, int(np.floor(self.budget / (len(S) * R))))
            for a in S:
                for _ in range(per_arm):
                    sums[a] += env.pull(a, used)
                    counts[a] += 1
                    used += 1
            means = np.array([sums[a] / max(counts[a], 1) for a in S])
            keep = max(1, len(S) // 2)
            S = [S[i] for i in np.argsort(-means)[:keep]]
            if len(S) == 1:
                break

        return {"best_arm": int(S[0]), "samples": used, "counts": counts,
                "algorithm": self.name}


class LUCB:
    """
    Kalyanakrishnan et al., 2012. Fixed confidence, m = 1.

    Each round: h = the empirical leader, l = the strongest challenger by
    upper bound. Sample BOTH. Stop when LCB(h) > UCB(l).

    Sampling exactly two arms per round is the whole trick. The only way the
    answer can be wrong is if the leader is not really best, and the only
    candidate that could overturn it is the one with the highest upper
    bound -- so those are precisely the two arms whose confidence intervals
    need shrinking, and every other pull would be wasted.
    """

    name = "LUCB"

    def __init__(self, n_arms, delta=0.05, max_samples=200_000, rng=None):
        self.n_arms = n_arms
        self.delta = delta
        self.max_samples = max_samples
        self.rng = rng or np.random.default_rng()

    def beta(self, n, t):
        k1, K = 5.0 / 4.0, self.n_arms
        return np.sqrt(np.log(k1 * K * max(t, 1) ** 4 / self.delta) / (2 * n))

    def run(self, env):
        counts = np.ones(self.n_arms, dtype=int)
        sums = np.array([env.pull(a, 0) for a in range(self.n_arms)])
        used = self.n_arms
        t = 1

        while used < self.max_samples:
            means = sums / counts
            b = np.array([self.beta(counts[a], t) for a in range(self.n_arms)])

            h = int(np.argmax(means))
            ucb = means + b
            ucb_masked = ucb.copy()
            ucb_masked[h] = -np.inf
            l = int(np.argmax(ucb_masked))

            if means[h] - b[h] > means[l] + b[l]:
                break

            for a in (h, l):
                sums[a] += env.pull(a, used)
                counts[a] += 1
                used += 1
            t += 1

        return {"best_arm": int(np.argmax(sums / counts)), "samples": used,
                "counts": counts, "algorithm": self.name}


class KLLUCB(LUCB):
    """
    Kaufmann and Kalyanakrishnan, 2013.

    LUCB with the confidence interval built from the Bernoulli KL divergence
    instead of Hoeffding. Same stopping rule, tighter intervals, so the rule
    fires sooner -- the sample-complexity gap over LUCB is largest when the
    best arm's mean sits near 0 or 1, exactly where Hoeffding's
    distribution-free bound is most wasteful.
    """

    name = "KL-LUCB"

    def _bounds(self, mu, n, level):
        """Bisect for both KL confidence limits around mu."""
        lo_q, hi_q = mu, 1.0
        for _ in range(25):
            mid = 0.5 * (lo_q + hi_q)
            if n * kl_bernoulli(mu, mid) > level:
                hi_q = mid
            else:
                lo_q = mid
        upper = lo_q

        lo_q, hi_q = 0.0, mu
        for _ in range(25):
            mid = 0.5 * (lo_q + hi_q)
            if n * kl_bernoulli(mu, mid) > level:
                lo_q = mid
            else:
                hi_q = mid
        return hi_q, upper

    def run(self, env):
        counts = np.ones(self.n_arms, dtype=int)
        sums = np.array([env.pull(a, 0) for a in range(self.n_arms)])
        used = self.n_arms
        t = 1

        while used < self.max_samples:
            means = sums / counts
            level = np.log(405.5 * self.n_arms * max(t, 1) ** 1.1 / self.delta)
            lows, highs = np.empty(self.n_arms), np.empty(self.n_arms)
            for a in range(self.n_arms):
                lows[a], highs[a] = self._bounds(means[a], counts[a], level)

            h = int(np.argmax(means))
            highs_masked = highs.copy()
            highs_masked[h] = -np.inf
            l = int(np.argmax(highs_masked))

            if lows[h] > highs[l]:
                break

            for a in (h, l):
                sums[a] += env.pull(a, used)
                counts[a] += 1
                used += 1
            t += 1

        return {"best_arm": int(np.argmax(sums / counts)), "samples": used,
                "counts": counts, "algorithm": self.name}


class LilUCB:
    """
    Jamieson et al., 2014.

    Confidence width derived from the Law of the Iterated Logarithm rather
    than a union bound over time:

        w_i = (1 + beta)(1 + sqrt(eps)) sqrt( 2 sigma^2 (1+eps)
                    ln( ln((1+eps) n_i) / delta ) / n_i )

    Why it matters: a union bound over T rounds pays ln(T), which means you
    must know the horizon and you over-pay for it. The LIL is the exact
    almost-sure rate at which a sample mean fluctuates, giving a ln ln n term
    instead. That is anytime-valid -- no horizon needed -- and it is the
    tightest such bound available.

    Stopping: some arm has been pulled more than 1 + lambda times all others
    combined.
    """

    name = "lil'UCB"

    def __init__(self, n_arms, delta=0.05, eps=0.01, beta=1.0, lam=None,
                 sigma=0.5, max_samples=200_000, rng=None):
        self.n_arms = n_arms
        self.delta = delta
        self.eps = eps
        self.beta = beta
        self.sigma = sigma
        self.max_samples = max_samples
        self.rng = rng or np.random.default_rng()
        if lam is None:
            lam = (2 + beta) / beta
            lam = ((2 + beta) / beta) ** 2
        self.lam = lam

    def width(self, n):
        eps, delta = self.eps, self.delta
        inner = np.log((1 + eps) * max(n, 1)) / delta
        inner = max(inner, np.e)                  # keep the outer log positive
        return ((1 + self.beta) * (1 + np.sqrt(eps))
                * np.sqrt(2 * self.sigma ** 2 * (1 + eps)
                          * np.log(inner) / max(n, 1)))

    def run(self, env):
        counts = np.ones(self.n_arms, dtype=int)
        sums = np.array([env.pull(a, 0) for a in range(self.n_arms)])
        used = self.n_arms

        while used < self.max_samples:
            total = counts.sum()
            if np.any(counts >= 1 + self.lam * (total - counts)):
                break
            means = sums / counts
            idx = means + np.array([self.width(c) for c in counts])
            a = int(np.argmax(idx))
            sums[a] += env.pull(a, used)
            counts[a] += 1
            used += 1

        return {"best_arm": int(np.argmax(counts)), "samples": used,
                "counts": counts, "algorithm": self.name}
