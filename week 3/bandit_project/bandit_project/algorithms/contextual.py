"""
algorithms/contextual.py -- LinUCB and contextual baselines.

The contextual setting breaks the assumption every algorithm in
stochastic.py rests on. There, each arm has one true mean and the job is to
find it. Here the reward depends on an observed context, so no arm is best
unconditionally -- an algorithm tracking a single scalar per arm is not
merely worse, it is solving the wrong problem, and the experiment shows it
converging to a flat, badly suboptimal policy.
"""

import numpy as np


class LinUCB:
    """
    Disjoint LinUCB (Li et al., 2010).

    Each arm keeps its own ridge regression:
        A_a = I + sum x x^T,   b_a = sum r x,   theta_a = A_a^-1 b_a
        p_a = theta_a . x + alpha * sqrt(x^T A_a^-1 x)

    The bonus term is the standard error of the ridge prediction AT THIS
    CONTEXT. That is the key idea and the reason this generalises: uncertainty
    is directional. An arm can be well understood along the feature directions
    seen so far and still be wide open along a direction the context is now
    pointing in, and the bonus fires exactly there.

    A_inv is maintained directly via Sherman-Morrison, so an update costs
    O(d^2) rather than the O(d^3) of re-inverting each round.
    """

    def __init__(self, n_arms, dim, alpha=1.0, rng=None):
        self.n_arms = n_arms
        self.dim = dim
        self.alpha = alpha
        self.rng = rng or np.random.default_rng()
        self.name = f"LinUCB(a={alpha})"
        self.reset()

    def reset(self):
        self.A_inv = np.array([np.eye(self.dim) for _ in range(self.n_arms)])
        self.b = np.zeros((self.n_arms, self.dim))
        self.counts = np.zeros(self.n_arms, dtype=int)
        self.t = 0
        self._last_widths = np.zeros(self.n_arms)

    def select_arm(self, context):
        x = np.asarray(context, dtype=float)
        scores = np.empty(self.n_arms)
        for a in range(self.n_arms):
            theta = self.A_inv[a] @ self.b[a]
            width = np.sqrt(max(x @ self.A_inv[a] @ x, 0.0))
            self._last_widths[a] = width
            scores[a] = theta @ x + self.alpha * width
        return int(np.argmax(scores))

    def update(self, arm, context, reward):
        x = np.asarray(context, dtype=float)
        Ai = self.A_inv[arm]
        Aix = Ai @ x
        # Sherman-Morrison rank-1 update of the inverse
        self.A_inv[arm] = Ai - np.outer(Aix, Aix) / (1.0 + x @ Aix)
        self.b[arm] += reward * x
        self.counts[arm] += 1
        self.t += 1

    def confidence_width(self):
        return self._last_widths


class LinEpsilonGreedy:
    """Ridge regression per arm, epsilon-greedy action selection."""

    def __init__(self, n_arms, dim, epsilon=0.1, rng=None):
        self.n_arms = n_arms
        self.dim = dim
        self.epsilon = epsilon
        self.rng = rng or np.random.default_rng()
        self.name = f"LinEpsGreedy({epsilon})"
        self.reset()

    def reset(self):
        self.A_inv = np.array([np.eye(self.dim) for _ in range(self.n_arms)])
        self.b = np.zeros((self.n_arms, self.dim))
        self.counts = np.zeros(self.n_arms, dtype=int)
        self.t = 0

    def select_arm(self, context):
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_arms))
        x = np.asarray(context, dtype=float)
        scores = np.array([(self.A_inv[a] @ self.b[a]) @ x
                           for a in range(self.n_arms)])
        return int(np.argmax(scores))

    def update(self, arm, context, reward):
        x = np.asarray(context, dtype=float)
        Ai = self.A_inv[arm]
        Aix = Ai @ x
        self.A_inv[arm] = Ai - np.outer(Aix, Aix) / (1.0 + x @ Aix)
        self.b[arm] += reward * x
        self.counts[arm] += 1
        self.t += 1


class ContextBlindUCB:
    """
    UCB1 that ignores the context entirely.

    Not a strawman -- it is the control. Its regret curve is the cost of
    modelling the problem wrongly, and having it on the plot is what turns
    'LinUCB works' into 'LinUCB works BECAUSE it uses the context'.
    """

    def __init__(self, n_arms, dim=None, alpha=2.0, rng=None):
        self.n_arms = n_arms
        self.alpha = alpha
        self.rng = rng or np.random.default_rng()
        self.name = "UCB1 (context-blind)"
        self.reset()

    def reset(self):
        self.counts = np.zeros(self.n_arms, dtype=int)
        self.values = np.zeros(self.n_arms)
        self.t = 0

    def select_arm(self, context=None):
        untried = np.where(self.counts == 0)[0]
        if len(untried):
            return int(untried[0])
        width = np.sqrt(self.alpha * np.log(max(self.t, 2)) / self.counts)
        return int(np.argmax(self.values + width))

    def update(self, arm, context, reward):
        self.t += 1
        self.counts[arm] += 1
        self.values[arm] += (reward - self.values[arm]) / self.counts[arm]
