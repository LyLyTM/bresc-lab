"""Exact finite model of remasking samplers for masked diffusion.

Self-formalised from the abstract of "MCMC-Guided Remasking for Discrete
Diffusion: Bias-Controlled Parallel Inference" (Lou, Wang, Chen, Rhee,
arXiv:2612.39913).  Only the abstract was read; nothing here reproduces
the paper's sampler, proofs, or OpenWebText/LLaDA benchmarks.

Model
-----
State space: binary sequences ``x in {0,1}^n`` (n = 1..4 in practice).
Target distribution ``pi(x) ∝ w(x)`` with rational weights of Ising type

    w(x) = prod_i h_i(x_i) * prod_{i<j} J_ij^[x_i == x_j],

all parameters ``Fraction``.  The denoiser is idealised: refilling a
remasked coordinate samples from the *true* conditional
``p_i(v | x_-i)`` (a model-error variant mixes the conditional with the
uniform distribution).

Kernels (all exact rational transition matrices)
-------------------------------------------------
- ``gibbs_random_scan``   : pick a coordinate uniformly, resample it.
- ``gibbs_systematic``    : resample coordinates 0..n-1 in order.
- ``parallel_gibbs``      : resample *every* coordinate simultaneously
  from conditionals evaluated at the old state (Jacobi update).
- ``remask_kernel(rho)``  : pick a coordinate uniformly; with
  probability ``rho_i(x)`` remask it and refill from the conditional,
  otherwise keep it.  ``rho`` families:
    * ``rho_naive_confidence`` : rho = 1 - p_i(x_i | x_-i)
      (remask tokens the model finds unlikely -- value-dependent);
    * ``rho_naive_token``      : rho depends on the token identity;
    * ``rho_balanced``         : rho = u_i / (u_i + c) with
      ``u_i = 1 - sum_v p_i(v|x_-i)^2`` (context-only uncertainty);
    * ``rho_constant``         : lazy Gibbs.
- ``parallel_remask(rho)``: every coordinate independently remasks with
  probability ``rho_i(x)`` and refills from the stale context.
- ``subset_parallel(S)``  : resample exactly the coordinates in ``S``
  simultaneously (block update; exact iff ``S`` is an independent set).
- ``mixture``             : convex combination of kernels.

Key exact fact (verified by census in the tests): a coordinate remask
kernel satisfies detailed balance w.r.t. ``pi`` iff ``rho_i(x)`` does
not depend on the current token ``x_i`` given the context ``x_-i``,
because ``pi(x) p_i(y_i|x_-i) = pi(x_-i) p_i(x_i|x_-i) p_i(y_i|x_-i)``
is symmetric in ``x_i, y_i``.  Confidence-based remasking violates this
(drift bias); simultaneous updates of coupled coordinates violate it
even when every ``rho_i`` is context-only (staleness bias).

Everything is computed with ``fractions.Fraction``; stationary
distributions come from exact Gaussian elimination.
"""

from fractions import Fraction
from itertools import product

F = Fraction


# ---------------------------------------------------------------- states

def states(n):
    """All binary sequences of length n, as tuples, lexicographic."""
    return list(product((0, 1), repeat=n))


def flip(x, i, v):
    y = list(x)
    y[i] = v
    return tuple(y)


# ---------------------------------------------------------------- target

class Target:
    """pi(x) ∝ prod_i h_i(x_i) * prod_{i<j} J_ij^[x_i == x_j]."""

    def __init__(self, h, J):
        # h: list of (h_i(0), h_i(1)); J: dict (i, j) -> Fraction, i < j
        self.n = len(h)
        self.h = [(F(a), F(b)) for a, b in h]
        self.J = {(i, j): F(v) for (i, j), v in J.items()}
        self.states = states(self.n)
        self.index = {x: k for k, x in enumerate(self.states)}
        w = {x: self.weight(x) for x in self.states}
        z = sum(w.values())
        self.pi = {x: w[x] / z for x in self.states}

    def weight(self, x):
        w = F(1)
        for i in range(self.n):
            w *= self.h[i][x[i]]
        for (i, j), jv in self.J.items():
            if x[i] == x[j]:
                w *= jv
        return w

    def conditional(self, i, x):
        """(p_i(0|x_-i), p_i(1|x_-i)) exact."""
        w0 = self.weight(flip(x, i, 0))
        w1 = self.weight(flip(x, i, 1))
        return (w0 / (w0 + w1), w1 / (w0 + w1))

    def marginals(self):
        m = []
        for i in range(self.n):
            p1 = sum(p for x, p in self.pi.items() if x[i] == 1)
            m.append((F(1) - p1, p1))
        return m

    def product_of_marginals(self):
        """Distribution of one fully parallel generation pass."""
        m = self.marginals()
        dist = {}
        for x in self.states:
            p = F(1)
            for i in range(self.n):
                p *= m[i][x[i]]
            dist[x] = p
        return dist


def chain_target(n, J, h1=None):
    """Path graph 0-1-...-n-1 with coupling J on each edge.

    h1: optional list of h_i(1)/h_i(0) ratios (default all 1).
    """
    h = [(F(1), F(1))] * n
    if h1 is not None:
        h = [(F(1), F(r)) for r in h1]
    edges = {(i, i + 1): F(J) for i in range(n - 1)}
    return Target(h, edges)


def complete_target(n, J, h1=None):
    h = [(F(1), F(1))] * n
    if h1 is not None:
        h = [(F(1), F(r)) for r in h1]
    edges = {(i, j): F(J) for i in range(n) for j in range(i + 1, n)}
    return Target(h, edges)


# ---------------------------------------------------------------- kernels
# A kernel is a dict {(x, y): Fraction} of nonzero entries, or a dense
# list-of-lists matrix aligned with target.states.  We use dense matrices
# (<= 16 states) for simplicity and exactness.

def zero_matrix(t):
    m = len(t.states)
    return [[F(0)] * m for _ in range(m)]


def identity(t):
    P = zero_matrix(t)
    for k in range(len(t.states)):
        P[k][k] = F(1)
    return P


def compose(P, Q):
    """Matrix product P then Q."""
    m = len(P)
    R = [[F(0)] * m for _ in range(m)]
    for a in range(m):
        for b in range(m):
            if P[a][b]:
                pab = P[a][b]
                row = Q[b]
                ra = R[a]
                for c in range(m):
                    if row[c]:
                        ra[c] += pab * row[c]
    return R


def mixture(pairs):
    """Convex combination [(weight, kernel), ...]."""
    m = len(pairs[0][1])
    R = [[F(0)] * m for _ in range(m)]
    for w, P in pairs:
        w = F(w)
        for a in range(m):
            for b in range(m):
                if P[a][b]:
                    R[a][b] += w * P[a][b]
    return R


def coord_update(t, i, cond=None):
    """Resample coordinate i from its conditional (Gibbs step)."""
    P = zero_matrix(t)
    for x in t.states:
        p = cond(i, x) if cond else t.conditional(i, x)
        a = t.index[x]
        for v in (0, 1):
            P[a][t.index[flip(x, i, v)]] += p[v]
    return P


def gibbs_random_scan(t, cond=None):
    return mixture([(F(1, t.n), coord_update(t, i, cond))
                    for i in range(t.n)])


def gibbs_systematic(t, cond=None):
    P = identity(t)
    for i in range(t.n):
        P = compose(P, coord_update(t, i, cond))
    return P


def parallel_gibbs(t, cond=None):
    """Resample all coordinates at once from stale-context conditionals."""
    P = zero_matrix(t)
    for x in t.states:
        ps = [cond(i, x) if cond else t.conditional(i, x)
              for i in range(t.n)]
        a = t.index[x]
        for y in t.states:
            p = F(1)
            for i in range(t.n):
                p *= ps[i][y[i]]
            if p:
                P[a][t.index[y]] += p
    return P


def subset_parallel(t, S, cond=None):
    """Resample exactly the coordinates in S simultaneously."""
    S = list(S)
    P = zero_matrix(t)
    for x in t.states:
        ps = {i: (cond(i, x) if cond else t.conditional(i, x)) for i in S}
        a = t.index[x]
        for vals in product((0, 1), repeat=len(S)):
            y = list(x)
            p = F(1)
            for i, v in zip(S, vals):
                y[i] = v
                p *= ps[i][v]
            if p:
                P[a][t.index[tuple(y)]] += p
    return P


# ------------------------------------------------------------- rho rules
# rho(t, i, x) -> Fraction in [0, 1]: probability of remasking coord i
# in state x (and refilling from the conditional).

def rho_constant(c):
    c = F(c)
    return lambda t, i, x: c


def rho_naive_confidence(t, i, x):
    """Remask with prob 1 - confidence in the current token."""
    return F(1) - t.conditional(i, x)[x[i]]


def rho_naive_token(r0, r1):
    """Remask token 0 with prob r0, token 1 with prob r1."""
    r = (F(r0), F(r1))
    return lambda t, i, x: r[x[i]]


def uncertainty(t, i, x):
    """Context-only uncertainty u_i = 1 - sum_v p_i(v|x_-i)^2 in [0, 1/2]."""
    p = t.conditional(i, x)
    return F(1) - p[0] * p[0] - p[1] * p[1]


def rho_balanced(c):
    """Entropy-balanced style: rho = u_i / (u_i + c), context-only."""
    c = F(c)
    def rho(t, i, x):
        u = uncertainty(t, i, x)
        return u / (u + c) if u + c > 0 else F(0)
    return rho


def rho_scaled_confidence(b):
    """rho = b * (1 - p_i(x_i|x_-i)); b=0 is balanced (never remask),
    b=1 is naive confidence remasking.  Drift grows with b."""
    b = F(b)
    return lambda t, i, x: b * (F(1) - t.conditional(i, x)[x[i]])


def rho_mixed(a, b):
    """rho = a + b * (1 - p_i(x_i|x_-i)) clipped by construction:
    requires a + b <= 1.  a is the balanced part, b the drift part."""
    a, b = F(a), F(b)
    return lambda t, i, x: a + b * (F(1) - t.conditional(i, x)[x[i]])


def remask_kernel(t, rho, cond=None):
    """Random coordinate; remask w.p. rho_i(x), refill from conditional."""
    parts = []
    for i in range(t.n):
        P = zero_matrix(t)
        for x in t.states:
            a = t.index[x]
            r = rho(t, i, x)
            p = cond(i, x) if cond else t.conditional(i, x)
            P[a][a] += F(1) - r
            for v in (0, 1):
                P[a][t.index[flip(x, i, v)]] += r * p[v]
        parts.append((F(1, t.n), P))
    return mixture(parts)


def parallel_remask(t, rho, cond=None):
    """All coordinates independently remask w.p. rho_i(x) (stale context)."""
    P = zero_matrix(t)
    for x in t.states:
        a = t.index[x]
        rs = [rho(t, i, x) for i in range(t.n)]
        ps = [cond(i, x) if cond else t.conditional(i, x)
              for i in range(t.n)]
        for y in t.states:
            p = F(1)
            for i in range(t.n):
                if y[i] == x[i]:
                    p *= (F(1) - rs[i]) + rs[i] * ps[i][y[i]]
                else:
                    p *= rs[i] * ps[i][y[i]]
            if p:
                P[a][t.index[y]] += p
    return P


def noisy_conditional(t, eps):
    """Denoiser conditional mixed with uniform: (1-eps) p + eps/2."""
    eps = F(eps)
    def cond(i, x):
        p = t.conditional(i, x)
        return ((F(1) - eps) * p[0] + eps / 2,
                (F(1) - eps) * p[1] + eps / 2)
    return cond


# ------------------------------------------------------------- analysis

def stationary(P):
    """Exact stationary distribution (list aligned with states) via
    Gaussian elimination on (P^T - I) pi = 0, sum pi = 1."""
    m = len(P)
    # Build augmented matrix rows: for each j, sum_i pi_i P[i][j] = pi_j
    A = []
    for j in range(m - 1):
        row = [P[i][j] - (F(1) if i == j else F(0)) for i in range(m)]
        row.append(F(0))
        A.append(row)
    A.append([F(1)] * m + [F(1)])
    # Gaussian elimination with partial pivoting on exact values
    for col in range(m):
        piv = None
        for r in range(col, m):
            if A[r][col] != 0:
                piv = r
                break
        if piv is None:
            raise ValueError("singular system: chain may not be ergodic")
        A[col], A[piv] = A[piv], A[col]
        pv = A[col][col]
        A[col] = [v / pv for v in A[col]]
        for r in range(m):
            if r != col and A[r][col] != 0:
                f = A[r][col]
                A[r] = [v - f * w for v, w in zip(A[r], A[col])]
    return [A[i][m] for i in range(m)]


def tv(dist_a, dist_b):
    """Total variation between two dict distributions over same states."""
    return sum(abs(dist_a[x] - dist_b[x]) for x in dist_a) / 2


def stationary_tv(t, P):
    pi_hat = stationary(P)
    return sum(abs(pi_hat[k] - t.pi[x])
               for k, x in enumerate(t.states)) / 2


def db_residual(t, P):
    """max_{x,y} |pi(x) P(x,y) - pi(y) P(y,x)| exact."""
    worst = F(0)
    for a, x in enumerate(t.states):
        for b, y in enumerate(t.states):
            d = abs(t.pi[x] * P[a][b] - t.pi[y] * P[b][a])
            if d > worst:
                worst = d
    return worst


def apply_dist(t, dist, P):
    out = {x: F(0) for x in t.states}
    for a, x in enumerate(t.states):
        if dist[x]:
            for b, y in enumerate(t.states):
                if P[a][b]:
                    out[y] += dist[x] * P[a][b]
    return out


def tv_curve(t, P, dist0, steps):
    """[TV(dist0 P^k, pi) for k = 0..steps] exact."""
    dist = dict(dist0)
    curve = [tv(dist, t.pi)]
    for _ in range(steps):
        dist = apply_dist(t, dist, P)
        curve.append(tv(dist, t.pi))
    return curve


def expected_remasks(t, rho):
    """E_pi[sum_i rho_i(x)] : expected remasks per parallel round."""
    return sum(t.pi[x] * sum(rho(t, i, x) for i in range(t.n))
               for x in t.states)
