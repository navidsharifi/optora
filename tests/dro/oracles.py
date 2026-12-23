r"""Independent references for the worst-case expectation of each ambiguity set.

Every function here solves the *primal* inner maximization

$$
\sup_{q \in \mathcal{U}} \; \mathbb{E}_q[\mathrm{loss}],
$$

of `optora.dro`'s ambiguity sets without importing, reusing, or restating
any optora code: the arrays are NumPy and the solvers are SciPy's and
Clarabel's. A test that compares optora against one of these functions
therefore fails on an implementation bug in either side independently.

Independence of code is not always independence of derivation. The linear
and cone programs solve the primal directly, sharing nothing with optora
but the problem statement. The KL and chi-square closed forms, however,
come from the same KKT conditions as the exponential and truncated linear
tilts that `optora.core.TiltedAmbiguitySet` bisects: they catch errors in
bracketing, rounding, and the saturated branch, but not an error in the
tilt derivation itself. That derivation is checked separately, by strong
duality against the independently minimized duals of
`tests/dro/duality.py` in `tests/dro/test_properties.py`.

Three families of reference are used:

- Exact linear programs (`total_variation_worst_case`, `cvar_worst_case`,
  `wasserstein_worst_case`) solved by `scipy.optimize.linprog`'s HiGHS
  simplex. The optimum is a vertex, so the value is exact up to the LP
  solver's own residual tolerance.
- Closed forms derived from the KKT conditions (`kl_worst_case`,
  `chi_square_worst_case`). The chi-square form is fully explicit; the KL
  form needs one monotone scalar root solve, done with
  `scipy.optimize.brentq`.
- A second-order cone program (`mmd_worst_case`) solved by Clarabel's
  interior-point method, an implementation independent of optora's.
- An MMD closed form in exact rational arithmetic
  (`mmd_closed_form`), valid while $q \ge 0$ is inactive. It carries no
  rounding error from the Gram matrix, so it can referee an
  ill-conditioned one, where Clarabel would be as inaccurate as optora.

`penalized_chi_square_value` solves the primal of
`optora.dro.PenalizedChiSquareDRO`, which subtracts a divergence penalty
instead of bounding it, as a quadratic program, also with Clarabel.

Each reference handles the saturated regime, where the radius is large
enough that the ambiguity set contains a distribution supported entirely
on the highest-loss scenarios and the worst case is simply `max(loss)`,
as a separate branch rather than as a numerical limit.
"""

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Final

import clarabel
import numpy as np
import scipy.sparse as sparse
from numpy.typing import NDArray
from scipy.optimize import brentq, linprog

Array = NDArray[np.float64]

_LP_METHOD: Final = "highs"

# HiGHS defaults to a 1e-7 primal feasibility tolerance, which is larger
# than the whole optimal reallocation once the radius is small, and lets it
# report a value well above the true optimum. 1e-10 is the tightest setting
# HiGHS accepts, and is enough to make these small linear programs exact to
# roughly 1e-15.
_LP_OPTIONS: Final = {
    "primal_feasibility_tolerance": 1e-10,
    "dual_feasibility_tolerance": 1e-10,
}


def _as_float64(values: object) -> Array:
    """Return `values` as a contiguous float64 array.

    Args:
        values: Anything `numpy.asarray` accepts, typically a detached
            `torch.Tensor` or a Python sequence.

    Returns:
        The same data as a float64 NumPy array.
    """
    return np.ascontiguousarray(np.asarray(values, dtype=np.float64))


def _saturation_mass(nominal: Array, loss: Array) -> float:
    """Return the nominal mass sitting on the highest-loss scenarios.

    Args:
        nominal: Reference distribution of shape `(n,)`.
        loss: Per-scenario losses of shape `(n,)`.

    Returns:
        $\\sum_{i:\\, \\mathrm{loss}_i = \\max_j \\mathrm{loss}_j}
        \\mathrm{nominal}_i$, the largest mass any candidate distribution
        can keep in place while moving everything else onto the maximum.
    """
    return float(nominal[loss >= loss.max()].sum())


def total_variation_worst_case(nominal: Array, loss: Array, radius: float) -> float:
    r"""Solve the total-variation worst case as an exact linear program.

    The primal is linear in $q$ and the total-variation constraint
    $\frac{1}{2}\sum_i |q_i - p_i| \le \mathrm{radius}$ is linearized with
    one slack $u_i \ge |q_i - p_i|$ per scenario:

    $$
    \max_{q,\,u \ge 0} \; \mathrm{loss}^\top q
    \quad \text{s.t.} \quad
    \mathbf{1}^\top q = 1, \;
    q_i - u_i \le p_i, \;
    -q_i - u_i \le -p_i, \;
    \mathbf{1}^\top u \le 2\,\mathrm{radius}.
    $$

    Args:
        nominal: Reference distribution of shape `(n,)`.
        loss: Per-scenario losses of shape `(n,)`.
        radius: Nonnegative total-variation budget.

    Returns:
        The worst-case expected loss.

    Raises:
        RuntimeError: If the linear program does not solve to optimality.
    """
    nominal = _as_float64(nominal)
    loss = _as_float64(loss)
    support_size = loss.shape[0]

    objective = np.concatenate([-loss, np.zeros(support_size)])
    identity = np.eye(support_size)
    inequality = np.block(
        [
            [identity, -identity],
            [-identity, -identity],
            [np.zeros((1, support_size)), np.ones((1, support_size))],
        ]
    )
    inequality_bound = np.concatenate([nominal, -nominal, [2.0 * radius]])
    equality = np.concatenate([np.ones(support_size), np.zeros(support_size)])

    solution = linprog(
        c=objective,
        A_ub=inequality,
        b_ub=inequality_bound,
        A_eq=equality.reshape(1, -1),
        b_eq=np.array([1.0]),
        bounds=[(0.0, None)] * support_size + [(0.0, None)] * support_size,
        method=_LP_METHOD,
        options=_LP_OPTIONS,
    )
    if not solution.success:
        raise RuntimeError(f"total-variation LP failed: {solution.message}")
    return float(-solution.fun)


def cvar_worst_case(nominal: Array, loss: Array, alpha: float) -> float:
    r"""Solve the CVaR worst case as an exact linear program.

    The primal maximizes the expected loss over distributions whose
    likelihood ratio to the nominal is at most $1/\alpha$:

    $$
    \max_{q} \; \mathrm{loss}^\top q
    \quad \text{s.t.} \quad
    \mathbf{1}^\top q = 1, \;
    0 \le q_i \le p_i / \alpha.
    $$

    At $\alpha = 0$ the upper bound is dropped on the nominal's support and
    $q$ is pinned to zero off it, the limit in which the worst case is the
    largest reachable loss.

    Args:
        nominal: Reference distribution of shape `(n,)`.
        loss: Per-scenario losses of shape `(n,)`.
        alpha: Tail probability in `[0, 1]`.

    Returns:
        The worst-case expected loss.

    Raises:
        RuntimeError: If the linear program does not solve to optimality.
    """
    nominal = _as_float64(nominal)
    loss = _as_float64(loss)
    if alpha == 0.0:
        bounds = [(0.0, None if weight > 0.0 else 0.0) for weight in nominal]
    else:
        bounds = [(0.0, weight / alpha) for weight in nominal]

    solution = linprog(
        c=-loss,
        A_eq=np.ones((1, loss.shape[0])),
        b_eq=np.array([1.0]),
        bounds=bounds,
        method=_LP_METHOD,
        options=_LP_OPTIONS,
    )
    if not solution.success:
        raise RuntimeError(f"CVaR LP failed: {solution.message}")
    return float(-solution.fun)


def wasserstein_worst_case(
    nominal: Array, cost: Array, loss: Array, radius: float
) -> float:
    r"""Solve the Wasserstein worst case as an exact transport linear program.

    Optimizes directly over the transport plan $\pi \ge 0$ on the shared
    support, leaving the column marginal (the candidate distribution) free:

    $$
    \max_{\pi \ge 0} \sum_{ij} \pi_{ij}\, \mathrm{loss}_j
    \quad \text{s.t.} \quad
    \sum_j \pi_{ij} = p_i, \qquad
    \sum_{ij} \pi_{ij}\, \mathrm{cost}_{ij} \le \mathrm{radius}.
    $$

    This is the formulation optora's `WassersteinAmbiguitySet` dualizes; it
    is solved here in the primal, so an error in that dualization or in its
    bisection shows up as a disagreement.

    Args:
        nominal: Reference distribution of shape `(n,)`.
        cost: Nonnegative ground cost matrix of shape `(n, n)`.
        loss: Per-scenario losses of shape `(n,)`.
        radius: Nonnegative transport budget.

    Returns:
        The worst-case expected loss.

    Raises:
        RuntimeError: If the linear program does not solve to optimality.
    """
    nominal = _as_float64(nominal)
    cost = _as_float64(cost)
    loss = _as_float64(loss)
    support_size = loss.shape[0]

    objective = -np.broadcast_to(loss, (support_size, support_size)).reshape(-1)
    budget_row = cost.reshape(1, -1)
    row_marginal = np.zeros((support_size, support_size * support_size))
    for row in range(support_size):
        row_marginal[row, row * support_size : (row + 1) * support_size] = 1.0

    solution = linprog(
        c=objective,
        A_ub=budget_row,
        b_ub=np.array([radius]),
        A_eq=row_marginal,
        b_eq=nominal,
        bounds=(0.0, None),
        method=_LP_METHOD,
        options=_LP_OPTIONS,
    )
    if not solution.success:
        raise RuntimeError(f"Wasserstein LP failed: {solution.message}")
    return float(-solution.fun)


def _positive_support(nominal: Array, loss: Array) -> tuple[Array, Array]:
    """Drop the scenarios carrying no nominal mass.

    A scenario with `nominal_i = 0` is unreachable under any divergence
    that is infinite off the nominal's support, which both KL and
    chi-square are, so the exact worst case is the one computed on the
    restricted support.

    Args:
        nominal: Reference distribution of shape `(n,)`.
        loss: Per-scenario losses of shape `(n,)`.

    Returns:
        The nominal and loss restricted to the scenarios with positive
        nominal mass.
    """
    support = nominal > 0.0
    return nominal[support], loss[support]


def _tilted_distribution(nominal: Array, loss: Array, inverse_eta: float) -> Array:
    r"""Return the exponentially tilted distribution $q \propto p\,e^{\beta \ell}$.

    Args:
        nominal: Reference distribution of shape `(n,)`, strictly positive.
        loss: Per-scenario losses of shape `(n,)`.
        inverse_eta: Tilt strength $\beta = 1/\eta \ge 0$.

    Returns:
        The normalized tilted distribution, computed through a shifted
        exponential so a large tilt does not overflow.
    """
    exponent = np.log(nominal) + inverse_eta * loss
    tilted = np.exp(exponent - exponent.max())
    normalized: Array = tilted / tilted.sum()
    return normalized


def _tilt_divergence(nominal: Array, centered_loss: Array, inverse_eta: float) -> float:
    r"""Return the KL divergence of the tilt $q_\beta$ without cancellation.

    Summing $q_i \log(q_i / p_i)$ directly loses every digit once $q_\beta$
    is close to $p$: each term is of order $\beta$ while their sum is of
    order $\beta^2$, so the result is rounding noise of size $n \epsilon$
    at a vanishing radius. Substituting $\log(q_i/p_i) = \beta c_i -
    \log \mathbb{E}_p[e^{\beta c}]$ for the centered loss
    $c = \mathrm{loss} - \mathbb{E}_p[\mathrm{loss}]$ gives

    $$
    D_{\mathrm{KL}}(q_\beta \,\|\, p)
    = \beta\, \mathbb{E}_{q_\beta}[c]
    - \operatorname{log1p}\!\big(\mathbb{E}_p[\operatorname{expm1}(\beta c)]\big),
    $$

    two terms of order $\beta^2$ whose difference is about half of
    either, so the divergence keeps its relative precision at every tilt.
    Above $\beta \max_i |c_i| = 1$ the shifted log-sum-exp replaces the
    `log1p` form, which would overflow at a large tilt.

    Args:
        nominal: Reference distribution of shape `(n,)`, strictly positive.
        centered_loss: Losses minus their nominal mean, of shape `(n,)`.
        inverse_eta: Tilt strength $\beta = 1/\eta \ge 0$.

    Returns:
        The Kullback-Leibler divergence of the tilted distribution in nats.
    """
    tilted = _tilted_distribution(nominal, centered_loss, inverse_eta)
    exponent = inverse_eta * centered_loss
    if float(np.abs(exponent).max()) <= 1.0:
        log_partition = float(np.log1p(np.sum(nominal * np.expm1(exponent))))
    else:
        shift = float(exponent.max())
        log_partition = shift + float(
            np.log(np.sum(nominal * np.exp(exponent - shift)))
        )
    return float(inverse_eta * np.sum(tilted * centered_loss)) - log_partition


def kl_worst_case(nominal: Array, loss: Array, radius: float) -> float:
    r"""Evaluate the KL worst case from its exponential-tilt closed form.

    The KKT conditions of

    $$
    \max_q \; \mathrm{loss}^\top q
    \quad \text{s.t.} \quad
    \mathbf{1}^\top q = 1, \; q \ge 0, \;
    D_{\mathrm{KL}}(q \,\|\, p) \le \mathrm{radius}
    $$

    make the maximizer a Gibbs tilt of the nominal,
    $q_\beta \propto p \, e^{\beta\,\mathrm{loss}}$ with $\beta = 1/\eta \ge 0$.
    $D_{\mathrm{KL}}(q_\beta \,\|\, p)$ increases monotonically in $\beta$
    from $0$ to $-\log P^\star$, where $P^\star$ is the nominal mass on the
    highest-loss scenarios, so the constraint is tight at the optimum for
    every $\mathrm{radius} < -\log P^\star$ and the tilt is pinned by a
    one-dimensional monotone root solve. At or beyond that radius the set
    contains a distribution supported on the maximizers and the worst case
    saturates at $\max_i \mathrm{loss}_i$.

    No part of optora's dual
    $\inf_{\eta>0} \eta\,\mathrm{radius} + \eta \log
    \mathbb{E}_p[e^{\mathrm{loss}/\eta}]$ is used: the tilt is read off the
    primal optimality conditions and the reported value is
    $\mathbb{E}_{q_\beta}[\mathrm{loss}]$, a primal objective value.

    Args:
        nominal: Reference distribution of shape `(n,)`.
        loss: Per-scenario losses of shape `(n,)`.
        radius: Nonnegative KL budget in nats.

    Returns:
        The worst-case expected loss.
    """
    nominal = _as_float64(nominal)
    loss = _as_float64(loss)
    if radius == 0.0:
        return float(np.sum(nominal * loss))

    nominal, loss = _positive_support(nominal, loss)
    if radius >= -np.log(_saturation_mass(nominal, loss)):
        return float(loss.max())

    mean = float(np.sum(nominal * loss))
    centered_loss = loss - mean

    def excess_divergence(inverse_eta: float) -> float:
        return _tilt_divergence(nominal, centered_loss, inverse_eta) - radius

    upper = 1.0
    while excess_divergence(upper) < 0.0:
        upper *= 2.0
        if upper > 1e12:
            return float(loss.max())
    # The tilt scales like sqrt(radius), so the root is located to a relative
    # tolerance only; an absolute one would cap the excess's precision at a
    # vanishing radius.
    inverse_eta = brentq(excess_divergence, 0.0, upper, xtol=1e-300, rtol=8.9e-16)
    tilted = _tilted_distribution(nominal, centered_loss, inverse_eta)
    return mean + float(np.sum(tilted * centered_loss))


def chi_square_worst_case(nominal: Array, loss: Array, radius: float) -> float:
    r"""Evaluate the chi-square worst case from its active-set closed form.

    The KKT conditions of

    $$
    \max_q \; \mathrm{loss}^\top q
    \quad \text{s.t.} \quad
    \mathbf{1}^\top q = 1, \; q \ge 0, \;
    \sum_i \frac{(q_i - p_i)^2}{p_i} \le \mathrm{radius}
    $$

    give $q_i = p_i\,(1 + (\mathrm{loss}_i - \lambda)/\eta)_+$, so the
    support of the maximizer is a *top-$k$ set* of scenarios ordered by
    loss. Fixing that active set $A$ and eliminating $\lambda$ and $\eta$
    from the two tight constraints leaves a fully explicit value:

    $$
    \mathbb{E}_{q^\star}[\mathrm{loss}]
    = \mu_A + \sqrt{V_A \left(\mathrm{radius} - \frac{1 - P_A}{P_A}\right)},
    $$

    where $P_A = \sum_{i \in A} p_i$, $\mu_A$ is the $p$-weighted mean of
    the losses on $A$, and $V_A$ their $p$-weighted variance. Taking $A$ to
    be the whole support recovers the textbook
    $\mathbb{E}_p[\mathrm{loss}] + \sqrt{\mathrm{radius}\,
    \mathrm{Var}_p(\mathrm{loss})}$. The correct $k$ is the one whose
    implied distribution is nonnegative on $A$ and nonpositive just outside
    it, found by scanning the sorted losses.

    Args:
        nominal: Reference distribution of shape `(n,)`.
        loss: Per-scenario losses of shape `(n,)`.
        radius: Nonnegative chi-square budget.

    Returns:
        The worst-case expected loss.

    Raises:
        RuntimeError: If no top-$k$ active set satisfies the optimality
            conditions, which would mean the closed form above is wrong.
    """
    nominal = _as_float64(nominal)
    loss = _as_float64(loss)
    if radius == 0.0:
        return float(np.sum(nominal * loss))

    nominal, loss = _positive_support(nominal, loss)
    if radius >= 1.0 / _saturation_mass(nominal, loss) - 1.0:
        return float(loss.max())

    order = np.argsort(-loss, kind="stable")
    sorted_loss = loss[order]
    sorted_nominal = nominal[order]

    for active_size in range(loss.shape[0], 0, -1):
        active_loss = sorted_loss[:active_size]
        active_nominal = sorted_nominal[:active_size]
        active_mass = float(active_nominal.sum())
        # The mass outside A is summed directly rather than formed as
        # 1 - P_A, which cancels to a rounding error of ~1e-16 when A is the
        # whole support and swamps the budget at a vanishing radius.
        excluded_mass = float(sorted_nominal[active_size:].sum())
        mean = float(active_nominal @ active_loss) / active_mass
        variance = float(active_nominal @ (active_loss - mean) ** 2)
        budget = radius - excluded_mass / active_mass
        if budget < 0.0 or variance <= 0.0:
            continue
        inverse_eta = np.sqrt(budget / variance)
        ratios = 1.0 / active_mass + inverse_eta * (active_loss - mean)
        if ratios.min() < -1e-12:
            continue
        if active_size < loss.shape[0]:
            excluded = 1.0 / active_mass + inverse_eta * (
                sorted_loss[active_size] - mean
            )
            if excluded > 1e-12:
                continue
        return mean + float(np.sqrt(variance * budget))

    raise RuntimeError("no chi-square active set satisfied the optimality conditions.")


def mmd_worst_case(nominal: Array, gram: Array, loss: Array, radius: float) -> float:
    r"""Solve the MMD worst case as a second-order cone program with Clarabel.

    With $K = F F^\top$ factored by an eigenvalue decomposition truncated at
    its numerical rank, the primal

    $$
    \max_q \; \mathrm{loss}^\top q
    \quad \text{s.t.} \quad
    \mathbf{1}^\top q = 1, \; q \ge 0, \;
    \lVert F^\top (q - p) \rVert_2 \le \mathrm{radius}
    $$

    is written in Clarabel's conic form $A q + s = b$ with $s$ in the
    product of a zero cone, the nonnegative orthant, and a second-order
    cone, and solved to Clarabel's tightest dependable tolerances. Those
    tolerances are absolute in the objective, so the program is solved on
    the loss standardized to unit spread and mapped back: the feasible set
    does not depend on the loss, so the worst case of $a \ell + b$ is
    exactly $a$ times that of $\ell$ plus $b$ for $a > 0$.

    Args:
        nominal: Reference distribution of shape `(n,)`.
        gram: Symmetric positive semidefinite Gram matrix of shape `(n, n)`.
        loss: Per-scenario losses of shape `(n,)`.
        radius: Positive bound on the maximum mean discrepancy.

    Returns:
        The worst-case expected loss.

    Raises:
        RuntimeError: If Clarabel does not reach an optimal or nearly
            optimal solution.
    """
    nominal = _as_float64(nominal)
    gram = _as_float64(gram)
    loss = _as_float64(loss)
    support_size = loss.shape[0]
    low = float(loss.min())
    spread = float(loss.max()) - low
    if spread == 0.0:
        return low
    standardized = (loss - low) / spread
    eigenvalues, vectors = np.linalg.eigh(0.5 * (gram + gram.T))
    # A null eigenvalue of a singular Gram comes back from LAPACK as a tiny
    # number of either sign, depending on the BLAS build. Clipping alone keeps
    # a near-null column whenever that number is positive, and at a radius of
    # zero the cone then pins the mass that the null space should set free.
    # Truncating at the relative rank floor `MMDAmbiguitySet` uses drops it.
    rank_floor = support_size * np.finfo(np.float64).eps * eigenvalues[-1]
    kept = eigenvalues > rank_floor
    factor = vectors[:, kept] * np.sqrt(eigenvalues[kept])
    rank = int(kept.sum())

    constraints = sparse.vstack(
        [
            sparse.csc_matrix(np.ones((1, support_size))),
            -sparse.identity(support_size, format="csc"),
            sparse.csc_matrix((1, support_size)),
            sparse.csc_matrix(-factor.T),
        ]
    ).tocsc()
    bounds = np.concatenate(
        [[1.0], np.zeros(support_size), [radius], -factor.T @ nominal]
    )
    cones = [
        clarabel.ZeroConeT(1),
        clarabel.NonnegativeConeT(support_size),
        clarabel.SecondOrderConeT(rank + 1),
    ]
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.tol_gap_abs = 1e-12
    settings.tol_gap_rel = 1e-12
    settings.tol_feas = 1e-12
    solver = clarabel.DefaultSolver(
        sparse.csc_matrix((support_size, support_size)),
        -standardized,
        constraints,
        bounds,
        cones,
        settings,
    )
    solution = solver.solve()
    if str(solution.status) not in {"Solved", "AlmostSolved"}:
        raise RuntimeError(f"Clarabel failed: {solution.status}")
    return low + spread * float(-solution.obj_val)


@dataclass(frozen=True)
class MMDClosedForm:
    r"""The MMD worst case $\bar\ell + \epsilon\, s$ for $\epsilon$ up to a bound.

    Attributes:
        mean: Nominal expectation $\bar\ell = p^\top \ell$.
        slope: Slope $s$ of the worst case in the radius $\epsilon$.
        largest_radius: Largest radius at which the maximizer stays
            nonnegative, so that the closed form is the worst case.
    """

    mean: float
    slope: float
    largest_radius: float


def _solve_exact(
    matrix: list[list[Fraction]], columns: list[list[Fraction]]
) -> list[list[Fraction]]:
    """Solve `matrix @ x = column` for every column by Gauss-Jordan elimination.

    Args:
        matrix: Nonsingular square matrix of rationals.
        columns: Right-hand sides, each as long as `matrix`.

    Returns:
        One solution per right-hand side.

    Raises:
        ValueError: If `matrix` is singular.
    """
    size = len(matrix)
    rows = [matrix[i] + [column[i] for column in columns] for i in range(size)]
    for pivot in range(size):
        best = max(range(pivot, size), key=lambda row: abs(rows[row][pivot]))
        if rows[best][pivot] == 0:
            raise ValueError("the Gram matrix is singular")
        rows[pivot], rows[best] = rows[best], rows[pivot]
        head = rows[pivot][pivot]
        rows[pivot] = [entry / head for entry in rows[pivot]]
        for row in range(size):
            factor = rows[row][pivot]
            if row != pivot and factor != 0:
                rows[row] = [
                    entry - factor * lead
                    for entry, lead in zip(rows[row], rows[pivot], strict=True)
                ]
    return [[rows[i][size + j] for i in range(size)] for j in range(len(columns))]


def mmd_closed_form(nominal: Array, gram: Array, loss: Array) -> MMDClosedForm:
    r"""Evaluate the MMD worst case in closed form, in exact rational arithmetic.

    Without the constraint $q \ge 0$, the problem
    $\max \{\ell^\top q : \mathbf 1^\top q = 1,\ \lVert q - p \rVert_K \le
    \epsilon\}$ has the solution of Staib and Jegelka (2019, Lemma 5.1),

    $$
    p^\top \ell + \epsilon \sqrt{\ell^\top K^{-1} \ell
        - (\mathbf 1^\top K^{-1} \ell)^2 / \mathbf 1^\top K^{-1} \mathbf 1},
    $$

    with maximizer $p + \epsilon\, r / s$, where
    $r = K^{-1}(\ell - \lambda \mathbf 1)$ and
    $\lambda = \mathbf 1^\top K^{-1} \ell / \mathbf 1^\top K^{-1} \mathbf 1$.
    It is the worst case over the MMD ball as long as that maximizer is
    nonnegative, which holds up to
    $\epsilon = s \min_{r_i < 0} p_i / \lvert r_i \rvert$.

    Every float64 entry is a rational number, so $K^{-1}\ell$ and
    $K^{-1}\mathbf 1$ are exact and the only rounding is the final square
    root. The value therefore does not depend on the condition number of
    $K$.

    Args:
        nominal: Reference distribution of shape `(n,)`, positive.
        gram: Symmetric positive definite Gram matrix of shape `(n, n)`.
        loss: Per-scenario losses of shape `(n,)`, not all equal.

    Returns:
        The nominal expectation, the slope, and the largest valid radius.
    """
    weights = [Fraction(value) for value in _as_float64(nominal).tolist()]
    values = [Fraction(value) for value in _as_float64(loss).tolist()]
    matrix = [[Fraction(value) for value in row] for row in _as_float64(gram).tolist()]
    ones = [Fraction(1)] * len(values)
    inverse_loss, inverse_ones = _solve_exact(matrix, [values, ones])
    loss_mass = sum(inverse_loss, Fraction(0))
    ones_mass = sum(inverse_ones, Fraction(0))
    level = loss_mass / ones_mass
    squared_slope = (
        sum((v * w for v, w in zip(values, inverse_loss, strict=True)), Fraction(0))
        - loss_mass * level
    )
    direction = [a - level * b for a, b in zip(inverse_loss, inverse_ones, strict=True)]
    slope = math.sqrt(squared_slope)
    limit = min(w / -r for w, r in zip(weights, direction, strict=True) if r < 0)
    mean = sum((w * v for w, v in zip(weights, values, strict=True)), Fraction(0))
    return MMDClosedForm(float(mean), slope, slope * float(limit))


def penalized_chi_square_value(nominal: Array, loss: Array, penalty: float) -> float:
    r"""Solve the penalized chi-square objective as a quadratic program with Clarabel.

    Expanding $\sum_i (q_i - p_i)^2 / p_i = \sum_i q_i^2 / p_i - 1$ on the
    simplex turns

    $$
    \max_q \; \mathrm{loss}^\top q
        - \lambda \sum_i \frac{(q_i - p_i)^2}{p_i}
    \quad \text{s.t.} \quad
    \mathbf{1}^\top q = 1, \; q \ge 0
    $$

    into the minimization of $\lambda \sum_i q_i^2 / p_i -
    \mathrm{loss}^\top q$ over the simplex, solved on the positive support
    of $p$, where the divergence is finite. Clarabel's tolerances are
    absolute, so the program is solved on the loss standardized to unit
    spread with the penalty in the same units, and mapped back, using that
    the value of $(a \ell + b, a \lambda)$ is $a$ times that of
    $(\ell, \lambda)$ plus $b$ for $a > 0$.

    Args:
        nominal: Reference distribution of shape `(n,)`.
        loss: Per-scenario losses of shape `(n,)`.
        penalty: Positive penalty on the chi-square divergence.

    Returns:
        The penalized value.

    Raises:
        RuntimeError: If Clarabel does not reach an optimal or nearly
            optimal solution.
    """
    nominal, loss = _positive_support(_as_float64(nominal), _as_float64(loss))
    support_size = loss.shape[0]
    low = float(loss.min())
    spread = float(loss.max()) - low
    if spread == 0.0:
        return low
    standardized = (loss - low) / spread
    scaled_penalty = penalty / spread
    constraints = sparse.vstack(
        [
            sparse.csc_matrix(np.ones((1, support_size))),
            -sparse.identity(support_size, format="csc"),
        ]
    ).tocsc()
    bounds = np.concatenate([[1.0], np.zeros(support_size)])
    cones = [clarabel.ZeroConeT(1), clarabel.NonnegativeConeT(support_size)]
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.tol_gap_abs = 1e-12
    settings.tol_gap_rel = 1e-12
    settings.tol_feas = 1e-12
    solver = clarabel.DefaultSolver(
        sparse.diags(2.0 * scaled_penalty / nominal, format="csc"),
        -standardized,
        constraints,
        bounds,
        cones,
        settings,
    )
    solution = solver.solve()
    if str(solution.status) not in {"Solved", "AlmostSolved"}:
        raise RuntimeError(f"Clarabel failed: {solution.status}")
    return low + spread * (scaled_penalty - float(solution.obj_val))
