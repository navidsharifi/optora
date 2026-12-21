"""Tests for the phi-divergence ambiguity sets in `optora.dro.phi_dro`.

Covers `PhiAmbiguitySet`, `ChiSquareAmbiguitySet`,
`TotalVariationAmbiguitySet`, `CVaRAmbiguitySet`, and
`PenalizedChiSquareDRO`.
"""

import functools
import math

import pytest
import torch
from scipy.optimize import minimize_scalar

from optora.core.convergence import ConvergenceStatus
from optora.core.dro_base import AmbiguitySet, TiltedAmbiguitySet
from optora.core.solver_base import (
    MinimizationProblem,
    MinimizationResult,
    Solver,
)
from optora.divergences.f_divergence import PhiDivergence
from optora.divergences.max_divergence import MaxDivergence
from optora.dro.kl_dro import KLAmbiguitySet
from optora.dro.phi_dro import (
    ChiSquareAmbiguitySet,
    CVaRAmbiguitySet,
    PenalizedChiSquareDRO,
    PhiAmbiguitySet,
    TotalVariationAmbiguitySet,
    chi_square_conjugate,
    cvar_conjugate,
    kl_conjugate,
)
from optora.solvers.gradient_descent import GradientDescent
from tests.dro.duality import (
    cressie_read_dual_minimum,
    cressie_read_generator,
)
from tests.dro.instances import INSTANCES, Instance
from tests.dro.tolerances import feasibility_bound


class _RecordingSolver(Solver[MinimizationProblem, MinimizationResult]):
    """Fake dual solver returning a fixed `(log(eta), lam)` for deterministic checks."""

    def __init__(self, log_eta: float, lam: float) -> None:
        self.log_eta = log_eta
        self.lam = lam
        self.received_problem: MinimizationProblem | None = None

    def solve(self, problem: MinimizationProblem) -> MinimizationResult:
        self.received_problem = problem
        point = torch.tensor([self.log_eta, self.lam], dtype=torch.float64)
        return MinimizationResult(
            point=point,
            value=problem.objective(point),
            status=ConvergenceStatus(torch.tensor(True), torch.tensor(0)),
        )


def _kl_generator(ratio: torch.Tensor) -> torch.Tensor:
    """Convex generator `phi(t) = t * log(t) - t + 1` reproducing `D_KL(p || q)`."""
    return ratio * torch.log(ratio) - ratio + 1.0


def _kl_conjugate(scaled_shift: torch.Tensor) -> torch.Tensor:
    """Convex conjugate `phi*(s) = exp(s) - 1` of `_kl_generator`."""
    return torch.exp(scaled_shift) - 1.0


def _cvar_generator(ratio: torch.Tensor, alpha: float) -> torch.Tensor:
    """Indicator generator of the CVaR ball: zero on `[0, 1 / alpha]`, else infinite."""
    return torch.where(
        ratio <= 1.0 / alpha, torch.zeros_like(ratio), torch.full_like(ratio, math.inf)
    )


def _grid_search_chi_square_dual_minimum(
    nominal: torch.Tensor, loss: torch.Tensor, radius: float
) -> torch.Tensor:
    """Independent fine-grid cross-check of the chi-square-DRO dual minimum."""
    eta_grid = torch.logspace(-3, 3, steps=601, dtype=nominal.dtype)
    lam_grid = torch.linspace(
        float(loss.min()) - 5.0,
        float(loss.max()) + 5.0,
        steps=1201,
        dtype=nominal.dtype,
    )
    eta = eta_grid.view(-1, 1, 1)
    lam = lam_grid.view(1, -1, 1)
    scaled = (loss.view(1, 1, -1) - lam) / eta
    conjugate_term = torch.sum(
        nominal.view(1, 1, -1) * chi_square_conjugate(scaled), dim=-1
    )
    dual_values = (
        eta.squeeze(-1) * radius + lam.squeeze(-1) + eta.squeeze(-1) * conjugate_term
    )
    return dual_values.min()


# Tied losses on a support large enough (n >= 33) that PyTorch's unstable
# CPU sort reorders equal keys. A total-variation radius of 0.3 ends the
# drain inside the loss-0 tie group, and a CVaR level of 0.1 ends the tail
# inside the loss-2 tie group.
TIED_NOMINAL = torch.linspace(1.0, 2.0, 40, dtype=torch.float64)
TIED_NOMINAL = TIED_NOMINAL / TIED_NOMINAL.sum()
TIED_LOSS = (torch.arange(40) % 3).to(torch.float64)

# An index-proportional perturbation far below the unit loss gap, which
# turns every tie into a strict order without changing any other.
TIE_BREAK = 1e-6 * torch.arange(40, dtype=torch.float64)


def _maximizer(ambiguity_set: AmbiguitySet, loss: torch.Tensor) -> torch.Tensor:
    """Return the gradient of the worst case at `loss`, its maximizer."""
    differentiable = loss.clone().requires_grad_(True)
    (gradient,) = torch.autograd.grad(
        ambiguity_set.worst_case_expectation(differentiable), differentiable
    )
    return gradient


# --- PhiAmbiguitySet (generic base) ---------------------------------------


def test_zero_radius_returns_exact_expectation() -> None:
    nominal = torch.tensor([0.3, 0.3, 0.4])
    loss = torch.tensor([1.0, 2.0, 3.0])
    ambiguity_set = PhiAmbiguitySet(
        nominal,
        divergence=PhiDivergence(phi=_kl_generator),
        radius=0.0,
        phi_conjugate=_kl_conjugate,
    )

    result = ambiguity_set.worst_case_expectation(loss)

    assert torch.allclose(result, torch.sum(nominal * loss), atol=1e-6)


def test_worst_case_expectation_uses_custom_dual_solver() -> None:
    nominal = torch.tensor([0.5, 0.5], dtype=torch.float64)
    loss = torch.tensor([0.0, 2.0], dtype=torch.float64)
    fake_solver = _RecordingSolver(log_eta=0.5, lam=0.3)
    ambiguity_set = PhiAmbiguitySet(
        nominal,
        divergence=PhiDivergence(phi=_kl_generator),
        radius=0.3,
        phi_conjugate=_kl_conjugate,
        dual_solver=fake_solver,
    )

    result = ambiguity_set.worst_case_expectation(loss)

    # The solver iterates on the loss standardized to unit spread, so its
    # returned point is read in those units and the dual value is rescaled
    # by the spread (2.0 here) with no shift (the minimum loss is 0.0).
    assert fake_solver.received_problem is not None
    eta = torch.exp(torch.tensor(0.5, dtype=torch.float64))
    lam = torch.tensor(0.3, dtype=torch.float64)
    standardized = loss / 2.0
    expected = 2.0 * (
        eta * 0.3
        + lam
        + eta * torch.sum(nominal * _kl_conjugate((standardized - lam) / eta))
    )
    assert torch.allclose(result, expected, atol=1e-6)


def test_a_float_zero_radius_with_a_dual_solver_recovers_cvar() -> None:
    # The CVaR indicator generator vanishes on the whole interval
    # [0, 1 / alpha], so its ball of radius zero is the full CVaR set and the
    # nominal-expectation shortcut would be wrong (#94). The dual at radius
    # zero is the Rockafellar-Uryasev objective, piecewise linear in lam, so
    # the fixed-step solver is run in diminishing-step stages.
    nominal = torch.tensor([0.1, 0.2, 0.3, 0.25, 0.15], dtype=torch.float64)
    loss = torch.tensor([0.5, 2.0, -1.0, 3.0, 1.0], dtype=torch.float64)
    alpha = 0.4
    ambiguity_set = PhiAmbiguitySet(
        nominal,
        divergence=PhiDivergence(functools.partial(_cvar_generator, alpha=alpha)),
        radius=0.0,
        phi_conjugate=functools.partial(cvar_conjugate, alpha=alpha),
    )
    for step_size in (1e-2, 1e-3, 1e-4):
        ambiguity_set.dual_solver = GradientDescent(
            step_size=step_size, max_iter=2000, tol=1e-12
        )
        value = ambiguity_set.worst_case_expectation(loss)

    expected = CVaRAmbiguitySet(nominal, alpha).worst_case_expectation(loss)
    assert float(expected) > float(torch.sum(nominal * loss))
    assert torch.allclose(value, expected, atol=1e-6)


def test_a_float_zero_radius_with_a_dual_solver_is_continuous_in_the_radius() -> None:
    # For a generator that vanishes at t = 1 alone the dual at radius zero
    # has no minimizer (eta runs to zero), so a first-order solver returns an
    # upper bound on the nominal expectation, as it does at any vanishing
    # radius: a float zero behaves like a small radius rather than taking a
    # shortcut the generator may not justify.
    nominal = torch.tensor([0.1, 0.2, 0.3, 0.25, 0.15], dtype=torch.float64)
    loss = torch.tensor([0.5, 2.0, -1.0, 3.0, 1.0], dtype=torch.float64)

    def solve(radius: float) -> torch.Tensor:
        return PhiAmbiguitySet(
            nominal,
            divergence=PhiDivergence(phi=_kl_generator),
            radius=radius,
            phi_conjugate=kl_conjugate,
            dual_solver=GradientDescent(step_size=0.1, max_iter=5000, tol=1e-12),
        ).worst_case_expectation(loss)

    at_zero = solve(0.0)

    assert float(at_zero) >= float(torch.sum(nominal * loss))
    assert torch.allclose(at_zero, solve(1e-6), atol=1e-3)


def _cressie_read_set(
    nominal: torch.Tensor, radius: float, power: float
) -> PhiAmbiguitySet:
    """Build the Cressie-Read ball of order `power` through the exact path."""

    def generator(ratio: torch.Tensor) -> torch.Tensor:
        return (ratio**power - power * ratio + power - 1.0) / (power * (power - 1.0))

    def conjugate(shift: torch.Tensor) -> torch.Tensor:
        base = torch.clamp((power - 1.0) * shift + 1.0, min=0.0)
        return (base ** (power / (power - 1.0)) - 1.0) / power

    return PhiAmbiguitySet(
        nominal,
        divergence=PhiDivergence(phi=generator),
        radius=radius,
        phi_conjugate=conjugate,
    )


@pytest.mark.parametrize("power", [1.5, 3.0])
@pytest.mark.parametrize("radius", [1e-4, 0.05, 0.3, 1e3])
@pytest.mark.parametrize("instance", INSTANCES, ids=lambda instance: instance.name)
def test_cressie_read_matches_the_independent_dual_minimum(
    instance: Instance, radius: float, power: float
) -> None:
    # No closed form exists for this family: the reference minimizes the
    # dual by nested bounded searches in NumPy and SciPy.
    nominal, loss, _ = instance.tensors()

    value = _cressie_read_set(nominal, radius, power).worst_case_expectation(loss)

    expected = cressie_read_dual_minimum(
        instance.nominal_array, instance.loss_array, radius, power
    )
    spread = float(loss.max() - loss.min())
    assert float(value) == pytest.approx(expected, abs=1e-9 * (1.0 + spread))


@pytest.mark.parametrize("power", [1.5, 3.0])
@pytest.mark.parametrize("radius", [1e-4, 0.05, 0.3])
def test_cressie_read_maximizer_is_feasible_and_attains_the_value(
    radius: float, power: float
) -> None:
    generator = torch.Generator().manual_seed(7)
    nominal = torch.softmax(torch.randn(9, generator=generator, dtype=torch.float64), 0)
    loss = torch.randn(9, generator=generator, dtype=torch.float64).requires_grad_()

    value = _cressie_read_set(nominal, radius, power).worst_case_expectation(loss)
    (candidate,) = torch.autograd.grad(value, loss)

    ratio = (candidate / nominal).numpy()
    divergence = float(nominal.numpy() @ cressie_read_generator(ratio, power))
    assert float(candidate.min()) >= 0.0
    assert float(candidate.sum()) == pytest.approx(1.0, abs=1e-12)
    assert divergence <= radius * (1.0 + 1e-9) + 1e-15
    assert divergence == pytest.approx(radius, rel=1e-6)
    attained = float(candidate @ loss.detach())
    assert attained == pytest.approx(float(value.detach()), abs=1e-12)


def test_cressie_read_saturates_to_the_maximum_loss_exactly() -> None:
    nominal = torch.tensor([0.1, 0.3, 0.4, 0.2], dtype=torch.float64)
    loss = torch.tensor(
        [[1.0, -2.0, 0.5, 3.0], [4.0, 4.0, 0.0, -1.0]], dtype=torch.float64
    )

    value = _cressie_read_set(nominal, 1e6, 1.5).worst_case_expectation(loss)

    assert torch.equal(value, loss.amax(-1))


@pytest.mark.parametrize("radius", [1e-8, 1e-3, 0.1, 0.5, 1e3])
def test_without_a_dual_solver_the_kl_generator_is_solved_exactly(
    radius: float,
) -> None:
    nominal = torch.tensor([0.1, 0.25, 0.4, 0.25], dtype=torch.float64)
    loss = torch.tensor(
        [[2.0, -1.0, 0.5, 1.5], [0.0, 3.0, 3.0, -2.0]], dtype=torch.float64
    )
    general = PhiAmbiguitySet(
        nominal,
        divergence=PhiDivergence(phi=_kl_generator),
        radius=radius,
        phi_conjugate=_kl_conjugate,
    )

    result = general.worst_case_expectation(loss)

    expected = KLAmbiguitySet(nominal, radius=radius).worst_case_expectation(loss)
    torch.testing.assert_close(result, expected, rtol=0.0, atol=1e-12)


def test_matches_kl_ambiguity_set_when_using_kl_generator_and_conjugate() -> None:
    nominal = torch.tensor([0.3, 0.3, 0.4], dtype=torch.float64)
    loss = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
    radius = 0.2

    generic = PhiAmbiguitySet(
        nominal,
        divergence=PhiDivergence(phi=_kl_generator),
        radius=radius,
        phi_conjugate=_kl_conjugate,
        dual_solver=GradientDescent(step_size=0.05, max_iter=20000, tol=1e-11),
    )
    kl_specific = KLAmbiguitySet(nominal, radius=radius)

    generic_result = generic.worst_case_expectation(loss)
    kl_result = kl_specific.worst_case_expectation(loss)

    assert torch.allclose(generic_result, kl_result, atol=1e-4)


def test_mismatched_loss_shape_raises_value_error() -> None:
    nominal = torch.tensor([0.5, 0.5])
    loss = torch.tensor([1.0, 2.0, 3.0])
    ambiguity_set = PhiAmbiguitySet(
        nominal,
        divergence=PhiDivergence(phi=_kl_generator),
        radius=0.1,
        phi_conjugate=_kl_conjugate,
    )

    with pytest.raises(ValueError):
        ambiguity_set.worst_case_expectation(loss)


def test_negative_radius_raises_value_error() -> None:
    nominal = torch.tensor([0.5, 0.5])

    with pytest.raises(ValueError):
        PhiAmbiguitySet(
            nominal,
            divergence=PhiDivergence(phi=_kl_generator),
            radius=-1.0,
            phi_conjugate=_kl_conjugate,
        )


def test_is_an_ambiguity_set_instance() -> None:
    nominal = torch.tensor([0.5, 0.5])

    ambiguity_set = PhiAmbiguitySet(
        nominal,
        divergence=PhiDivergence(phi=_kl_generator),
        radius=0.1,
        phi_conjugate=_kl_conjugate,
    )

    assert isinstance(ambiguity_set, AmbiguitySet)


def test_initial_dual_point_pairs_the_configured_log_eta_and_lam() -> None:
    # Both are in raw loss units, so on a loss of spread 2.0 and minimum 0.0
    # the solver receives (log(eta / 2), lam / 2).
    nominal = torch.tensor([0.5, 0.5], dtype=torch.float64)
    loss = torch.tensor([0.0, 2.0], dtype=torch.float64)
    fake_solver = _RecordingSolver(log_eta=0.5, lam=0.3)
    ambiguity_set = PhiAmbiguitySet(
        nominal,
        divergence=PhiDivergence(phi=_kl_generator),
        radius=0.3,
        phi_conjugate=_kl_conjugate,
        dual_solver=fake_solver,
        initial_log_eta=-0.75,
        initial_lam=1.5,
    )

    ambiguity_set.worst_case_expectation(loss)

    assert fake_solver.received_problem is not None
    assert torch.allclose(
        fake_solver.received_problem.initial_point,
        torch.tensor([-0.75 - math.log(2.0), 1.5 / 2.0], dtype=torch.float64),
    )


def test_repeated_calls_warm_start_from_the_previous_dual_optimum() -> None:
    nominal = torch.tensor([0.5, 0.5], dtype=torch.float64)
    loss = torch.tensor([0.0, 2.0], dtype=torch.float64)
    fake_solver = _RecordingSolver(log_eta=0.5, lam=0.3)
    ambiguity_set = PhiAmbiguitySet(
        nominal,
        divergence=PhiDivergence(phi=_kl_generator),
        radius=0.3,
        phi_conjugate=_kl_conjugate,
        dual_solver=fake_solver,
        initial_log_eta=-0.75,
        initial_lam=1.5,
    )

    ambiguity_set.worst_case_expectation(loss)
    ambiguity_set.worst_case_expectation(loss)

    # Same loss, so the same standardization: the previous optimum comes back
    # as the starting point (up to the float round trip through raw units).
    assert fake_solver.received_problem is not None
    assert torch.allclose(
        fake_solver.received_problem.initial_point,
        torch.tensor([0.5, 0.3], dtype=torch.float64),
    )

    ambiguity_set.reset_warm_start()
    ambiguity_set.worst_case_expectation(loss)

    assert torch.allclose(
        fake_solver.received_problem.initial_point,
        torch.tensor([-0.75 - math.log(2.0), 1.5 / 2.0], dtype=torch.float64),
    )


def test_repeated_chi_square_calls_are_deterministic() -> None:
    # The chi-square set is solved in closed form rather than dual-solved,
    # so it keeps no warm start and a repeat solve must reproduce the first
    # one exactly.
    nominal = torch.tensor([0.25, 0.5, 0.25], dtype=torch.float64)
    base = torch.tensor([0.0, 1.0, 2.0], dtype=torch.float64)
    losses = [base * (1.0 + 0.05 * step) for step in range(3)]

    reused = ChiSquareAmbiguitySet(nominal, radius=0.2)
    reused_values = [reused.worst_case_expectation(loss) for loss in losses]
    fresh_values = [
        ChiSquareAmbiguitySet(nominal, radius=0.2).worst_case_expectation(loss)
        for loss in losses
    ]

    for repeated, fresh in zip(reused_values, fresh_values, strict=True):
        assert repeated == fresh


# --- ChiSquareAmbiguitySet -------------------------------------------------


def test_chi_square_zero_radius_returns_exact_expectation() -> None:
    nominal = torch.tensor([0.3, 0.3, 0.4])
    loss = torch.tensor([1.0, 2.0, 3.0])
    ambiguity_set = ChiSquareAmbiguitySet(nominal, radius=0.0)

    result = ambiguity_set.worst_case_expectation(loss)

    assert torch.allclose(result, torch.sum(nominal * loss), atol=1e-6)


def test_chi_square_calibrated_radius_gives_the_normal_interval() -> None:
    """The Duchi-Namkoong calibration must reproduce the textbook normal interval.

    Setting `radius = chi2_{1, 1 - alpha} / n` on the uniform empirical
    distribution of `n` observations makes the ambiguity set an
    asymptotically valid `1 - alpha` confidence region, which in the
    interior regime means the worst-case expectation is exactly the upper
    end of the normal confidence interval,
    `mean + z_{1 - alpha/2} * std / sqrt(n)`.
    """
    num_samples = 64
    quantiles = (torch.arange(num_samples, dtype=torch.float64) + 0.5) / num_samples
    observations = torch.special.ndtri(quantiles)
    nominal = torch.full_like(observations, 1.0 / num_samples)
    normal_quantile = torch.special.ndtri(torch.tensor(0.975, dtype=torch.float64))
    radius = float(normal_quantile**2) / num_samples
    ambiguity_set = ChiSquareAmbiguitySet(nominal, radius=radius)

    result = ambiguity_set.worst_case_expectation(observations)

    standard_error = torch.std(observations, unbiased=False) / num_samples**0.5
    expected = torch.mean(observations) + normal_quantile * standard_error
    assert torch.allclose(result, expected, atol=1e-12)


def test_chi_square_matches_grid_search_over_dual_variables() -> None:
    nominal = torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=torch.float64)
    loss = torch.tensor([0.0, 1.0, 2.0, 5.0], dtype=torch.float64)
    radius = 0.2
    ambiguity_set = ChiSquareAmbiguitySet(nominal, radius=radius)

    result = ambiguity_set.worst_case_expectation(loss)

    reference = _grid_search_chi_square_dual_minimum(nominal, loss, radius)
    assert torch.allclose(result, reference, atol=1e-2)


def test_chi_square_reaches_max_loss_for_large_radius() -> None:
    nominal = torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=torch.float64)
    loss = torch.tensor([0.0, 1.0, 2.0, 5.0], dtype=torch.float64)
    ambiguity_set = ChiSquareAmbiguitySet(nominal, radius=5.0)

    result = ambiguity_set.worst_case_expectation(loss)

    assert result == loss.max()


def test_chi_square_worst_case_expectation_is_monotonic_in_radius() -> None:
    nominal = torch.tensor([0.25, 0.25, 0.25, 0.25], dtype=torch.float64)
    loss = torch.tensor([0.0, 1.0, 2.0, 3.0], dtype=torch.float64)
    radii = torch.logspace(-6, 1, steps=200, dtype=torch.float64)

    values = ChiSquareAmbiguitySet(nominal, radius=radii).worst_case_expectation(loss)

    assert torch.all(torch.diff(values) >= 0.0)


def test_chi_square_worst_case_expectation_is_at_least_nominal_expectation() -> None:
    nominal = torch.tensor([0.3, 0.3, 0.4], dtype=torch.float64)
    loss = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
    ambiguity_set = ChiSquareAmbiguitySet(nominal, radius=0.1)

    result = ambiguity_set.worst_case_expectation(loss)

    assert result >= torch.sum(nominal * loss)


def test_chi_square_worst_case_expectation_does_not_exceed_max_loss() -> None:
    nominal = torch.tensor([0.3, 0.3, 0.4], dtype=torch.float64)
    loss = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
    ambiguity_set = ChiSquareAmbiguitySet(nominal, radius=0.1)

    result = ambiguity_set.worst_case_expectation(loss)

    assert result <= loss.max()


def test_chi_square_mismatched_loss_shape_raises_value_error() -> None:
    nominal = torch.tensor([0.5, 0.5])
    loss = torch.tensor([1.0, 2.0, 3.0])
    ambiguity_set = ChiSquareAmbiguitySet(nominal, radius=0.1)

    with pytest.raises(ValueError):
        ambiguity_set.worst_case_expectation(loss)


def test_chi_square_negative_radius_raises_value_error() -> None:
    nominal = torch.tensor([0.5, 0.5])

    with pytest.raises(ValueError):
        ChiSquareAmbiguitySet(nominal, radius=-1.0)


def test_chi_square_invalid_eps_raises_value_error() -> None:
    nominal = torch.tensor([0.5, 0.5])

    with pytest.raises(ValueError):
        ChiSquareAmbiguitySet(nominal, radius=0.1, eps=0.0)
    with pytest.raises(ValueError):
        ChiSquareAmbiguitySet(nominal, radius=0.1, eps=-1.0)


def test_chi_square_contains_uses_chi_square_divergence_and_radius() -> None:
    nominal = torch.tensor([0.5, 0.5])
    ambiguity_set = ChiSquareAmbiguitySet(nominal, radius=0.05)

    assert ambiguity_set.contains(nominal)
    assert not ambiguity_set.contains(torch.tensor([0.95, 0.05]))


def test_chi_square_is_a_tilted_and_ambiguity_set_instance() -> None:
    nominal = torch.tensor([0.5, 0.5])
    ambiguity_set = ChiSquareAmbiguitySet(nominal, radius=0.1)

    assert isinstance(ambiguity_set, TiltedAmbiguitySet)
    assert isinstance(ambiguity_set, AmbiguitySet)


@pytest.mark.parametrize("support_size", [10, 50, 100, 1000])
@pytest.mark.parametrize("fraction", [0.1, 0.5, 0.9, 1.0, 2.0])
def test_chi_square_on_a_large_support_is_finite_and_bounded(
    support_size: int, fraction: float
) -> None:
    # Issue #51. With the repo's old dual solver this returned values above
    # `max(loss)` from n = 10 and `nan` from n = 50, because a fixed-step
    # first-order solve overshot into a region the conjugate overflowed.
    nominal = torch.full((support_size,), 1.0 / support_size, dtype=torch.float64)
    loss = torch.linspace(0.0, 1.0, support_size, dtype=torch.float64)
    radius = fraction * (support_size - 1.0)

    result = ChiSquareAmbiguitySet(nominal, radius=radius).worst_case_expectation(loss)

    assert torch.isfinite(result)
    assert result <= loss.max()
    assert result >= torch.sum(nominal * loss)
    maximum = float(loss.max())
    if fraction > 1.0:
        assert float(result) == maximum
    elif fraction == 1.0:
        # Exactly at saturation the feasibility test compares two values
        # equal in exact arithmetic; reduction order may cost a few ulps.
        assert float(result) >= maximum - 4 * math.ulp(maximum)


@pytest.mark.parametrize("radius", [1e-14, 1e-10, 1e-6])
def test_chi_square_at_a_vanishing_radius_matches_the_closed_form(
    radius: float,
) -> None:
    # Issue #49. In the interior regime the worst case is exactly
    # `mean + sqrt(radius * variance)` however small the radius is, so the
    # excess over the nominal expectation must stay accurate relative to
    # itself rather than to the loss scale.
    nominal = torch.tensor([0.5, 0.2, 0.2, 0.05, 0.05], dtype=torch.float64)
    loss = torch.tensor([0.0, 1.0, 2.0, 3.0, 10.0], dtype=torch.float64)
    mean = torch.sum(nominal * loss)
    variance = torch.sum(nominal * (loss - mean) ** 2)

    result = ChiSquareAmbiguitySet(nominal, radius=radius).worst_case_expectation(loss)

    excess = float(result - mean)
    expected = float(torch.sqrt(radius * variance))
    assert abs(excess - expected) <= 1e-6 * expected


@pytest.mark.parametrize("fraction", [1e-12, 1e-6, 0.01, 0.5, 0.9, 0.999])
def test_chi_square_returned_distribution_stays_inside_the_radius(
    fraction: float,
) -> None:
    nominal = torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=torch.float64)
    loss = torch.tensor([0.0, 1.0, 2.0, 5.0], dtype=torch.float64)
    saturation = 1.0 / float(nominal[loss >= loss.max()].sum()) - 1.0
    radius = fraction * saturation
    ambiguity_set = ChiSquareAmbiguitySet(nominal, radius=radius)
    differentiable = loss.clone().requires_grad_(True)

    ambiguity_set.worst_case_expectation(differentiable).backward()

    assert differentiable.grad is not None
    divergence = ambiguity_set.divergence(differentiable.grad, nominal)
    assert float(divergence) <= feasibility_bound(radius, nominal.numel())


def _chi_square_values(
    nominal: torch.Tensor, loss: torch.Tensor, radius: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the worst case and its gradient with respect to `loss`."""
    differentiable = loss.clone().requires_grad_(True)
    value = ChiSquareAmbiguitySet(nominal, radius).worst_case_expectation(
        differentiable
    )
    (gradient,) = torch.autograd.grad(value.sum(), differentiable)
    return value.detach(), gradient


@pytest.mark.parametrize(
    ("dtype", "tolerance"), [(torch.float64, 1e-12), (torch.float32, 2e-5)]
)
@pytest.mark.parametrize("pattern", ["continuous", "tied", "zero_mass"])
def test_chi_square_closed_form_root_matches_the_bisection(
    monkeypatch: pytest.MonkeyPatch,
    dtype: torch.dtype,
    tolerance: float,
    pattern: str,
) -> None:
    # Issue #108. The sorted closed form replaces the generic tilt
    # bisection, so both must reach the same worst case and maximizer on
    # every regime from a vanishing radius to past saturation.
    generator = torch.Generator().manual_seed(0)
    support, batch = 60, 48
    weights = torch.rand(support, generator=generator, dtype=torch.float64) + 0.1
    if pattern == "zero_mass":
        weights[::4] = 0.0
    nominal = (weights / weights.sum()).to(dtype)
    loss = torch.randn(batch, support, generator=generator, dtype=torch.float64)
    if pattern == "tied":
        loss = torch.round(2.0 * loss)
    loss = loss.to(dtype)
    radius = torch.logspace(-10, 3, batch, dtype=dtype)

    value, gradient = _chi_square_values(nominal, loss, radius)
    monkeypatch.setattr(
        ChiSquareAmbiguitySet, "_solve_tilt", TiltedAmbiguitySet._solve_tilt
    )
    bisected_value, bisected_gradient = _chi_square_values(nominal, loss, radius)

    scale = loss.abs().amax(dim=-1)
    assert torch.all((value - bisected_value).abs() <= tolerance * scale)
    assert torch.allclose(gradient, bisected_gradient, atol=50 * tolerance)


def test_chi_square_near_tied_maxima_keep_the_maximizer_feasible() -> None:
    # Near saturation `1 - tilt` holds the cut depth only to an absolute eps,
    # and here the next scenarios sit 1e-11 below the maximum, so one ulp of
    # the tilt moves the divergence by several percent. The rounded root
    # must then step to the feasible side, as the bisection would.
    support = 20
    nominal = torch.full((support,), 0.95 / (support - 1), dtype=torch.float64)
    nominal[0] = 0.05
    loss = torch.linspace(0.0, 2.0, support, dtype=torch.float64)
    loss[0] = 3.0
    loss[1:9] = 3.0 - 1e-11
    saturation = 1.0 / 0.05 - 1.0
    ambiguity_set = ChiSquareAmbiguitySet(nominal, radius=0.5 * saturation)
    differentiable = loss.clone().requires_grad_(True)

    ambiguity_set.worst_case_expectation(differentiable).backward()

    assert differentiable.grad is not None
    divergence = float(ambiguity_set.divergence(differentiable.grad, nominal))
    assert divergence <= 0.5 * saturation
    assert divergence >= 0.5 * saturation * (1.0 - 0.1)


def test_chi_square_tensor_radius_handles_zero_and_infinity() -> None:
    nominal = torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=torch.float64)
    loss = torch.tensor([0.0, 1.0, 2.0, 5.0], dtype=torch.float64)
    radius = torch.tensor([0.0, math.inf], dtype=torch.float64)

    value, gradient = _chi_square_values(nominal, loss.expand(2, -1), radius)

    assert torch.allclose(value[0], torch.sum(nominal * loss), rtol=0.0, atol=1e-15)
    assert float(value[1]) == 5.0
    assert torch.equal(gradient[0], nominal)
    assert torch.equal(gradient[1], torch.tensor([0.0, 0.0, 0.0, 1.0]).double())


def test_chi_square_single_scenario_returns_its_loss() -> None:
    nominal = torch.ones(3, 1, dtype=torch.float64)
    loss = torch.tensor([[-1.0], [0.0], [2.5]], dtype=torch.float64)

    value = ChiSquareAmbiguitySet(nominal, radius=0.3).worst_case_expectation(loss)

    assert torch.equal(value, loss.squeeze(-1))


def test_chi_square_shared_loss_broadcasts_against_batched_radii() -> None:
    nominal = torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=torch.float64)
    loss = torch.tensor([0.0, 1.0, 2.0, 5.0], dtype=torch.float64)
    radii = torch.tensor([1e-6, 0.2, 1.0, 1.4, 2.0], dtype=torch.float64)

    batched = ChiSquareAmbiguitySet(nominal, radii).worst_case_expectation(loss)

    expected = torch.stack(
        [
            ChiSquareAmbiguitySet(nominal, float(radius)).worst_case_expectation(loss)
            for radius in radii
        ]
    )
    assert torch.allclose(batched, expected, rtol=0.0, atol=1e-15)


# --- TotalVariationAmbiguitySet --------------------------------------------


def test_total_variation_zero_radius_returns_exact_expectation() -> None:
    nominal = torch.tensor([0.3, 0.3, 0.4])
    loss = torch.tensor([1.0, 2.0, 3.0])
    ambiguity_set = TotalVariationAmbiguitySet(nominal, radius=0.0)

    result = ambiguity_set.worst_case_expectation(loss)

    assert torch.allclose(result, torch.sum(nominal * loss), atol=1e-6)


def test_total_variation_matches_hand_computed_two_scenario_example() -> None:
    nominal = torch.tensor([0.5, 0.5], dtype=torch.float64)
    loss = torch.tensor([0.0, 1.0], dtype=torch.float64)
    ambiguity_set = TotalVariationAmbiguitySet(nominal, radius=0.2)

    result = ambiguity_set.worst_case_expectation(loss)

    assert torch.allclose(result, torch.tensor(0.7, dtype=torch.float64), atol=1e-6)


def test_total_variation_matches_hand_computed_three_scenario_example() -> None:
    nominal = torch.tensor([0.2, 0.3, 0.5], dtype=torch.float64)
    loss = torch.tensor([0.0, 1.0, 2.0], dtype=torch.float64)
    ambiguity_set = TotalVariationAmbiguitySet(nominal, radius=0.15)

    result = ambiguity_set.worst_case_expectation(loss)

    assert torch.allclose(result, torch.tensor(1.6, dtype=torch.float64), atol=1e-6)


def test_total_variation_worst_case_expectation_is_attained_by_candidate() -> None:
    nominal = torch.tensor([0.2, 0.3, 0.5], dtype=torch.float64)
    loss = torch.tensor([0.0, 1.0, 2.0], dtype=torch.float64)
    ambiguity_set = TotalVariationAmbiguitySet(nominal, radius=0.15)
    candidate = torch.tensor([0.05, 0.3, 0.65], dtype=torch.float64)

    result = ambiguity_set.worst_case_expectation(loss)

    assert ambiguity_set.divergence(candidate, nominal) <= feasibility_bound(
        float(ambiguity_set.radius), nominal.numel()
    )
    assert torch.allclose(result, torch.sum(candidate * loss), atol=1e-6)


def test_total_variation_reaches_max_loss_for_radius_covering_whole_simplex() -> None:
    nominal = torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=torch.float64)
    loss = torch.tensor([0.0, 1.0, 2.0, 5.0], dtype=torch.float64)
    ambiguity_set = TotalVariationAmbiguitySet(nominal, radius=1.0)

    result = ambiguity_set.worst_case_expectation(loss)

    assert torch.allclose(result, torch.tensor(5.0, dtype=torch.float64), atol=1e-6)


def test_total_variation_worst_case_expectation_is_monotonic_in_radius() -> None:
    nominal = torch.tensor([0.25, 0.25, 0.25, 0.25], dtype=torch.float64)
    loss = torch.tensor([0.0, 1.0, 2.0, 3.0], dtype=torch.float64)

    small = TotalVariationAmbiguitySet(nominal, radius=0.05).worst_case_expectation(
        loss
    )
    large = TotalVariationAmbiguitySet(nominal, radius=0.5).worst_case_expectation(loss)

    assert large >= small - 1e-6


def test_total_variation_worst_case_expectation_is_at_least_nominal_expectation() -> (
    None
):
    nominal = torch.tensor([0.3, 0.3, 0.4], dtype=torch.float64)
    loss = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
    ambiguity_set = TotalVariationAmbiguitySet(nominal, radius=0.1)

    result = ambiguity_set.worst_case_expectation(loss)

    assert result >= torch.sum(nominal * loss) - 1e-6


def test_total_variation_worst_case_expectation_does_not_exceed_max_loss() -> None:
    nominal = torch.tensor([0.3, 0.3, 0.4], dtype=torch.float64)
    loss = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
    ambiguity_set = TotalVariationAmbiguitySet(nominal, radius=0.5)

    result = ambiguity_set.worst_case_expectation(loss)

    assert result <= loss.max() + 1e-6


def test_total_variation_mismatched_loss_shape_raises_value_error() -> None:
    nominal = torch.tensor([0.5, 0.5])
    loss = torch.tensor([1.0, 2.0, 3.0])
    ambiguity_set = TotalVariationAmbiguitySet(nominal, radius=0.1)

    with pytest.raises(ValueError):
        ambiguity_set.worst_case_expectation(loss)


def test_total_variation_negative_radius_raises_value_error() -> None:
    nominal = torch.tensor([0.5, 0.5])

    with pytest.raises(ValueError):
        TotalVariationAmbiguitySet(nominal, radius=-1.0)


def test_total_variation_invalid_eps_raises_value_error() -> None:
    nominal = torch.tensor([0.5, 0.5])

    with pytest.raises(ValueError):
        TotalVariationAmbiguitySet(nominal, radius=0.1, eps=0.0)
    with pytest.raises(ValueError):
        TotalVariationAmbiguitySet(nominal, radius=0.1, eps=-1.0)


def test_total_variation_contains_uses_total_variation_divergence_and_radius() -> None:
    nominal = torch.tensor([0.5, 0.5])
    ambiguity_set = TotalVariationAmbiguitySet(nominal, radius=0.05)

    assert ambiguity_set.contains(nominal)
    assert not ambiguity_set.contains(torch.tensor([0.95, 0.05]))


def test_total_variation_is_an_ambiguity_set_instance() -> None:
    nominal = torch.tensor([0.5, 0.5])

    assert isinstance(TotalVariationAmbiguitySet(nominal, radius=0.1), AmbiguitySet)


def test_total_variation_breaks_ties_as_if_a_later_index_had_a_larger_loss() -> None:
    # Issue #59: at a kink the subgradient is the maximizer of the
    # index-perturbed loss, whose maximizer is unique, on every device.
    ambiguity_set = TotalVariationAmbiguitySet(TIED_NOMINAL, radius=0.3)

    tied = _maximizer(ambiguity_set, TIED_LOSS)
    perturbed = _maximizer(ambiguity_set, TIED_LOSS + TIE_BREAK)

    assert torch.allclose(tied, perturbed, rtol=0.0, atol=1e-12)


# --- CVaRAmbiguitySet --------------------------------------------------------

CVAR_NOMINAL = torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=torch.float64)
CVAR_LOSS = torch.tensor([0.0, 1.0, 2.0, 5.0], dtype=torch.float64)


def test_cvar_at_level_one_returns_the_exact_nominal_expectation() -> None:
    ambiguity_set = CVaRAmbiguitySet(CVAR_NOMINAL, alpha=1.0)

    result = ambiguity_set.worst_case_expectation(CVAR_LOSS)

    assert ambiguity_set.radius == 0.0
    assert torch.equal(result, torch.sum(CVAR_NOMINAL * CVAR_LOSS))


@pytest.mark.parametrize(
    ("alpha", "expected"),
    [(0.7, (0.3 * 2.0 + 0.4 * 5.0) / 0.7), (0.5, 4.4), (0.4, 5.0), (0.2, 5.0)],
)
def test_cvar_matches_hand_computed_upper_tail_means(
    alpha: float, expected: float
) -> None:
    result = CVaRAmbiguitySet(CVAR_NOMINAL, alpha=alpha).worst_case_expectation(
        CVAR_LOSS
    )

    assert float(result) == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("tail_size", [1, 3, 5, 8])
def test_cvar_on_a_uniform_nominal_is_the_mean_of_the_largest_losses(
    tail_size: int,
) -> None:
    loss = torch.tensor([0.3, -1.2, 4.0, 2.2, 0.9, -0.4, 3.1, 1.7], dtype=torch.float64)
    nominal = torch.full((8,), 1.0 / 8.0, dtype=torch.float64)

    result = CVaRAmbiguitySet(nominal, alpha=tail_size / 8.0).worst_case_expectation(
        loss
    )

    largest = torch.sort(loss, descending=True).values[:tail_size]
    assert float(result) == pytest.approx(float(largest.mean()), abs=1e-12)


def test_cvar_at_level_zero_is_the_maximum_loss_on_the_nominal_support() -> None:
    nominal = torch.tensor([0.0, 0.3, 0.3, 0.4], dtype=torch.float64)
    loss = torch.tensor([9.0, 1.0, 2.0, 5.0], dtype=torch.float64)
    ambiguity_set = CVaRAmbiguitySet(nominal, alpha=0.0)

    result = ambiguity_set.worst_case_expectation(loss)

    assert ambiguity_set.radius == math.inf
    assert float(result) == 5.0


@pytest.mark.parametrize("scale", [1.0, 1e-3, 1e-12, 1e-30])
def test_cvar_at_level_zero_is_bitwise_the_maximum_at_any_loss_scale(
    dtype: torch.dtype, scale: float
) -> None:
    # The floored level is finfo.tiny: weighting a loss below one by it
    # before normalizing went subnormal, ~1e-5 relative off in float32 at a
    # loss of 2e-3 (found by the group-DRO example).
    nominal = torch.tensor([0.0, 0.3, 0.3, 0.4], dtype=dtype)
    loss = torch.tensor([9.0, 0.3, 0.9, 0.2], dtype=dtype) * scale
    ambiguity_set = CVaRAmbiguitySet(nominal, alpha=0.0)

    result = ambiguity_set.worst_case_expectation(loss)

    assert torch.equal(result, loss[2])


def test_cvar_gradient_is_the_tail_maximizer() -> None:
    loss = CVAR_LOSS.clone().requires_grad_(True)

    CVaRAmbiguitySet(CVAR_NOMINAL, alpha=0.5).worst_case_expectation(loss).backward()

    assert loss.grad is not None
    expected = torch.tensor([0.0, 0.0, 0.2, 0.8], dtype=torch.float64)
    torch.testing.assert_close(loss.grad, expected, rtol=0.0, atol=1e-15)


def test_cvar_derivative_in_alpha_is_the_quantile_gap_over_alpha() -> None:
    # d CVaR / d alpha = (VaR - CVaR) / alpha at a level strictly inside a
    # scenario's mass: here VaR = 2 and CVaR = 4.4 at alpha = 0.5.
    alpha = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)

    value = CVaRAmbiguitySet(CVAR_NOMINAL, alpha=alpha).worst_case_expectation(
        CVAR_LOSS
    )
    (derivative,) = torch.autograd.grad(value, alpha)

    assert float(derivative) == pytest.approx((2.0 - 4.4) / 0.5, abs=1e-12)


def test_cvar_is_nonincreasing_in_alpha() -> None:
    levels = torch.linspace(0.0, 1.0, 101, dtype=torch.float64)

    values = CVaRAmbiguitySet(CVAR_NOMINAL, alpha=levels).worst_case_expectation(
        CVAR_LOSS
    )

    assert bool(torch.all(values[1:] <= values[:-1] + 1e-12))
    assert float(values[0]) == 5.0
    assert float(values[-1]) == pytest.approx(float(CVAR_NOMINAL @ CVAR_LOSS))


def test_cvar_is_translation_equivariant_and_positively_homogeneous() -> None:
    ambiguity_set = CVaRAmbiguitySet(CVAR_NOMINAL, alpha=0.35)
    base = ambiguity_set.worst_case_expectation(CVAR_LOSS)

    shifted = ambiguity_set.worst_case_expectation(CVAR_LOSS + 3.0)
    scaled = ambiguity_set.worst_case_expectation(2.5 * CVAR_LOSS)

    torch.testing.assert_close(shifted, base + 3.0, rtol=0.0, atol=1e-12)
    torch.testing.assert_close(scaled, 2.5 * base, rtol=0.0, atol=1e-12)


def test_cvar_radius_is_the_max_divergence_radius_of_the_level() -> None:
    levels = torch.tensor([1.0, 0.5, 0.0], dtype=torch.float64)

    scalar = CVaRAmbiguitySet(CVAR_NOMINAL, alpha=0.25)
    sweep = CVaRAmbiguitySet(CVAR_NOMINAL, alpha=levels)

    assert scalar.alpha == 0.25
    assert scalar.radius == pytest.approx(math.log(4.0))
    assert isinstance(scalar.divergence, MaxDivergence)
    buffers = dict(sweep.named_buffers())
    assert buffers["alpha"] is levels
    torch.testing.assert_close(
        buffers["radius"],
        torch.tensor([0.0, math.log(2.0), math.inf], dtype=torch.float64),
    )


def test_cvar_contains_exactly_the_likelihood_ratio_ball() -> None:
    ambiguity_set = CVaRAmbiguitySet(CVAR_NOMINAL, alpha=0.5)

    inside = torch.tensor([0.0, 0.0, 0.2, 0.8], dtype=torch.float64)
    outside = torch.tensor([0.0, 0.0, 0.1, 0.9], dtype=torch.float64)

    assert ambiguity_set.contains(CVAR_NOMINAL)
    assert ambiguity_set.contains(inside)
    assert not ambiguity_set.contains(outside)


@pytest.mark.parametrize("alpha", [-0.1, 1.1, math.nan, -math.inf])
def test_cvar_rejects_a_float_level_outside_the_unit_interval(alpha: float) -> None:
    with pytest.raises(ValueError, match=r"alpha must lie in \[0, 1\]"):
        CVaRAmbiguitySet(CVAR_NOMINAL, alpha=alpha)


@pytest.mark.parametrize(
    "alpha",
    [
        torch.tensor(-0.1, dtype=torch.float64),
        torch.tensor([0.5, 1.5], dtype=torch.float64),
        torch.tensor([0.5, math.nan], dtype=torch.float64),
    ],
    ids=["negative", "above_one", "nan_entry"],
)
def test_cvar_validate_rejects_a_tensor_level_outside_the_unit_interval(
    alpha: torch.Tensor,
) -> None:
    with pytest.raises(ValueError, match=r"alpha must lie in \[0, 1\]"):
        CVaRAmbiguitySet(CVAR_NOMINAL, alpha=alpha, validate=True)


@pytest.mark.parametrize(
    "alpha",
    [
        torch.tensor([0.0, 0.5, 1.0], dtype=torch.float64),
        torch.empty(0, dtype=torch.float64),
    ],
    ids=["closed_interval", "empty"],
)
def test_cvar_validate_accepts_a_tensor_level_in_the_unit_interval(
    alpha: torch.Tensor,
) -> None:
    ambiguity_set = CVaRAmbiguitySet(CVAR_NOMINAL, alpha=alpha, validate=True)

    assert ambiguity_set.alpha is alpha


def test_cvar_accepts_an_invalid_tensor_level_without_validation() -> None:
    alpha = torch.tensor(1.5, dtype=torch.float64)

    ambiguity_set = CVaRAmbiguitySet(CVAR_NOMINAL, alpha=alpha)

    assert ambiguity_set.alpha is alpha


def test_cvar_validate_rejects_a_non_finite_loss() -> None:
    ambiguity_set = CVaRAmbiguitySet(CVAR_NOMINAL, alpha=0.5, validate=True)
    loss = torch.tensor([0.0, math.nan, 2.0, 5.0], dtype=torch.float64)

    with pytest.raises(ValueError, match="loss must be finite"):
        ambiguity_set.worst_case_expectation(loss)


def test_cvar_invalid_eps_raises_value_error() -> None:
    with pytest.raises(ValueError, match="eps"):
        CVaRAmbiguitySet(CVAR_NOMINAL, alpha=0.5, eps=0.0)


def test_cvar_is_an_ambiguity_set_instance() -> None:
    assert isinstance(CVaRAmbiguitySet(CVAR_NOMINAL, alpha=0.5), AmbiguitySet)


def test_cvar_fills_tied_losses_in_support_index_order() -> None:
    # The tail boundary falls inside the tie group at loss 2, so the
    # partially filled scenario must be chosen by index, not by the sort.
    ambiguity_set = CVaRAmbiguitySet(TIED_NOMINAL, alpha=0.1)

    tied = _maximizer(ambiguity_set, TIED_LOSS)
    perturbed = _maximizer(ambiguity_set, TIED_LOSS - TIE_BREAK)

    assert torch.allclose(tied, perturbed, rtol=0.0, atol=1e-12)


def _kl_conjugate_limit(dtype: torch.dtype) -> float:
    """Return a quarter of `dtype`'s logarithmic range: where `kl_conjugate` bends."""
    return 0.25 * math.log(torch.finfo(dtype).max)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_kl_conjugate_is_expm1_up_to_half_the_exponent_range(
    dtype: torch.dtype,
) -> None:
    limit = _kl_conjugate_limit(dtype)
    scaled_shift = torch.tensor(
        [-1e4, -40.0, -1.0, -1e-9, 0.0, 1e-9, 1.0, 20.0, limit], dtype=dtype
    )

    torch.testing.assert_close(
        kl_conjugate(scaled_shift), torch.expm1(scaled_shift), rtol=0.0, atol=0.0
    )


def test_kl_conjugate_is_the_conjugate_of_the_ratio_capped_generator() -> None:
    # Past the limit the supremum of s t - phi(t) over 0 <= t <= T sits at
    # the cap T = exp(limit), where phi(T) = T * limit - T + 1.
    limit = _kl_conjugate_limit(torch.float64)
    cap = math.exp(limit)
    scaled_shift = torch.tensor([limit + 0.5, limit + 10.0, 2e3], dtype=torch.float64)
    expected = scaled_shift * cap - (cap * limit - cap + 1.0)

    torch.testing.assert_close(kl_conjugate(scaled_shift), expected, rtol=1e-13, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_kl_conjugate_stays_finite_and_continuously_differentiable(
    dtype: torch.dtype,
) -> None:
    limit = _kl_conjugate_limit(dtype)
    scaled_shift = torch.tensor(
        [limit - 1e-6, limit, limit + 1e-6, limit + 1.0, limit + 1e3, 1e6], dtype=dtype
    ).requires_grad_(True)

    value = kl_conjugate(scaled_shift)
    (slope,) = torch.autograd.grad(value.sum(), scaled_shift)

    assert torch.isfinite(value).all()
    assert torch.isfinite(slope).all()
    torch.testing.assert_close(
        slope, torch.full_like(slope, math.exp(limit)), rtol=2e-3, atol=0.0
    )
    assert torch.all(value[1:] >= value[:-1])


# --- PenalizedChiSquareDRO --------------------------------------------------

PENALTIES = (1e-6, 1e-2, 0.3, 1.0, 10.0, 1e4)

# Instances whose losses are not all equal on the nominal's support.
PENALIZED_INSTANCES = tuple(
    instance for instance in INSTANCES if instance.name != "single_point"
)


def _penalized_maximizer(
    objective: PenalizedChiSquareDRO, loss: torch.Tensor
) -> torch.Tensor:
    """Return the gradient of the penalized value at `loss`, its maximizer."""
    differentiable = loss.clone().requires_grad_(True)
    (gradient,) = torch.autograd.grad(objective(differentiable), differentiable)
    return gradient


def _untruncated_penalty(nominal: torch.Tensor, loss: torch.Tensor) -> float:
    r"""Return the smallest penalty at which no scenario is truncated.

    The cut level $\mathbb{E}_p[\ell] - 2\lambda$ lies below every loss once
    $2\lambda \ge \mathbb{E}_p[\ell] - \min \ell$.
    """
    return 0.5 * float(nominal @ loss - loss.min())


@pytest.mark.parametrize("instance", PENALIZED_INSTANCES, ids=lambda i: i.name)
@pytest.mark.parametrize("multiple", [1.0, 1.5, 10.0, 1e6])
def test_penalized_chi_square_is_the_variance_penalty_without_truncation(
    instance: Instance, multiple: float
) -> None:
    nominal, loss, _ = instance.tensors()
    support = nominal > 0.0
    nominal, loss = nominal[support], loss[support]
    penalty = multiple * _untruncated_penalty(nominal, loss)
    mean = nominal @ loss
    variance = nominal @ (loss - mean) ** 2

    value = PenalizedChiSquareDRO(nominal, penalty)(loss)

    torch.testing.assert_close(
        value, mean + variance / (4.0 * penalty), rtol=1e-14, atol=1e-14
    )


@pytest.mark.parametrize("instance", PENALIZED_INSTANCES, ids=lambda i: i.name)
def test_penalized_chi_square_tends_to_the_maximum_on_the_support(
    instance: Instance,
) -> None:
    nominal, loss, _ = instance.tensors()
    maximum = float(loss[nominal > 0.0].max())
    penalties = torch.tensor([1e-2, 1e-4, 1e-6, 1e-9], dtype=torch.float64)

    values = PenalizedChiSquareDRO(nominal, penalties)(loss)

    assert torch.all(values <= maximum)
    gaps = maximum - values
    assert torch.all(gaps[1:] <= gaps[:-1])
    assert float(gaps[-1]) <= 1e-8


@pytest.mark.parametrize("instance", PENALIZED_INSTANCES, ids=lambda i: i.name)
def test_penalized_chi_square_tends_to_the_nominal_expectation(
    instance: Instance,
) -> None:
    # Weak duality at the untruncated cut level E[loss] - 2 penalty bounds
    # the value by the variance penalty, which vanishes as the penalty grows.
    nominal, loss, _ = instance.tensors()
    mean = nominal @ loss
    variance = nominal @ (loss - mean) ** 2
    penalties = torch.tensor([1e-2, 1.0, 1e2, 1e4, 1e8, 1e12], dtype=torch.float64)

    values = PenalizedChiSquareDRO(nominal, penalties)(loss)

    assert torch.all(values >= mean)
    assert torch.all(values[1:] <= values[:-1])
    assert torch.all(values - mean <= variance / (4.0 * penalties) + 1e-13)


@pytest.mark.parametrize("instance", PENALIZED_INSTANCES, ids=lambda i: i.name)
@pytest.mark.parametrize("penalty", PENALTIES)
def test_penalized_chi_square_maximizer_attains_the_value(
    instance: Instance, penalty: float
) -> None:
    nominal, loss, _ = instance.tensors()
    objective = PenalizedChiSquareDRO(nominal, penalty)

    maximizer = _penalized_maximizer(objective, loss)
    on_support = nominal > 0.0
    deviation = maximizer[on_support] - nominal[on_support]
    divergence = torch.sum(deviation**2 / nominal[on_support])

    assert float(maximizer.min()) >= 0.0
    assert float(maximizer.sum()) == pytest.approx(1.0, abs=1e-14)
    assert torch.all(maximizer[~on_support] == 0.0)
    torch.testing.assert_close(
        maximizer @ loss - penalty * divergence,
        objective(loss),
        rtol=1e-12,
        atol=1e-12,
    )


@pytest.mark.parametrize("instance", PENALIZED_INSTANCES, ids=lambda i: i.name)
@pytest.mark.parametrize("penalty", PENALTIES)
def test_penalized_chi_square_maximizer_is_the_truncated_linear_tilt(
    instance: Instance, penalty: float
) -> None:
    # The level c is read off the maximizer's support independently of the
    # solve: on the scenarios with positive weight, q_i / p_i is
    # (loss_i - c) / (2 penalty).
    nominal, loss, _ = instance.tensors()

    maximizer = _penalized_maximizer(PenalizedChiSquareDRO(nominal, penalty), loss)

    active = maximizer > 0.0
    levels = loss[active] - 2.0 * penalty * maximizer[active] / nominal[active]
    level = levels.mean()
    torch.testing.assert_close(
        levels, torch.full_like(levels, float(level)), rtol=1e-9, atol=1e-9
    )
    on_support = nominal > 0.0
    assert torch.all(loss[on_support & ~active] <= level + 1e-9)


@pytest.mark.parametrize("scale", [1e-6, 1e-3, 1.0, 1e3, 1e6])
@pytest.mark.parametrize("offset", [0.0, -1e8, 1e8])
def test_penalized_chi_square_is_affine_equivariant(
    scale: float, offset: float
) -> None:
    # The value of (a loss + b, a penalty) is a times that of (loss, penalty)
    # plus b, so a large offset or a tiny spread keeps the precision of the
    # spread.
    nominal, loss, _ = INSTANCES[0].tensors()
    reference = PenalizedChiSquareDRO(nominal, 0.4)(loss)

    value = PenalizedChiSquareDRO(nominal, 0.4 * scale)(offset + scale * loss)

    tolerance = 1e-12 * scale + 8.0 * math.ulp(offset)
    assert abs(float(value) - (offset + scale * float(reference))) <= tolerance


def test_penalized_chi_square_single_scenario_returns_its_loss() -> None:
    nominal = torch.tensor([1.0], dtype=torch.float64)

    value = PenalizedChiSquareDRO(nominal, 0.5)(
        torch.tensor([2.5], dtype=torch.float64)
    )

    assert float(value) == 2.5


def test_penalized_chi_square_constant_loss_returns_it() -> None:
    nominal, _, _ = INSTANCES[0].tensors()
    loss = torch.full_like(nominal, -3.25)

    value = PenalizedChiSquareDRO(nominal, 1e-3)(loss)

    assert float(value) == -3.25


def test_penalized_chi_square_ignores_the_loss_of_a_zero_mass_scenario() -> None:
    nominal = torch.tensor([0.0, 0.3, 0.3, 0.4], dtype=torch.float64)
    loss = torch.tensor([9.0, 1.0, 2.0, 5.0], dtype=torch.float64)
    restricted = PenalizedChiSquareDRO(nominal[1:], 0.7)(loss[1:])

    for entry in (-1e6, 9.0, 1e6):
        loss[0] = entry
        assert float(PenalizedChiSquareDRO(nominal, 0.7)(loss)) == pytest.approx(
            float(restricted), rel=1e-15, abs=1e-15
        )


@pytest.mark.parametrize("radius", [1e-3, 0.1, 0.5, 1.2])
def test_penalized_chi_square_dualizes_the_constrained_worst_case(
    radius: float,
) -> None:
    # Lagrangian duality: the constrained worst case is the infimum over the
    # penalty of radius * penalty plus the penalized value.
    nominal, loss, _ = INSTANCES[0].tensors()

    def lagrangian(log_penalty: float) -> float:
        penalty = math.exp(log_penalty)
        return radius * penalty + float(PenalizedChiSquareDRO(nominal, penalty)(loss))

    solution = minimize_scalar(
        lagrangian, bounds=(-30.0, 30.0), method="bounded", options={"xatol": 1e-12}
    )

    constrained = ChiSquareAmbiguitySet(nominal, radius).worst_case_expectation(loss)
    assert float(solution.fun) == pytest.approx(float(constrained), rel=1e-10)


def test_penalized_chi_square_splits_tied_maxima_in_proportion_to_nominal() -> None:
    # The objective is strongly concave in q, so tied maxima share the
    # weight in proportion to their nominal mass.
    nominal = torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=torch.float64)
    loss = torch.tensor([0.0, 1.0, 5.0, 5.0], dtype=torch.float64)

    maximizer = _penalized_maximizer(PenalizedChiSquareDRO(nominal, 1e-3), loss)

    torch.testing.assert_close(
        maximizer, torch.tensor([0.0, 0.0, 3.0 / 7.0, 4.0 / 7.0], dtype=torch.float64)
    )


def test_penalized_chi_square_uses_levy_et_al_scaling_by_half() -> None:
    # Levy et al. (2020) penalize (1/2) sum_i (q_i - p_i)^2 / p_i with their
    # regularization reg, which is penalty = reg / 2 here. Untruncated, their
    # value is E[loss] + Var(loss) / (2 reg).
    nominal = torch.full((5,), 0.2, dtype=torch.float64)
    loss = torch.tensor([1.0, 1.5, 2.0, 2.5, 3.0], dtype=torch.float64)
    reg = 4.0

    value = PenalizedChiSquareDRO(nominal, reg / 2.0)(loss)

    variance = float(torch.var(loss, correction=0))
    assert float(value) == pytest.approx(2.0 + variance / (2.0 * reg), rel=1e-15)


def test_penalized_chi_square_is_a_module_but_not_an_ambiguity_set() -> None:
    nominal, _, _ = INSTANCES[0].tensors()
    penalty = torch.tensor([0.1, 1.0], dtype=torch.float64)

    objective = PenalizedChiSquareDRO(nominal, penalty)

    assert isinstance(objective, torch.nn.Module)
    assert not isinstance(objective, AmbiguitySet)
    assert set(objective.state_dict()) == {"nominal", "penalty"}
    assert objective.nominal is nominal
    assert objective.penalty is penalty


@pytest.mark.parametrize("penalty", [0.0, -1.0, math.nan, math.inf])
def test_penalized_chi_square_rejects_a_float_penalty_that_is_not_positive(
    penalty: float,
) -> None:
    nominal, _, _ = INSTANCES[0].tensors()

    with pytest.raises(ValueError, match="penalty must be positive and finite"):
        PenalizedChiSquareDRO(nominal, penalty)


@pytest.mark.parametrize("entry", [0.0, -1.0, math.nan, math.inf])
def test_penalized_chi_square_validate_rejects_a_bad_tensor_penalty(
    entry: float,
) -> None:
    nominal, _, _ = INSTANCES[0].tensors()
    penalty = torch.tensor([0.5, entry], dtype=torch.float64)

    with pytest.raises(ValueError, match="penalty must be positive"):
        PenalizedChiSquareDRO(nominal, penalty, validate=True)


def test_penalized_chi_square_accepts_an_unchecked_tensor_penalty() -> None:
    # Without validation the entries are never read, and the solve still
    # stays inside the support for a nonpositive penalty.
    nominal, loss, _ = INSTANCES[0].tensors()
    penalty = torch.tensor([0.5, 0.0, -1.0], dtype=torch.float64)

    value = PenalizedChiSquareDRO(nominal, penalty)(loss)

    assert value.shape == (3,)
    assert torch.isfinite(value[0])


def test_penalized_chi_square_validate_rejects_an_invalid_nominal() -> None:
    with pytest.raises(ValueError, match="nominal must sum to one"):
        PenalizedChiSquareDRO(
            torch.tensor([0.5, 0.6], dtype=torch.float64), 1.0, validate=True
        )


def test_penalized_chi_square_validate_rejects_a_non_finite_loss() -> None:
    nominal, loss, _ = INSTANCES[0].tensors()
    loss[1] = math.inf

    with pytest.raises(ValueError, match="loss must be finite"):
        PenalizedChiSquareDRO(nominal, 1.0, validate=True)(loss)


def test_penalized_chi_square_rejects_a_scalar_nominal() -> None:
    with pytest.raises(ValueError, match="scalar tensor"):
        PenalizedChiSquareDRO(torch.tensor(1.0), 1.0)


def test_penalized_chi_square_rejects_an_invalid_eps() -> None:
    nominal, _, _ = INSTANCES[0].tensors()

    with pytest.raises(ValueError, match="eps"):
        PenalizedChiSquareDRO(nominal, 1.0, eps=0.0)


@pytest.mark.parametrize("shape", [(), (3,), (2, 5)], ids=str)
def test_penalized_chi_square_rejects_a_mismatched_loss_shape(
    shape: tuple[int, ...],
) -> None:
    nominal, _, _ = INSTANCES[0].tensors()

    with pytest.raises(ValueError, match="loss must have shape"):
        PenalizedChiSquareDRO(nominal, 1.0)(torch.zeros(shape, dtype=torch.float64))


def test_penalized_chi_square_rejects_a_penalty_batch_that_does_not_broadcast() -> None:
    nominal, loss, _ = INSTANCES[0].tensors()
    objective = PenalizedChiSquareDRO(nominal, torch.ones(3, dtype=torch.float64))

    with pytest.raises(ValueError, match="batch shapes do not broadcast"):
        objective(loss.expand(2, -1))
