"""Performance guard for the ambiguity sets and the minimax solve in `optora.dro`.

Workloads are batched float32 losses, the shape a training step produces,
except for the float64 chi-square case taken from a paper reproduction.
Every exact set runs a trip count fixed by the dtype, so its forward and
backward passes must issue zero host synchronizations, and so must the
minibatch estimators built on them, the penalized chi-square objective,
the online group-DRO step and the continuous Wasserstein adversaries; the
general `PhiAmbiguitySet` dual and the nested minimax solve pay one per
convergence checkpoint.
"""

import functools
import math
from collections.abc import Callable
from typing import Any

import pytest
import torch

from optora.divergences.f_divergence import PhiDivergence
from optora.dro.continuous_wasserstein import (
    project_ball,
    squared_distance,
    steepest_ascent,
    transport_map,
)
from optora.dro.group_dro import OnlineGroupDRO, group_losses
from optora.dro.kl_dro import KLAmbiguitySet
from optora.dro.minibatch import MultilevelMonteCarloEstimator, StochasticPhiDual
from optora.dro.minimax_solver import MinimaxProblem, MinimaxSolver
from optora.dro.phi_dro import (
    ChiSquareAmbiguitySet,
    PenalizedChiSquareDRO,
    PhiAmbiguitySet,
    chi_square_conjugate,
)
from optora.dro.sinkhorn_dro import SinkhornAmbiguitySet
from optora.dro.wasserstein_dro import WassersteinAmbiguitySet
from optora.solvers.gradient_descent import GradientDescent
from tests.dro.specs import SetSpec, spec_parameters

BATCH = 16
SUPPORT = 256
RADIUS = 0.1

# The CUDA legs time the device the workload was reported on; CI has none.
DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(
            not torch.cuda.is_available(), reason="no CUDA device is available"
        ),
    ),
]


def _nominal(generator: torch.Generator) -> torch.Tensor:
    weights = torch.rand(SUPPORT, generator=generator) + 0.5
    return weights / weights.sum()


def _line_cost() -> torch.Tensor:
    points = torch.linspace(0.0, 1.0, SUPPORT)
    return torch.abs(points[:, None] - points[None, :])


def _batched_loss(generator: torch.Generator) -> torch.Tensor:
    return torch.randn(BATCH, SUPPORT, generator=generator)


@spec_parameters
def test_worst_case_expectation(
    spec: SetSpec, guarded_benchmark: Callable[..., Any]
) -> None:
    generator = torch.Generator().manual_seed(0)
    ambiguity_set = spec.build(_nominal(generator), _line_cost(), RADIUS)
    loss = _batched_loss(generator)

    value = guarded_benchmark(
        lambda: ambiguity_set.worst_case_expectation(loss), host_syncs=0
    )

    assert value.shape == (BATCH,)


@spec_parameters
def test_worst_case_expectation_gradient(
    spec: SetSpec, guarded_benchmark: Callable[..., Any]
) -> None:
    generator = torch.Generator().manual_seed(0)
    ambiguity_set = spec.build(_nominal(generator), _line_cost(), RADIUS)
    loss = _batched_loss(generator).requires_grad_()

    def gradient() -> torch.Tensor:
        value = ambiguity_set.worst_case_expectation(loss).sum()
        (grad,) = torch.autograd.grad(value, loss)
        return grad

    grad = guarded_benchmark(gradient, host_syncs=0)

    assert grad.shape == loss.shape


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("support", [100, 1000])
def test_chi_square_reproduction_workload(
    support: int, device: str, guarded_benchmark: Callable[..., Any]
) -> None:
    # Issue #108: the Duchi and Namkoong (2019) reproduction evaluates 400
    # float64 losses with one radius each, forward and backward. The 52
    # bisection steps this replaced were bound by kernel launches on a GPU.
    batch = 400
    generator = torch.Generator().manual_seed(0)
    weights = torch.rand(support, generator=generator, dtype=torch.float64) + 0.5
    radius = torch.logspace(-4, 1, batch, dtype=torch.float64, device=device)
    ambiguity_set = ChiSquareAmbiguitySet((weights / weights.sum()).to(device), radius)
    loss = torch.randn(batch, support, generator=generator, dtype=torch.float64)
    loss = loss.to(device).requires_grad_()

    def gradient() -> torch.Tensor:
        value = ambiguity_set.worst_case_expectation(loss).sum()
        (grad,) = torch.autograd.grad(value, loss)
        return grad

    grad = guarded_benchmark(gradient, host_syncs=0)

    assert grad.shape == loss.shape


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device is available")
@pytest.mark.parametrize("graphed", [False, True], ids=["eager", "graphed"])
def test_chi_square_minibatch_training_step(
    graphed: bool, guarded_benchmark: Callable[..., Any]
) -> None:
    # Levy et al. (2020) train a linear head on 500 features with the
    # chi-square plug-in on minibatches of 10 to 5000. One eager step is
    # bound by kernel launches at every batch size on a laptop GPU, and
    # replaying the captured forward and backward pass removes that cost.
    # The optimizer update runs eagerly in both legs.
    device = torch.device("cuda")
    batch, features, classes = 50, 500, 10
    generator = torch.Generator().manual_seed(0)
    data = torch.randn(batch, features, generator=generator).to(device)
    targets = torch.randint(classes, (batch,), generator=generator).to(device)
    ambiguity_set = ChiSquareAmbiguitySet(
        torch.full((batch,), 1.0 / batch, device=device), radius=2.0
    )
    model = torch.nn.Linear(features, classes).to(device)
    optimizer = torch.optim.SGD(
        model.parameters(), lr=1e-3, momentum=0.9, nesterov=True
    )

    def forward_backward() -> None:
        per_sample = torch.nn.functional.cross_entropy(
            model(data), targets, reduction="none"
        )
        ambiguity_set.worst_case_expectation(per_sample).backward()

    if graphed:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                model.zero_grad(set_to_none=True)
                forward_backward()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        model.zero_grad(set_to_none=True)
        with torch.cuda.graph(graph):
            forward_backward()

        def step() -> None:
            graph.replay()
            optimizer.step()

    else:

        def step() -> None:
            optimizer.zero_grad()
            forward_backward()
            optimizer.step()

    guarded_benchmark(step, host_syncs=0)

    assert all(parameter.grad is not None for parameter in model.parameters())


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("device", DEVICES)
def test_kl_batched_tilt_search(
    device: str, dtype: torch.dtype, guarded_benchmark: Callable[..., Any]
) -> None:
    # Issue #109: 400 losses over 100 scenarios are 40000 entries per tilt,
    # which the CPU bisects and a GPU searches 7 or 3 tilts per step.
    batch, support = 400, 100
    generator = torch.Generator().manual_seed(0)
    weights = torch.rand(support, generator=generator, dtype=dtype) + 0.5
    radius = torch.logspace(-6, 0, batch, dtype=dtype, device=device)
    ambiguity_set = KLAmbiguitySet((weights / weights.sum()).to(device), radius)
    loss = torch.randn(batch, support, generator=generator, dtype=dtype)
    loss = loss.to(device).requires_grad_()

    def gradient() -> torch.Tensor:
        value = ambiguity_set.worst_case_expectation(loss).sum()
        (grad,) = torch.autograd.grad(value, loss)
        return grad

    grad = guarded_benchmark(gradient, host_syncs=0)

    assert grad.shape == loss.shape


@pytest.mark.parametrize("device", DEVICES)
def test_wasserstein_batched_cost_workload(
    device: str, guarded_benchmark: Callable[..., Any]
) -> None:
    # The Mohajerin Esfahani and Kuhn (2018) reproduction draws its own sample
    # in every one of 200 simulations, so each needs its own ground cost. One
    # batched cost replaces a Python loop of one set per simulation.
    batch, support, dimension = 64, 128, 10
    generator = torch.Generator().manual_seed(0)
    points = torch.randn(batch, support, dimension, generator=generator)
    points = points.to(torch.float64)
    cost = torch.cdist(points, points, p=1).to(device)
    nominal = torch.full((support,), 1.0 / support, dtype=torch.float64, device=device)
    radius = torch.logspace(-3, 0, batch, dtype=torch.float64, device=device)
    ambiguity_set = WassersteinAmbiguitySet(nominal, cost, radius)
    loss = torch.randn(batch, support, generator=generator, dtype=torch.float64)
    loss = loss.to(device).requires_grad_()

    def gradient() -> torch.Tensor:
        value = ambiguity_set.worst_case_expectation(loss).sum()
        (grad,) = torch.autograd.grad(value, loss)
        return grad

    grad = guarded_benchmark(gradient, host_syncs=0)

    assert grad.shape == loss.shape


def test_sinkhorn_worst_case_expectation_and_gradient(
    guarded_benchmark: Callable[..., Any],
) -> None:
    # A tilt bisection over a batch of (n, n) kernel tilts: no host reads.
    generator = torch.Generator().manual_seed(0)
    ambiguity_set = SinkhornAmbiguitySet(
        _nominal(generator), _line_cost(), epsilon=0.05, radius=RADIUS
    )
    loss = _batched_loss(generator).requires_grad_()

    def gradient() -> torch.Tensor:
        value = ambiguity_set.worst_case_expectation(loss).sum()
        (grad,) = torch.autograd.grad(value, loss)
        return grad

    grad = guarded_benchmark(gradient, host_syncs=0)

    assert grad.shape == loss.shape


def test_online_group_dro_step(guarded_benchmark: Callable[..., Any]) -> None:
    # One training step of online group DRO: the group means, the
    # exponentiated-gradient ascent on the weights, the weighted loss and its
    # gradient, one adversary per batch element. Nothing reads the host.
    num_groups = 8
    generator = torch.Generator().manual_seed(0)
    groups = torch.randint(num_groups, (SUPPORT,), generator=generator)
    adversary = OnlineGroupDRO(
        torch.full((BATCH, num_groups), 1.0 / num_groups), step_size=0.01
    )
    loss = _batched_loss(generator).requires_grad_()

    def step() -> torch.Tensor:
        group_loss = group_losses(loss, groups, num_groups)
        adversary.step(group_loss)
        (grad,) = torch.autograd.grad(adversary(group_loss).sum(), loss)
        return grad

    grad = guarded_benchmark(step, host_syncs=0)

    assert grad.shape == loss.shape


def test_phi_worst_case_expectation(guarded_benchmark: Callable[..., Any]) -> None:
    # Run to `max_iter` so the checkpoint count, and with it the
    # synchronization budget, does not depend on when the dual converges.
    max_iter, check_interval = 200, 50
    generator = torch.Generator().manual_seed(0)
    ambiguity_set = PhiAmbiguitySet(
        _nominal(generator),
        divergence=PhiDivergence(phi=lambda t: t * torch.log(t) - t + 1.0),
        radius=RADIUS,
        phi_conjugate=lambda s: torch.exp(s) - 1.0,
        dual_solver=GradientDescent(
            step_size=0.1, max_iter=max_iter, tol=1e-30, check_interval=check_interval
        ),
    )
    loss = _batched_loss(generator)

    value = guarded_benchmark(
        lambda: ambiguity_set.worst_case_expectation(loss),
        host_syncs=max_iter // check_interval,
    )

    assert value.shape == (BATCH,)


def test_minimax_solve(guarded_benchmark: Callable[..., Any]) -> None:
    # A least-squares decision under a KL ambiguity set. The outer solver
    # never reaches a checkpoint, so the whole nested solve, every inner
    # tilt bisection included, must stay on the device.
    features = 8
    generator = torch.Generator().manual_seed(0)
    design = torch.randn(SUPPORT, features, generator=generator)
    targets = torch.randn(SUPPORT, generator=generator)
    problem = MinimaxProblem(
        ambiguity_set=KLAmbiguitySet(_nominal(generator), radius=RADIUS),
        loss_fn=lambda x: (design @ x - targets) ** 2,
        initial_point=torch.zeros(features),
    )
    solver = MinimaxSolver(
        solver=GradientDescent(
            step_size=0.05, max_iter=20, tol=1e-30, check_interval=1000
        )
    )

    result = guarded_benchmark(lambda: solver.solve(problem), host_syncs=0)

    assert result.point.shape == (features,)


def test_multilevel_estimate_gradient(guarded_benchmark: Callable[..., Any]) -> None:
    # The largest level: three plug-in solves on 32 * 2**3 = SUPPORT samples.
    estimator = MultilevelMonteCarloEstimator(
        functools.partial(KLAmbiguitySet, radius=RADIUS),
        base_batch_size=SUPPORT // 8,
        max_level=3,
    )
    loss = _batched_loss(torch.Generator().manual_seed(0)).requires_grad_()

    def gradient() -> torch.Tensor:
        (grad,) = torch.autograd.grad(estimator(loss).sum(), loss)
        return grad

    grad = guarded_benchmark(gradient, host_syncs=0)

    assert grad.shape == loss.shape


@pytest.mark.parametrize("device", DEVICES)
def test_penalized_chi_square_gradient(
    device: str, guarded_benchmark: Callable[..., Any]
) -> None:
    # The penalized chi-square objective of Levy et al. (2020) over a sweep of
    # penalties, forward and backward: one sort, no host reads.
    generator = torch.Generator().manual_seed(0)
    penalty = torch.logspace(-2, 1, BATCH, device=device)
    objective = PenalizedChiSquareDRO(_nominal(generator).to(device), penalty)
    loss = _batched_loss(generator).to(device).requires_grad_()

    def gradient() -> torch.Tensor:
        (grad,) = torch.autograd.grad(objective(loss).sum(), loss)
        return grad

    grad = guarded_benchmark(gradient, host_syncs=0)

    assert grad.shape == loss.shape


def test_stochastic_phi_dual_gradient(guarded_benchmark: Callable[..., Any]) -> None:
    dual = StochasticPhiDual(RADIUS, chi_square_conjugate)
    loss = _batched_loss(torch.Generator().manual_seed(0)).requires_grad_()

    def gradient() -> torch.Tensor:
        (grad,) = torch.autograd.grad(dual(loss).sum(), loss)
        return grad

    grad = guarded_benchmark(gradient, host_syncs=0)

    assert grad.shape == loss.shape


@pytest.mark.parametrize("device", DEVICES)
def test_continuous_wasserstein_transport_map(
    device: str, guarded_benchmark: Callable[..., Any]
) -> None:
    # The inner ascent of Sinha et al. (2018) on a small classifier: 16 steps
    # of a forward and backward pass over a batch of SUPPORT inputs.
    features, classes = 32, 10
    generator = torch.Generator().manual_seed(0)
    torch.manual_seed(0)
    network = torch.nn.Sequential(
        torch.nn.Linear(features, 64), torch.nn.ELU(), torch.nn.Linear(64, classes)
    ).to(device)
    inputs = torch.randn(SUPPORT, features, generator=generator).to(device)
    labels = torch.randint(classes, (SUPPORT,), generator=generator).to(device)

    def loss(points: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.cross_entropy(
            network(points), labels, reduction="none"
        )

    points = guarded_benchmark(lambda: transport_map(loss, inputs, 0.5), host_syncs=0)

    assert squared_distance(points, inputs).shape == (SUPPORT,)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    ("order", "ground"),
    [(math.inf, math.inf), (math.inf, 2.0), (2.0, math.inf), (2.0, 2.0)],
    ids=["W_inf-l_inf", "W_inf-l_2", "W_2-l_inf", "W_2-l_2"],
)
def test_wasserstein_ball_ascent_step(
    device: str, order: float, ground: float, guarded_benchmark: Callable[..., Any]
) -> None:
    # One projected ascent step of Bai et al. (2023) on SUPPORT CIFAR-sized
    # inputs, with the gradient given. The (W_2, l_inf) projection sorts
    # every example once and bisects on one multiplier.
    generator = torch.Generator().manual_seed(0)
    inputs = torch.rand(SUPPORT, 3, 32, 32, generator=generator).to(device)
    gradient = torch.randn(SUPPORT, 3, 32, 32, generator=generator).to(device)

    def step() -> torch.Tensor:
        moved = inputs + 0.01 * steepest_ascent(gradient, order, ground)
        return project_ball(moved, inputs, 8 / 255, order, ground)

    points = guarded_benchmark(step, host_syncs=0)

    assert points.shape == inputs.shape
