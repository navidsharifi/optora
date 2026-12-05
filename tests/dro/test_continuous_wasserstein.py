r"""Tests for the continuous Wasserstein adversaries.

The transport map of Sinha et al. (2018) is checked against the exact
maximizer of linear and quadratic losses, against an independent PyTorch
transcription of the authors' `wrm` loop, and against `GradientDescent` on
the same strongly concave inner problem.

The ball functions of Bai et al. (2023) are checked against transcriptions
of the authors' `adv_dir` and `proj`, against Hoelder's inequality for the
direction, and against the optimality conditions of the Euclidean
projection: membership, idempotence, the variational inequality, the KKT
conditions of the $(W_2, \ell_\infty)$ case and a solution of these
conditions by SciPy root finding.
"""

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
import torch
from scipy.optimize import brentq
from torch import nn

from optora.core.solver_base import MinimizationProblem
from optora.dro.continuous_wasserstein import (
    first_order_sensitivity,
    project_ball,
    squared_distance,
    steepest_ascent,
    transport_cost,
    transport_map,
    wasserstein_distance,
)
from optora.solvers.gradient_descent import GradientDescent

Loss = Callable[[torch.Tensor], torch.Tensor]

THREATS = [(math.inf, math.inf), (math.inf, 2.0), (2.0, math.inf), (2.0, 2.0)]
THREAT_IDS = ["W_inf-l_inf", "W_inf-l_2", "W_2-l_inf", "W_2-l_2"]
AUTHORS_EPS = 1e-8

DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(
            not torch.cuda.is_available(), reason="no CUDA device is available"
        ),
    ),
]


def _network(seed: int = 0, dtype: torch.dtype = torch.float64) -> nn.Module:
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(3, 8), nn.ELU(), nn.Linear(8, 2)).to(dtype)


def _cross_entropy(network: nn.Module, labels: torch.Tensor) -> Loss:
    def loss(points: torch.Tensor) -> torch.Tensor:
        return nn.functional.cross_entropy(network(points), labels, reduction="none")

    return loss


def _inputs(*shape: int, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    return torch.randn(*shape, generator=torch.Generator().manual_seed(0), dtype=dtype)


def _authors_wrm(
    loss: Loss, inputs: torch.Tensor, eps: float, steps: int
) -> torch.Tensor:
    """The loop of `attacks_tf.wrm` in the authors' code, written in PyTorch."""
    x = inputs.detach().requires_grad_(True)
    (grad,) = torch.autograd.grad((eps * loss(x)).sum(), x)
    x_adv = (inputs + grad).detach()
    for t in range(steps):
        x_adv.requires_grad_(True)
        (grad,) = torch.autograd.grad((eps * loss(x_adv)).sum(), x_adv)
        grad2 = x_adv - inputs
        x_adv = (x_adv + (grad - grad2) / math.sqrt(t + 2)).detach()
    return x_adv


def test_squared_distance_sums_every_dimension_but_the_first() -> None:
    points = torch.arange(12.0).reshape(2, 3, 2)

    distance = squared_distance(points, torch.zeros(2, 3, 2))

    assert distance.tolist() == [55.0, 451.0]


def test_squared_distance_of_scalar_examples_is_the_squared_difference() -> None:
    distance = squared_distance(torch.tensor([1.0, -2.0]), torch.tensor([0.0, 1.0]))

    assert distance.tolist() == [1.0, 9.0]


def test_squared_distance_of_an_empty_batch_is_empty() -> None:
    assert squared_distance(torch.zeros(0, 3), torch.zeros(0, 3)).shape == (0,)


def test_squared_distance_promotes_dtypes_and_keeps_half_precision(
    half_dtype: torch.dtype,
) -> None:
    points = torch.full((2, 300), 1.0, dtype=half_dtype)
    inputs = torch.zeros(2, 300, dtype=half_dtype)

    assert squared_distance(points, inputs).dtype == half_dtype
    assert squared_distance(points, inputs).tolist() == [300.0, 300.0]
    assert squared_distance(points, inputs.double()).dtype == torch.float64


@pytest.mark.parametrize(
    ("points", "inputs", "message"),
    [
        (torch.zeros(2, 3), torch.zeros(3, 2), "same shape"),
        (torch.zeros(2, 3), torch.zeros(2, 1), "same shape"),
        (torch.tensor(1.0), torch.tensor(0.0), "scalar"),
    ],
)
def test_squared_distance_rejects_invalid_shapes(
    points: torch.Tensor, inputs: torch.Tensor, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        squared_distance(points, inputs)


@pytest.mark.parametrize("penalty", [0.1, 1.0, 7.5])
def test_a_linear_loss_is_solved_exactly_by_the_first_step(
    penalty: float, dtype: torch.dtype
) -> None:
    slope = torch.tensor([[1.0, -2.0, 0.5], [0.0, 3.0, 1.0]], dtype=dtype)
    inputs = _inputs(2, 3, dtype=dtype)

    points = transport_map(lambda z: (z * slope).sum(1), inputs, penalty, num_steps=5)

    assert points.dtype == dtype
    torch.testing.assert_close(points, inputs + slope / (2 * penalty))


def test_a_quadratic_loss_converges_to_its_maximizer() -> None:
    # The loss 0.5 z^T A z has the maximizer (2 gamma I - A)^{-1} 2 gamma z0,
    # which is unique because the largest eigenvalue of A is below 2 gamma.
    generator = torch.Generator().manual_seed(0)
    basis, _ = torch.linalg.qr(
        torch.randn(4, 4, generator=generator, dtype=torch.float64)
    )
    eigenvalues = torch.tensor([1.5, 0.5, -1.0, 0.0], dtype=torch.float64)
    curvature = basis @ torch.diag(eigenvalues) @ basis.T
    inputs = torch.randn(3, 4, generator=generator, dtype=torch.float64)
    penalty = 2.0

    points = transport_map(
        lambda z: 0.5 * ((z @ curvature) * z).sum(1), inputs, penalty, num_steps=400
    )

    system = 2 * penalty * torch.eye(4, dtype=torch.float64) - curvature
    exact = torch.linalg.solve(system, 2 * penalty * inputs.T).T
    torch.testing.assert_close(points, exact, atol=1e-8, rtol=0)


@pytest.mark.parametrize("num_steps", [1, 2, 16])
def test_matches_the_authors_wrm_loop(num_steps: int) -> None:
    network = _network()
    loss = _cross_entropy(network, torch.tensor([0, 1, 1, 0, 1]))
    inputs = _inputs(5, 3)

    points = transport_map(loss, inputs, penalty=1 / 2.6, num_steps=num_steps)

    torch.testing.assert_close(points, _authors_wrm(loss, inputs, 1.3, num_steps - 1))


def test_reaches_the_maximizer_found_by_gradient_descent() -> None:
    network = _network(seed=1)
    loss = _cross_entropy(network, torch.tensor([1, 0, 1, 1]))
    inputs = _inputs(4, 3)
    penalty = 3.0

    def objective(points: torch.Tensor) -> torch.Tensor:
        return -(loss(points) - penalty * squared_distance(points, inputs)).sum()

    solver = GradientDescent(step_size=0.05, max_iter=20_000, tol=1e-12)
    oracle = solver.solve(MinimizationProblem(objective, inputs.clone()))

    assert oracle.converged
    torch.testing.assert_close(
        transport_map(loss, inputs, penalty, num_steps=200),
        oracle.point,
        atol=1e-9,
        rtol=0,
    )
    torch.testing.assert_close(
        transport_map(loss, inputs, penalty, num_steps=16),
        oracle.point,
        atol=1e-3,
        rtol=0,
    )


def test_the_transport_cost_falls_as_the_penalty_grows() -> None:
    network = _network(seed=3)
    loss = _cross_entropy(network, torch.tensor([0, 1, 0, 1, 1, 0]))
    inputs = _inputs(6, 3)
    penalties = torch.logspace(-0.5, 2, 6, dtype=torch.float64)

    cost = torch.stack(
        [
            squared_distance(transport_map(loss, inputs, float(gamma)), inputs).mean()
            for gamma in penalties
        ]
    )

    assert bool(torch.all(cost[1:] < cost[:-1]))


def test_a_penalty_per_example_equals_separate_solves() -> None:
    network = _network(seed=2)
    labels = torch.tensor([0, 1, 0])
    inputs = _inputs(3, 3)
    penalties = torch.tensor([0.5, 2.0, 10.0], dtype=torch.float64)

    joint = transport_map(_cross_entropy(network, labels), inputs, penalties)

    for index in range(3):
        alone = transport_map(
            _cross_entropy(network, labels[index : index + 1]),
            inputs[index : index + 1],
            float(penalties[index]),
        )
        torch.testing.assert_close(joint[index : index + 1], alone)


@pytest.mark.parametrize(
    "penalty",
    [torch.tensor(0.7), torch.tensor([0.7]), torch.full((4,), 0.7)],
    ids=["scalar", "one", "per-example"],
)
def test_a_constant_tensor_penalty_equals_the_float(penalty: torch.Tensor) -> None:
    network = _network()
    loss = _cross_entropy(network, torch.tensor([0, 1, 1, 0]))
    inputs = _inputs(4, 3)

    torch.testing.assert_close(
        transport_map(loss, inputs, penalty), transport_map(loss, inputs, 0.7)
    )


@pytest.mark.parametrize("penalty", [math.inf, torch.tensor([math.inf, 1.0])])
def test_an_infinite_penalty_leaves_the_inputs_unchanged(
    penalty: float | torch.Tensor,
) -> None:
    loss = _cross_entropy(_network(), torch.tensor([0, 1]))
    inputs = _inputs(2, 3)

    points = transport_map(loss, inputs, penalty)

    torch.testing.assert_close(points[0], inputs[0], atol=0, rtol=0)


def test_an_empty_batch_returns_an_empty_batch() -> None:
    loss = _cross_entropy(_network(), torch.zeros(0, dtype=torch.long))
    inputs = torch.zeros(0, 3, dtype=torch.float64)

    assert transport_map(loss, inputs, 1.0).shape == (0, 3)


def test_images_keep_their_shape_and_dtype() -> None:
    torch.manual_seed(0)
    network = nn.Sequential(
        nn.Conv2d(1, 2, 3), nn.ELU(), nn.Flatten(), nn.LazyLinear(3)
    )
    inputs = torch.rand(4, 1, 6, 6, generator=torch.Generator().manual_seed(0))
    loss = _cross_entropy(network, torch.tensor([0, 1, 2, 0]))

    points = transport_map(loss, inputs, 0.5)

    assert points.shape == inputs.shape and points.dtype == torch.float32
    assert not points.requires_grad


def test_scalar_examples_are_transported() -> None:
    inputs = torch.tensor([0.0, 1.0, -1.0], dtype=torch.float64)

    points = transport_map(torch.sin, inputs, 2.0, num_steps=400)

    # The maximizer of sin(z) - 2 (z - z0)^2 solves cos(z) = 4 (z - z0).
    torch.testing.assert_close(torch.cos(points), 4 * (points - inputs))


def test_half_precision_is_transported_in_float32(half_dtype: torch.dtype) -> None:
    slope = torch.tensor([[1.0, -2.0, 0.5]])
    inputs = torch.tensor([[0.5, 0.25, -1.0]])
    seen: list[torch.dtype] = []

    def loss(points: torch.Tensor) -> torch.Tensor:
        seen.append(points.dtype)
        return (points * slope.to(points.dtype)).sum(1)

    points = transport_map(loss, inputs.to(half_dtype), 0.3)

    assert points.dtype == half_dtype and set(seen) == {half_dtype}
    torch.testing.assert_close(points, (inputs + slope / 0.6).to(half_dtype))


def test_leaves_every_gradient_untouched_and_works_under_no_grad() -> None:
    network = _network()
    loss = _cross_entropy(network, torch.tensor([0, 1]))
    inputs = _inputs(2, 3).requires_grad_()
    penalty = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)

    with torch.no_grad():
        points = transport_map(loss, inputs, penalty)

    assert all(parameter.grad is None for parameter in network.parameters())
    assert inputs.grad is None and penalty.grad is None
    assert not points.requires_grad
    assert not torch.equal(points, inputs.detach())


def test_a_training_step_descends_the_loss_at_the_transported_points() -> None:
    # The gradient of the surrogate is the gradient of the loss at the fixed
    # map (Danskin's theorem), so it equals the gradient taken by hand at the
    # same points.
    network = _network()
    labels = torch.tensor([0, 1, 1, 0])
    loss = _cross_entropy(network, labels)
    inputs = _inputs(4, 3)

    points = transport_map(loss, inputs, 0.8)
    loss(points).mean().backward()

    expected = torch.autograd.grad(
        _cross_entropy(network, labels)(points.clone()).mean(),
        list(network.parameters()),
    )
    for parameter, gradient in zip(network.parameters(), expected, strict=True):
        torch.testing.assert_close(parameter.grad, gradient)


def test_vmap_over_penalties_equals_separate_solves() -> None:
    network = _network()
    loss = _cross_entropy(network, torch.tensor([0, 1, 1]))
    inputs = _inputs(3, 3)
    penalties = torch.tensor([0.3, 1.0, 4.0], dtype=torch.float64)

    mapped = torch.func.vmap(lambda gamma: transport_map(loss, inputs, gamma))(
        penalties
    )

    for index, gamma in enumerate(penalties):
        torch.testing.assert_close(
            mapped[index], transport_map(loss, inputs, float(gamma))
        )


def test_torch_func_grad_treats_the_map_as_a_constant() -> None:
    network = _network()
    labels = torch.tensor([0, 1, 1, 0])
    inputs = _inputs(4, 3)
    parameters = {name: value.detach() for name, value in network.named_parameters()}

    def robust_loss(params: dict[str, torch.Tensor]) -> torch.Tensor:
        def loss(points: torch.Tensor) -> torch.Tensor:
            logits = torch.func.functional_call(network, params, (points,))
            return nn.functional.cross_entropy(logits, labels, reduction="none")

        return loss(transport_map(loss, inputs, 0.8)).mean()

    functional = torch.func.grad(robust_loss)(parameters)

    robust_loss(dict(network.named_parameters())).backward()
    for name, parameter in network.named_parameters():
        torch.testing.assert_close(functional[name], parameter.grad)


def test_issues_no_host_synchronization(host_sync_counter: Callable[[], Any]) -> None:
    network = _network(dtype=torch.float32)
    loss = _cross_entropy(network, torch.tensor([0, 1, 1, 0]))
    inputs = _inputs(4, 3, dtype=torch.float32)
    penalty = torch.full((4,), 0.5)

    with host_sync_counter() as syncs:
        transport_map(loss, inputs, penalty)
        squared_distance(inputs, inputs)

    assert len(syncs) == 0


@pytest.mark.parametrize("device", DEVICES)
def test_runs_on_the_device_of_the_inputs(device: str) -> None:
    labels = torch.tensor([0, 1, 1, 0, 1])
    inputs = _inputs(5, 3)
    penalty = torch.tensor([0.5, 0.7, 1.0, 2.0, 0.9], dtype=torch.float64)

    reference = transport_map(_cross_entropy(_network(), labels), inputs, penalty)
    points = transport_map(
        _cross_entropy(_network().to(device), labels.to(device)),
        inputs.to(device),
        penalty,
    )

    assert points.device.type == device
    torch.testing.assert_close(points.cpu(), reference)


@pytest.mark.parametrize(
    ("penalty", "num_steps", "message"),
    [
        (0.0, 16, "penalty must be positive"),
        (-1.0, 16, "penalty must be positive"),
        (math.nan, 16, "penalty must be positive"),
        (1.0, 0, "num_steps"),
        (torch.ones(2, 2), 16, r"penalty must have shape"),
        (torch.ones(3), 16, r"penalty must have shape \(\), \(1,\) or \(2,\)"),
    ],
)
def test_rejects_invalid_arguments(
    penalty: float | torch.Tensor, num_steps: int, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        transport_map(lambda z: z.sum(1), torch.zeros(2, 2), penalty, num_steps)


@pytest.mark.parametrize(
    ("inputs", "message"),
    [
        (torch.tensor(1.0), "scalar"),
        (torch.zeros(2, 3, dtype=torch.long), "floating point"),
    ],
)
def test_rejects_invalid_inputs(inputs: torch.Tensor, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        transport_map(lambda z: z.sum(-1), inputs, 1.0)


@pytest.mark.parametrize(
    "loss",
    [lambda z: z.sum(), lambda z: z, lambda z: z.sum(1, keepdim=True)],
    ids=["mean-reduced", "unreduced", "keepdim"],
)
def test_rejects_a_loss_without_one_value_per_example(loss: Loss) -> None:
    with pytest.raises(ValueError, match="one value per example"):
        transport_map(loss, torch.zeros(2, 3), 1.0)


def test_rejects_a_loss_that_ignores_the_points() -> None:
    weight = torch.ones(2, requires_grad=True)

    with pytest.raises(ValueError, match="does not depend on the points"):
        transport_map(lambda z: weight * 1.0, torch.zeros(2, 3), 1.0)


def _batch(seed: int, *shape: int, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(*(shape or (6, 3, 4, 4)), generator=generator, dtype=dtype)


def _authors_conjugates(order: float, ground: float) -> tuple[int, int]:
    """The integers `q` and `s` that the authors' `Attacker` takes."""
    return (1 if order == math.inf else 2), (1 if ground == math.inf else 2)


def _authors_data_dist(
    first: torch.Tensor | int, second: torch.Tensor, q: int, s: int
) -> torch.Tensor:
    """`Attacker.data_dist` of the authors' `attacker.py`."""
    r = float("inf") if s == 1 else 2
    p = float("inf") if q == 1 else 2
    norm = (first - second).norm(p=r, dim=(1, 2, 3))
    distance: torch.Tensor = norm.pow(p).mean().pow(1 / p)
    return distance


def _authors_adv_dir(grad: torch.Tensor, q: int, s: int) -> torch.Tensor:
    """`Attacker.adv_dir` of the authors' `attacker.py`, after the gradient."""
    grad_norm = grad.norm(p=s, dim=(1, 2, 3)).reshape((-1, 1, 1, 1))
    direction: torch.Tensor = (
        torch.sign(grad)
        * torch.abs(grad).pow(s - 1)
        * (grad_norm + AUTHORS_EPS).pow(q - s)
    )
    if q == 1:
        return direction
    return direction / (_authors_data_dist(0, direction, q, s) + AUTHORS_EPS)


def _authors_proj(
    x_cur: torch.Tensor, x: torch.Tensor, delta: float, q: int, s: int
) -> torch.Tensor:
    r"""`Attacker.proj` of the authors' code, except for $(W_\infty, \ell_2)$."""
    if q == 1:
        return x + (x_cur - x).clamp(-delta, delta)
    dist = _authors_data_dist(x_cur, x, q, s)
    r = torch.clamp(delta / (dist + AUTHORS_EPS), max=1.0)
    img_dist = (x_cur - x).norm(p=float("inf"), dim=(1, 2, 3)).reshape(-1, 1, 1, 1)
    if s == 1:
        return x + torch.minimum(torch.maximum(x_cur - x, -r * img_dist), r * img_dist)
    return x + (x_cur - x) * r


def _brentq_mixed_projection(
    moves: npt.NDArray[np.float64], radius: float
) -> npt.NDArray[np.float64]:
    r"""Solve the $(W_2, \ell_\infty)$ projection by nested root finding.

    Each bound $t_i(\lambda)$ is the root of
    $\sum_j (\lvert m_{ij} \rvert - t)_+ - \lambda t$ on
    $[0, \lVert m_i \rVert_\infty]$, and $\lambda$ the root of
    $\frac1n \sum_i t_i(\lambda)^2 - \delta^2$, both found by `brentq`
    without the sort of the library.
    """
    magnitudes = np.abs(moves)

    def bound(row: npt.NDArray[np.float64], multiplier: float) -> float:
        return float(
            brentq(
                lambda t: np.clip(row - t, 0, None).sum() - multiplier * t,
                0.0,
                row.max(),
                xtol=1e-15,
            )
        )

    def excess(multiplier: float) -> float:
        bounds = [bound(row, multiplier) for row in magnitudes]
        return float(np.mean(np.square(bounds)) - radius**2)

    upper = 1.0
    while excess(upper) > 0:
        upper *= 2
    multiplier = brentq(excess, 0.0, upper, xtol=1e-15)
    bounds = np.array([bound(row, multiplier) for row in magnitudes])[:, None]
    projection: npt.NDArray[np.float64] = np.clip(moves, -bounds, bounds)
    return projection


def test_transport_cost_is_the_norm_of_each_move() -> None:
    inputs = torch.zeros(2, 1, 2, 2)
    points = torch.tensor([[3.0, 0.0, 0.0, 4.0], [1.0, -2.0, 2.0, 0.0]]).reshape(
        2, 1, 2, 2
    )

    assert transport_cost(points, inputs, 2.0).tolist() == [5.0, 3.0]
    assert transport_cost(points, inputs, math.inf).tolist() == [4.0, 2.0]


def test_transport_cost_of_scalar_examples_is_the_absolute_difference() -> None:
    cost = transport_cost(torch.tensor([1.0, -2.0]), torch.tensor([0.0, 1.0]), 2.0)

    assert cost.tolist() == [1.0, 3.0]


def test_transport_cost_of_an_empty_batch_is_empty() -> None:
    assert transport_cost(torch.zeros(0, 3), torch.zeros(0, 3), 2.0).shape == (0,)


def test_wasserstein_distance_is_the_root_mean_square_or_the_maximum() -> None:
    inputs = torch.zeros(2, 2, dtype=torch.float64)
    points = torch.tensor([[3.0, 4.0], [0.0, 0.0]], dtype=torch.float64)

    expected = {
        (2.0, 2.0): math.sqrt(12.5),
        (2.0, math.inf): math.sqrt(8.0),
        (math.inf, 2.0): 5.0,
        (math.inf, math.inf): 4.0,
    }
    for (order, ground), value in expected.items():
        torch.testing.assert_close(
            wasserstein_distance(points, inputs, order, ground),
            torch.tensor(value, dtype=torch.float64),
        )


@pytest.mark.parametrize(("order", "ground"), THREATS[2:], ids=THREAT_IDS[2:])
def test_wasserstein_distance_matches_the_authors_data_dist(
    order: float, ground: float
) -> None:
    inputs, points = _batch(0), _batch(1)

    torch.testing.assert_close(
        wasserstein_distance(points, inputs, order, ground),
        _authors_data_dist(points, inputs, *_authors_conjugates(order, ground)),
    )


@pytest.mark.parametrize(("order", "ground"), THREATS, ids=THREAT_IDS)
def test_first_order_sensitivity_matches_its_definition(
    order: float, ground: float
) -> None:
    gradient = _batch(2)
    q, s = _authors_conjugates(order, ground)
    norms = gradient.flatten(1).norm(p=s, dim=1)

    torch.testing.assert_close(
        first_order_sensitivity(gradient, order, ground),
        norms.pow(q).mean().pow(1 / q),
    )


@pytest.mark.parametrize(("order", "ground"), THREATS, ids=THREAT_IDS)
def test_steepest_ascent_matches_the_authors_adv_dir(
    order: float, ground: float
) -> None:
    gradient = _batch(3)

    torch.testing.assert_close(
        steepest_ascent(gradient, order, ground),
        _authors_adv_dir(gradient, *_authors_conjugates(order, ground)),
    )


@pytest.mark.parametrize(("order", "ground"), THREATS, ids=THREAT_IDS)
def test_steepest_ascent_has_unit_cost_and_attains_the_sensitivity(
    order: float, ground: float
) -> None:
    # Hoelder's inequality holds with equality at the steepest ascent move.
    gradient = _batch(4)
    direction = steepest_ascent(gradient, order, ground)

    cost = wasserstein_distance(direction, torch.zeros_like(direction), order, ground)
    rate = (gradient * direction).flatten(1).sum(1).mean()

    torch.testing.assert_close(cost, torch.tensor(1.0, dtype=torch.float64))
    torch.testing.assert_close(rate, first_order_sensitivity(gradient, order, ground))


@pytest.mark.parametrize(("order", "ground"), THREATS, ids=THREAT_IDS)
def test_no_move_of_unit_cost_raises_the_loss_faster(
    order: float, ground: float
) -> None:
    gradient = _batch(5)
    best = first_order_sensitivity(gradient, order, ground)
    moves = torch.stack([_batch(100 + seed) for seed in range(32)])
    zero = torch.zeros_like(gradient)

    rates = torch.stack(
        [
            (gradient * move).flatten(1).sum(1).mean()
            / wasserstein_distance(move, zero, order, ground)
            for move in moves
        ]
    )

    assert bool((rates <= best * (1 + 1e-12)).all())


def test_steepest_ascent_of_the_pointwise_threat_models() -> None:
    gradient = _batch(6)
    norms = gradient.flatten(1).norm(dim=1).reshape(-1, 1, 1, 1)

    torch.testing.assert_close(
        steepest_ascent(gradient, math.inf, math.inf), gradient.sign()
    )
    torch.testing.assert_close(
        steepest_ascent(gradient, math.inf, 2.0), gradient / norms
    )


@pytest.mark.parametrize(("order", "ground"), THREATS, ids=THREAT_IDS)
def test_a_zero_gradient_does_not_move(order: float, ground: float) -> None:
    gradient = torch.zeros(3, 2, 2, 2, dtype=torch.float64)
    gradient[0] = 1.0

    direction = steepest_ascent(gradient, order, ground)
    zero = steepest_ascent(torch.zeros_like(gradient), order, ground)

    assert bool(torch.isfinite(direction).all()) and bool((direction[1:] == 0).all())
    assert bool((zero == 0).all())


@pytest.mark.parametrize(("order", "ground"), THREATS, ids=THREAT_IDS)
def test_steepest_ascent_of_scalar_examples_and_of_an_empty_batch(
    order: float, ground: float
) -> None:
    gradient = torch.tensor([2.0, -0.5, 0.0], dtype=torch.float64)

    direction = steepest_ascent(gradient, order, ground)

    assert direction.shape == (3,)
    assert torch.equal(direction.sign(), gradient.sign())
    assert steepest_ascent(torch.zeros(0, 4), order, ground).shape == (0, 4)


@pytest.mark.parametrize(
    ("order", "ground"),
    [(math.inf, math.inf), (2.0, 2.0)],
    ids=["W_inf-l_inf", "W_2-l_2"],
)
def test_project_ball_matches_the_authors_proj(order: float, ground: float) -> None:
    # In these two cases the authors' map is the Euclidean projection.
    inputs = _batch(7)
    points = inputs + 0.5 * _batch(8)

    torch.testing.assert_close(
        project_ball(points, inputs, 0.3, order, ground),
        _authors_proj(points, inputs, 0.3, *_authors_conjugates(order, ground)),
    )


def test_pointwise_l2_projection_only_shrinks_moves_outside_the_ball() -> None:
    inputs = torch.zeros(2, 1, 1, 2)
    points = torch.tensor([[0.3, 0.4], [3.0, 4.0]]).reshape(2, 1, 1, 2)

    projected = project_ball(points, inputs, 1.0, math.inf, 2.0)

    torch.testing.assert_close(projected[0], points[0])
    torch.testing.assert_close(projected[1], points[1] / 5.0)


@pytest.mark.parametrize(("order", "ground"), THREATS, ids=THREAT_IDS)
@pytest.mark.parametrize("radius", [0.0, 0.05, 0.6, 50.0])
def test_projected_points_lie_in_the_ball_and_projection_is_idempotent(
    order: float, ground: float, radius: float
) -> None:
    inputs = _batch(9)
    points = inputs + _batch(10)

    projected = project_ball(points, inputs, radius, order, ground)

    cost = wasserstein_distance(projected, inputs, order, ground)
    assert float(cost) <= radius * (1 + 1e-12)
    torch.testing.assert_close(
        project_ball(projected, inputs, radius, order, ground), projected
    )


@pytest.mark.parametrize(("order", "ground"), THREATS, ids=THREAT_IDS)
def test_points_inside_the_ball_are_left_unchanged(order: float, ground: float) -> None:
    inputs = _batch(11)
    points = inputs + 1e-3 * _batch(12)

    torch.testing.assert_close(
        project_ball(points, inputs, 10.0, order, ground), points
    )


@pytest.mark.parametrize(("order", "ground"), THREATS, ids=THREAT_IDS)
def test_projection_satisfies_the_variational_inequality(
    order: float, ground: float
) -> None:
    # The projection y of m onto a convex set satisfies <m - y, z - y> <= 0
    # for every z in the set. The cost is positively homogeneous, so scaling
    # any move field by delta * u / cost, with u in [0, 1], gives such a z.
    inputs = torch.zeros(6, 3, 4, 4, dtype=torch.float64)
    points = _batch(13)
    radius = 0.4
    shares = torch.rand(32, generator=torch.Generator().manual_seed(0)).tolist()

    projected = project_ball(points, inputs, radius, order, ground)

    for seed, share in enumerate(shares):
        move = _batch(200 + seed)
        feasible = move * (
            radius * share / wasserstein_distance(move, inputs, order, ground)
        )
        inner = ((points - projected) * (feasible - projected)).sum()
        assert float(inner) <= 1e-10


def test_mixed_projection_meets_the_kkt_conditions() -> None:
    # Every clipped example satisfies sum_j (|m_ij| - t_i)_+ = lambda t_i with
    # one multiplier lambda, and the constraint is active.
    moves = _batch(14, 8, 12)
    radius = 0.3

    projected = project_ball(moves, torch.zeros_like(moves), radius, 2.0, math.inf)

    bounds = projected.abs().amax(1)
    excess = (moves.abs() - bounds[:, None]).clamp_min(0).sum(1)
    multipliers = excess / bounds
    torch.testing.assert_close(
        multipliers, multipliers.mean().expand(8), atol=0, rtol=1e-10
    )
    torch.testing.assert_close(
        bounds.square().mean().sqrt(), torch.tensor(radius, dtype=torch.float64)
    )
    torch.testing.assert_close(
        projected, moves.clamp(-bounds[:, None], bounds[:, None]), atol=0, rtol=0
    )


@pytest.mark.parametrize("seed", range(4))
def test_mixed_projection_matches_nested_root_finding(
    seed: int,
) -> None:
    moves = _batch(20 + seed, 4, 5)

    projected = project_ball(moves, torch.zeros_like(moves), 0.4, 2.0, math.inf)

    expected = torch.from_numpy(_brentq_mixed_projection(moves.numpy(), 0.4))
    torch.testing.assert_close(projected, expected, atol=1e-12, rtol=0)


def test_mixed_projection_is_closer_than_the_authors_contraction() -> None:
    inputs = _batch(15)
    points = inputs + _batch(16)

    projected = project_ball(points, inputs, 0.2, 2.0, math.inf)
    authors = _authors_proj(points, inputs, 0.2, 2, 1)

    assert float((points - projected).norm()) < float((points - authors).norm())


def test_mixed_projection_handles_ties_zero_moves_and_unit_dimensions() -> None:
    moves = torch.tensor(
        [[1.0, 1.0, 1.0], [0.0, 0.0, 0.0], [2.0, -2.0, 0.5]], dtype=torch.float64
    )
    radius = 0.5

    projected = project_ball(moves, torch.zeros_like(moves), radius, 2.0, math.inf)
    scalars = project_ball(
        torch.tensor([3.0, -4.0]), torch.zeros(2), 1.0, 2.0, math.inf
    )

    assert bool(torch.isfinite(projected).all()) and bool((projected[1] == 0).all())
    torch.testing.assert_close(
        wasserstein_distance(projected, torch.zeros_like(moves), 2.0, math.inf),
        torch.tensor(radius, dtype=torch.float64),
    )
    # A scalar example is its own l_inf and l_2 norm, so the (W_2, l_inf) and
    # (W_2, l_2) balls coincide.
    torch.testing.assert_close(
        scalars, project_ball(torch.tensor([3.0, -4.0]), torch.zeros(2), 1.0, 2.0, 2.0)
    )


@pytest.mark.parametrize(("order", "ground"), THREATS, ids=THREAT_IDS)
def test_a_zero_radius_returns_the_inputs(order: float, ground: float) -> None:
    inputs = _batch(17)

    projected = project_ball(inputs + _batch(18), inputs, 0.0, order, ground)

    torch.testing.assert_close(projected, inputs, atol=0, rtol=0)


@pytest.mark.parametrize(("order", "ground"), THREATS, ids=THREAT_IDS)
def test_project_ball_of_an_empty_batch_is_empty(order: float, ground: float) -> None:
    empty = torch.zeros(0, 3, 2)

    assert project_ball(empty, empty, 0.1, order, ground).shape == (0, 3, 2)


@pytest.mark.parametrize(("order", "ground"), THREATS, ids=THREAT_IDS)
def test_a_tensor_radius_equals_the_float(order: float, ground: float) -> None:
    inputs = _batch(19)
    points = inputs + _batch(20)

    torch.testing.assert_close(
        project_ball(points, inputs, torch.tensor(0.2), order, ground),
        project_ball(points, inputs, 0.2, order, ground),
    )


@pytest.mark.filterwarnings(r"ignore:torch\.searchsorted\(\):UserWarning")
@pytest.mark.parametrize(("order", "ground"), THREATS, ids=THREAT_IDS)
def test_vmap_over_radii_equals_separate_projections(
    order: float, ground: float
) -> None:
    inputs = _batch(21)
    points = inputs + _batch(22)
    radii = torch.tensor([0.0, 0.1, 0.5, 30.0], dtype=torch.float64)

    mapped = torch.func.vmap(
        lambda radius: project_ball(points, inputs, radius, order, ground)
    )(radii)

    for index, radius in enumerate(radii.tolist()):
        torch.testing.assert_close(
            mapped[index],
            project_ball(points, inputs, radius, order, ground),
            rtol=0.0,
            atol=0.0,
        )


@pytest.mark.parametrize(("order", "ground"), THREATS, ids=THREAT_IDS)
def test_torch_func_grad_matches_autograd(order: float, ground: float) -> None:
    inputs = _batch(23)
    points = inputs + _batch(24)

    def objective(moved: torch.Tensor) -> torch.Tensor:
        return project_ball(moved, inputs, 0.3, order, ground).square().sum()

    functional = torch.func.grad(objective)(points)
    variable = points.clone().requires_grad_()
    (eager,) = torch.autograd.grad(objective(variable), variable)

    torch.testing.assert_close(functional, eager)


@pytest.mark.parametrize(("order", "ground"), THREATS, ids=THREAT_IDS)
def test_one_projected_step_is_exact_for_a_linear_loss(
    order: float, ground: float
) -> None:
    # For a linear loss the first-order expansion is exact, so the step of
    # length delta along the steepest ascent move reaches the worst case
    # V(delta) = V(0) + delta * Upsilon and needs no projection.
    slopes, inputs = _batch(25), _batch(26)
    radius = 0.7

    def loss(points: torch.Tensor) -> torch.Tensor:
        return (slopes * points).flatten(1).sum(1)

    step = inputs + radius * steepest_ascent(slopes, order, ground)
    projected = project_ball(step, inputs, radius, order, ground)

    torch.testing.assert_close(projected, step)
    torch.testing.assert_close(
        loss(projected).mean(),
        loss(inputs).mean() + radius * first_order_sensitivity(slopes, order, ground),
    )


@pytest.mark.parametrize(("order", "ground"), THREATS, ids=THREAT_IDS)
def test_dtypes_are_preserved(order: float, ground: float, dtype: torch.dtype) -> None:
    inputs, gradient = _batch(27, dtype=dtype), _batch(28, dtype=dtype)

    direction = steepest_ascent(gradient, order, ground)
    projected = project_ball(inputs + direction, inputs, 0.1, order, ground)

    assert direction.dtype == projected.dtype == dtype
    assert first_order_sensitivity(gradient, order, ground).dtype == dtype
    assert wasserstein_distance(projected, inputs, order, ground).dtype == dtype
    assert transport_cost(projected, inputs, ground).dtype == dtype
    assert transport_cost(projected, inputs.double(), ground).dtype == torch.float64


@pytest.mark.parametrize(("order", "ground"), THREATS, ids=THREAT_IDS)
def test_half_precision_is_computed_in_float32(
    order: float, ground: float, half_dtype: torch.dtype
) -> None:
    inputs = _batch(29, dtype=torch.float32).to(half_dtype)
    points = inputs + _batch(30, dtype=torch.float32).to(half_dtype)
    gradient = 300.0 * _batch(31, dtype=torch.float32).to(half_dtype)

    projected = project_ball(points, inputs, 0.2, order, ground)
    sensitivity = first_order_sensitivity(gradient, order, ground)

    assert projected.dtype == sensitivity.dtype == half_dtype
    torch.testing.assert_close(
        projected,
        project_ball(points.float(), inputs.float(), 0.2, order, ground).to(half_dtype),
    )
    torch.testing.assert_close(
        sensitivity,
        first_order_sensitivity(gradient.float(), order, ground).to(half_dtype),
    )
    torch.testing.assert_close(
        steepest_ascent(gradient, order, ground),
        steepest_ascent(gradient.float(), order, ground).to(half_dtype),
    )


def test_ball_functions_issue_no_host_synchronization(
    host_sync_counter: Callable[[], Any],
) -> None:
    inputs, gradient = _batch(32, dtype=torch.float32), _batch(33, dtype=torch.float32)
    radius = torch.tensor(0.1)

    with host_sync_counter() as syncs:
        for order, ground in THREATS:
            direction = steepest_ascent(gradient, order, ground)
            projected = project_ball(inputs + direction, inputs, radius, order, ground)
            project_ball(inputs + direction, inputs, 0.1, order, ground)
            first_order_sensitivity(gradient, order, ground)
            wasserstein_distance(projected, inputs, order, ground)
            transport_cost(projected, inputs, ground)

    assert len(syncs) == 0


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(("order", "ground"), THREATS, ids=THREAT_IDS)
def test_ball_functions_run_on_the_device_of_the_inputs(
    device: str, order: float, ground: float
) -> None:
    inputs, gradient = _batch(34), _batch(35)
    step = inputs + steepest_ascent(gradient, order, ground)
    reference = project_ball(step, inputs, 0.1, order, ground)

    direction = steepest_ascent(gradient.to(device), order, ground)
    projected = project_ball(
        inputs.to(device) + direction, inputs.to(device), 0.1, order, ground
    )

    assert direction.device.type == projected.device.type == device
    torch.testing.assert_close(projected.cpu(), reference)
    torch.testing.assert_close(
        first_order_sensitivity(gradient.to(device), order, ground).cpu(),
        first_order_sensitivity(gradient, order, ground),
    )


@pytest.mark.parametrize("exponent", [1.0, 3.0, 0.5, math.nan])
def test_ball_functions_reject_unsupported_exponents(exponent: float) -> None:
    batch = _batch(36)

    calls: tuple[Callable[[], torch.Tensor], ...] = (
        lambda: transport_cost(batch, batch, exponent),
        lambda: wasserstein_distance(batch, batch, exponent, 2.0),
        lambda: wasserstein_distance(batch, batch, 2.0, exponent),
        lambda: first_order_sensitivity(batch, exponent, 2.0),
        lambda: first_order_sensitivity(batch, 2.0, exponent),
        lambda: steepest_ascent(batch, exponent, 2.0),
        lambda: steepest_ascent(batch, 2.0, exponent),
        lambda: project_ball(batch, batch, 0.1, exponent, 2.0),
        lambda: project_ball(batch, batch, 0.1, 2.0, exponent),
    )
    for call in calls:
        with pytest.raises(ValueError, match=r"must be 2 or math\.inf"):
            call()


def test_ball_functions_reject_invalid_shapes() -> None:
    scalar = torch.tensor(1.0)

    cases: tuple[tuple[Callable[[], torch.Tensor], str], ...] = (
        (lambda: transport_cost(torch.zeros(2, 3), torch.zeros(3, 2), 2.0), "same"),
        (lambda: transport_cost(scalar, scalar, 2.0), "scalar"),
        (lambda: wasserstein_distance(scalar, scalar, 2.0, 2.0), "scalar"),
        (lambda: first_order_sensitivity(scalar, 2.0, 2.0), "scalar"),
        (lambda: steepest_ascent(scalar, 2.0, 2.0), "scalar"),
        (
            lambda: project_ball(torch.zeros(2, 3), torch.zeros(2), 0.1, 2.0, 2.0),
            "same",
        ),
    )
    for call, message in cases:
        with pytest.raises(ValueError, match=message):
            call()


def test_scalar_summaries_reject_an_empty_batch() -> None:
    empty = torch.zeros(0, 3)

    with pytest.raises(ValueError, match="at least one example"):
        wasserstein_distance(empty, empty, 2.0, 2.0)
    with pytest.raises(ValueError, match="at least one example"):
        first_order_sensitivity(empty, math.inf, 2.0)


@pytest.mark.parametrize(
    ("radius", "message"),
    [
        (-0.1, "nonnegative"),
        (math.nan, "nonnegative"),
        (torch.ones(1), r"shape \(\)"),
        (torch.ones(6), r"shape \(\)"),
    ],
)
def test_project_ball_rejects_invalid_radii(
    radius: float | torch.Tensor, message: str
) -> None:
    batch = _batch(37)

    with pytest.raises(ValueError, match=message):
        project_ball(batch, batch, radius, 2.0, 2.0)
