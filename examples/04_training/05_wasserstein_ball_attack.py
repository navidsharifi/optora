r"""Attack over a Wasserstein ball.

Evaluate a trained classifier against the distributional attack of Bai, He,
Jiang and Obloj (2023), in which an adversary may move the test inputs as
long as their empirical distribution stays in a $p$-Wasserstein ball of
radius $\delta$ with the ground norm $\ell_r$. The attack is projected
ascent along `steepest_ascent`, kept in the ball by `project_ball`, and
`first_order_sensitivity` gives the first-order estimate
$V(0) + \delta \Upsilon$ of the worst-case loss that it is compared with.
For $p = \infty$ every input has its own budget. For $p = 2$ the budget is
shared, so the attack spends it on the inputs with the largest gradients.
It reaches a higher loss than the pointwise attack of the same radius,
which the script checks, although in this run it lowers the accuracy less.

`steepest_ascent`, `project_ball` and `first_order_sensitivity` need Optora
0.5.0 or later. Before 0.5.0 is on PyPI, run this script on an install from
the repository (`pip install -e .`).
"""

import math
from collections.abc import Callable

import torch
from torch import nn

from optora.dro import (
    first_order_sensitivity,
    project_ball,
    steepest_ascent,
    wasserstein_distance,
)

torch.set_default_dtype(torch.float64)

generator = torch.Generator().manual_seed(0)
threats = {"W_inf, l_inf": (math.inf, math.inf), "W_inf, l_2": (math.inf, 2.0)}
threats |= {"W_2, l_inf": (2.0, math.inf), "W_2, l_2": (2.0, 2.0)}
num_features = 10


def draw(num_points: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw two Gaussian classes whose means differ along every feature."""
    labels = torch.randint(2, (num_points,), generator=generator)
    noise = torch.randn(num_points, num_features, generator=generator)
    return noise + 0.3 * (2 * labels[:, None] - 1), labels


def per_example_loss(labels: torch.Tensor) -> Callable[[torch.Tensor], torch.Tensor]:
    """Return the cross-entropy of `model` on each example, as a function of inputs."""
    return lambda inputs: nn.functional.cross_entropy(
        model(inputs), labels, reduction="none"
    )


def input_gradient(
    loss: Callable[[torch.Tensor], torch.Tensor], points: torch.Tensor
) -> torch.Tensor:
    """Return the gradient of the loss of each example with respect to its input."""
    variable = points.detach().requires_grad_(True)
    (gradient,) = torch.autograd.grad(loss(variable).sum(), variable)
    return gradient


def attack(
    loss: Callable[[torch.Tensor], torch.Tensor],
    inputs: torch.Tensor,
    radius: float,
    order: float,
    ground: float,
    num_steps: int = 20,
) -> torch.Tensor:
    """Run projected ascent over the ball, the W-PGD attack of Bai et al."""
    step_size = 2.5 * radius / num_steps
    points = inputs
    for _ in range(num_steps):
        direction = steepest_ascent(input_gradient(loss, points), order, ground)
        points = project_ball(
            points + step_size * direction, inputs, radius, order, ground
        )
    return points


features, labels = draw(2000)
test_features, test_labels = draw(1000)
torch.manual_seed(0)
model = nn.Sequential(nn.Linear(num_features, 16), nn.ELU(), nn.Linear(16, 2))
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
for _ in range(200):
    optimizer.zero_grad()
    per_example_loss(labels)(features).mean().backward()
    optimizer.step()

loss = per_example_loss(test_labels)
clean = loss(test_features).mean().detach()
gradient = input_gradient(loss, test_features)
print(f"clean loss {clean:.4f}")
print("threat        radius   first-order   attacked   accuracy")
worst: dict[tuple[float, float], float] = {}
for name, (order, ground) in threats.items():
    sensitivity = first_order_sensitivity(gradient, order, ground)
    for radius in (0.01, 0.3):
        points = attack(loss, test_features, radius, order, ground)
        attacked = loss(points).mean().detach()
        accuracy = (model(points).argmax(1) == test_labels).double().mean()
        estimate = clean + radius * sensitivity
        print(
            f"{name:<12}  {radius:6.2f}  {estimate:12.4f}  {attacked:9.4f}"
            f"  {accuracy:9.3f}"
        )
        cost = wasserstein_distance(points, test_features, order, ground)
        assert float(cost) <= radius * (1 + 1e-9)
        assert float(attacked) > float(clean)
        worst[order, ground] = float(attacked)
        if radius == 0.01:
            # The expansion V(delta) = V(0) + delta * Upsilon + o(delta) is
            # accurate for a small radius.
            gain = float(attacked - clean)
            assert abs(gain / float(radius * sensitivity) - 1) < 0.05

# The W_inf ball lies inside the W_2 ball of the same radius, so sharing the
# budget can only raise the worst-case loss.
for ground in (math.inf, 2.0):
    assert worst[2.0, ground] > worst[math.inf, ground]
