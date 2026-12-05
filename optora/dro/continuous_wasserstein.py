r"""Wasserstein adversaries over a continuous input space.

The sets in `optora.dro` move probability mass between the points of a
finite support. The adversaries of this module instead move every input to
another point of the input space, in a penalized form (Sinha et al. 2018)
and in a constrained form (Bai et al. 2023).

Sinha, Namkoong and Duchi (2018) let the adversary
move every input $z_0$ to any point $z$ of the input space, at the transport
cost $c(z, z_0) = \lVert z - z_0 \rVert_2^2$, and replace the Wasserstein
ball by a penalty on that cost. For a loss $\ell(\theta; z)$ and a penalty
$\gamma > 0$, the robust surrogate of their Eq. (2b) is

$$
\phi_\gamma(\theta; z_0)
= \sup_{z} \big\{ \ell(\theta; z) - \gamma \lVert z - z_0 \rVert_2^2 \big\},
$$

and by their Proposition 1 the worst case over the ball is the dual

$$
\sup_{P:\, W_c(P, P_0) \le \rho} \mathbb{E}_P[\ell(\theta; Z)]
= \inf_{\gamma \ge 0} \big\{ \gamma \rho
    + \mathbb{E}_{P_0}[\phi_\gamma(\theta; Z)] \big\}.
$$

Training at a fixed $\gamma$ minimizes $\mathbb{E}_{P_0}[\phi_\gamma]$, the
Lagrangian relaxation of the constrained problem. If $z \mapsto
\ell(\theta; z)$ has $L$-Lipschitz gradients, the inner objective is
$(2\gamma - L)$-strongly concave for $\gamma > L / 2$, so it has a unique
maximizer $T_\gamma(\theta; z_0)$, the transport map of their Eq. (9), and
gradient ascent converges to it. By Danskin's theorem (their Lemma 1), the
gradient of the surrogate is
$\nabla_\theta \phi_\gamma(\theta; z_0) = \nabla_\theta \ell(\theta;
T_\gamma(\theta; z_0))$, so a training step evaluates the loss at the
transported inputs and descends it, with the map held constant.

`transport_map` approximates $T_\gamma$ for a batch of examples, and
`squared_distance` returns the transport cost of each example. Their means
over a sample give the certificate of Sinha et al. The coupling of $Z$ with
$T_\gamma(\theta; Z)$ costs
$\hat\rho_n = \mathbb{E}_{\hat P_n} \lVert T_\gamma(\theta; Z) - Z
\rVert_2^2$ (their Eq. 14), so the distribution of $T_\gamma(\theta; Z)$
lies in the empirical ball of that radius. The dual bound at the same
$\gamma$, $\gamma \hat\rho_n + \mathbb{E}_{\hat P_n}[\phi_\gamma(\theta;
Z)]$, equals its expected loss, so the worst case over that ball is
exactly $\mathbb{E}_{\hat P_n}[\ell(\theta; T_\gamma(\theta; Z))]$. The
map that `transport_map` returns is approximate. Its points still form a
distribution in the ball of radius $\hat\rho_n$, so their mean loss is a
lower bound on the worst case over that ball, and the gap is the error of
the ascent. In the same way, the value of the inner objective at any point
is a lower bound on $\phi_\gamma$.

Bai, He, Jiang and Obloj (2023) keep the constraint. The adversary moves
each input $x_i$ of the empirical distribution
$\hat P = \frac1n \sum_i \delta_{x_i}$ by $d_i$, and the coupling that pairs
$x_i$ with $x_i + d_i$ bounds the $p$-Wasserstein distance with the ground
norm $\lVert \cdot \rVert_r$ by

$$
\mathcal W_p \le \Big( \frac1n \sum_{i=1}^n \lVert d_i \rVert_r^p \Big)^{1/p},
\qquad
\mathcal W_\infty \le \max_i \lVert d_i \rVert_r .
$$

For $p = \infty$ every example has its own budget, the pointwise threat
model of adversarial training, while for $p < \infty$ the budget is shared
by the whole sample. With $q$ and $s$ the conjugate exponents of $p$ and
$r$, their Theorem 4.1, which builds on Bartl, Drapeau, Obloj and Wiesel
(2021), gives the worst-case loss over the ball of radius $\delta$ as

$$
V(\delta) = V(0) + \delta\, \Upsilon + o(\delta),
\qquad
\Upsilon = \Big( \frac1n \sum_{i=1}^n
    \lVert \nabla_x \ell(\theta; x_i) \rVert_s^q \Big)^{1/q}.
$$

`first_order_sensitivity` returns $\Upsilon$, `steepest_ascent` the move of
unit cost that attains it, and `project_ball` the Euclidean projection onto
the ball. Projected ascent along the direction, their W-PGD attack, is a
loop over these functions in user code. `transport_cost` and
`wasserstein_distance` return the cost of each move and of the coupling.
They support $p, r \in \{2, \infty\}$, the four threat models of the paper.

Added in Optora 0.5.0.
"""

import math
from collections.abc import Callable

import torch

from optora.core._transforms import transforms_active
from optora.core.precision import working_dtype
from optora.core.solver_base import require_gradient

_EXPONENTS = (2.0, math.inf)


def _check_exponent(name: str, value: float) -> None:
    """Reject a Wasserstein order or ground norm other than 2 and infinity.

    Args:
        name: Name of the argument, for the error message.
        value: The exponent.

    Raises:
        ValueError: If `value` is neither 2 nor `math.inf`.
    """
    if value not in _EXPONENTS:
        raise ValueError(f"{name} must be 2 or math.inf, got {value}.")


def _conjugate(exponent: float) -> float:
    r"""Return the conjugate exponent $e / (e - 1)$ of 2 or $\infty$."""
    return 1.0 if exponent == math.inf else 2.0


def _check_examples(name: str, tensor: torch.Tensor) -> None:
    """Reject a scalar tensor, which has no dimension of examples.

    Args:
        name: Name of the argument, for the error message.
        tensor: Tensor of shape `(n, ...)`.

    Raises:
        ValueError: If `tensor` is zero-dimensional.
    """
    if tensor.ndim == 0:
        raise ValueError(
            f"{name} must have shape (n, ...) with the examples along the first "
            "dimension, got a scalar tensor."
        )


def _check_pair(points: torch.Tensor, inputs: torch.Tensor) -> None:
    """Reject moved and original points of different or scalar shapes.

    Args:
        points: Moved points.
        inputs: Original points.

    Raises:
        ValueError: If the shapes differ or the points are zero-dimensional.
    """
    if points.shape != inputs.shape:
        raise ValueError(
            f"points of shape {tuple(points.shape)} and inputs of shape "
            f"{tuple(inputs.shape)} must have the same shape."
        )
    _check_examples("points", points)


def _check_nonempty(name: str, tensor: torch.Tensor) -> None:
    """Reject an empty batch, whose empirical distribution is undefined.

    Args:
        name: Name of the argument, for the error message.
        tensor: Tensor of shape `(n, ...)`.

    Raises:
        ValueError: If `n` is zero.
    """
    if tensor.shape[0] == 0:
        raise ValueError(f"{name} must hold at least one example, got none.")


def _flatten(tensor: torch.Tensor) -> torch.Tensor:
    """Return `tensor` as a matrix with one row per example."""
    return tensor.flatten(1) if tensor.ndim > 1 else tensor.unsqueeze(1)


def _per_example(values: torch.Tensor, ndim: int) -> torch.Tensor:
    """Reshape values of shape `(n,)` to broadcast against a tensor of `ndim`."""
    return values.reshape((values.shape[0],) + (1,) * (ndim - 1))


def _norms(tensor: torch.Tensor, exponent: float) -> torch.Tensor:
    """Return the `exponent`-norm of every example of `tensor`, of shape `(n,)`."""
    norms: torch.Tensor = torch.linalg.vector_norm(
        _flatten(tensor), ord=exponent, dim=1
    )
    return norms


def _power_mean(values: torch.Tensor, exponent: float) -> torch.Tensor:
    r"""Return $(\frac1n \sum_i v_i^e)^{1/e}$ for $e \in \{1, 2, \infty\}$."""
    if exponent == math.inf:
        return values.amax()
    if exponent == 1.0:
        return values.mean()
    return values.square().mean().sqrt()


def _shrink(norms: torch.Tensor, radius: torch.Tensor) -> torch.Tensor:
    r"""Return the factor $\min\{1, \delta / c\}$ that rescales a cost onto a ball.

    The division is guarded so that a zero cost, and the gradient through
    it, stay finite.

    Args:
        norms: Nonnegative costs $c$.
        radius: Radius $\delta \ge 0$ of shape `()`.

    Returns:
        Tensor of the shape of `norms`.
    """
    outside = norms > radius
    return torch.where(outside, radius / torch.where(outside, norms, 1.0), 1.0)


def squared_distance(points: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
    r"""Return the transport cost $\lVert z - z_0 \rVert_2^2$ of every example.

    Args:
        points: Transported points $z$ of shape `(n, ...)`, with the
            examples along the first dimension.
        inputs: Original points $z_0$, of the same shape as `points`.

    Returns:
        Tensor of shape `(n,)` holding the squared Euclidean distance of
        each example, summed over every dimension but the first. It is
        computed in `optora.core.working_dtype(points, inputs)` and returned
        in the promoted dtype of `points` and `inputs`.

    Raises:
        ValueError: If `points` and `inputs` differ in shape or are
            zero-dimensional.
    """
    _check_pair(points, inputs)
    dtype = working_dtype(points, inputs)
    squares = (points.to(dtype) - inputs.to(dtype)).square()
    if squares.ndim > 1:
        squares = squares.flatten(1).sum(1)
    return squares.to(torch.promote_types(points.dtype, inputs.dtype))


def transport_map(
    loss: Callable[[torch.Tensor], torch.Tensor],
    inputs: torch.Tensor,
    penalty: float | torch.Tensor,
    num_steps: int = 16,
) -> torch.Tensor:
    r"""Approximate the transport map $T_\gamma(\theta; z_0)$ by gradient ascent.

    The map maximizes $\ell(\theta; z) - \gamma \lVert z - z_0 \rVert_2^2$
    (Eq. 9 of Sinha et al. 2018). The ascent runs on the same objective
    divided by $2\gamma$,

    $$
    f(z) = \frac{\ell(\theta; z)}{2\gamma} - \frac{1}{2} \lVert z - z_0 \rVert_2^2,
    $$

    from $z_1 = z_0$, with the update
    $z_{t+1} = z_t + \nabla f(z_t) / \sqrt{t}$ for $t = 1, \dots, T$. This is
    the loop of the `wrm` function in the authors' code with
    `eps` $= 1 / (2\gamma)$, which takes a first step of size one and then
    `steps` $= T - 1$ steps of sizes $1 / \sqrt{2}, \dots, 1 / \sqrt{T}$.
    After the rescaling the penalty term is 1-strongly concave, and its
    gradient vanishes at $z_0$, so the first step moves by
    $\nabla_z \ell(\theta; z_0) / (2\gamma)$. That step is already the
    exact maximizer when the loss is linear in $z$. In general the ascent
    stops after $T$ steps whether or not it has reached the maximizer, and
    the decaying step makes it slow on examples where the inner objective
    is only weakly concave. Comparing the result with a run of more steps
    shows how far it is from convergence.

    All examples are solved together by differentiating the sum of their
    losses. The loss of each example must therefore depend only on its own
    point, which rules out batch normalization in training mode. The ascent
    leaves no gradient on the parameters of the model, runs under
    `torch.enable_grad()` so that it also works inside `torch.no_grad()`,
    and returns detached points, since the gradient of the surrogate with
    respect to $\theta$ is $\nabla_\theta \ell(\theta; T_\gamma(\theta;
    z_0))$ at the fixed map (Lemma 1 of Sinha et al.). A training step
    therefore calls `loss` once more on the returned points and descends
    that loss.

    The ascent has a fixed trip count and reads no value back to the host,
    so it can be captured in a CUDA graph. Inside a `torch.func` transform,
    where `torch.autograd.grad` is unsupported, the gradient is taken with
    `torch.func.grad` instead. For example, `torch.func.vmap` over a tensor
    of penalties solves one problem per penalty in a single call.

    Args:
        loss: Maps a batch of points of the shape and dtype of `inputs` to
            the loss of each example, a tensor of shape `(n,)`.
        inputs: Original points $z_0$ of shape `(n, ...)`, with the examples
            along the first dimension, in a floating-point dtype.
        penalty: The penalty $\gamma > 0$, either a float or a tensor of
            shape `()`, `(1,)` or `(n,)`, for example one value per example.
            The values of a tensor penalty are not checked, since the check
            would read them on the host. A value of `math.inf` leaves the
            inputs unchanged.
        num_steps: Number of ascent steps $T$, at least one.

    Returns:
        The transported points, detached and of the shape and dtype of
        `inputs`. The ascent runs in `optora.core.working_dtype(inputs)`, so
        half-precision inputs are transported in float32, passed to `loss`
        rounded to their own dtype, and rounded once at the end.

    Raises:
        ValueError: If `num_steps` is less than one, `penalty` is a float
            that is not positive, a tensor `penalty` has the wrong shape,
            `inputs` is zero-dimensional or not floating point, `loss`
            does not return one value per example, or the loss does not
            depend on the points through autograd.
    """
    if num_steps < 1:
        raise ValueError(f"num_steps must be at least one, got {num_steps}.")
    if inputs.ndim == 0:
        raise ValueError(
            "inputs must have shape (n, ...) with the examples along the first "
            "dimension, got a scalar tensor."
        )
    if not inputs.is_floating_point():
        raise ValueError(f"inputs must be floating point, got {inputs.dtype}.")
    dtype = working_dtype(inputs)
    origin = inputs.detach().to(dtype)
    scale = _half_inverse_penalty(penalty, origin)
    num_examples = inputs.shape[0]

    def total_loss(points: torch.Tensor) -> torch.Tensor:
        values = loss(points.to(inputs.dtype))
        if values.shape != (num_examples,):
            raise ValueError(
                f"loss must return one value per example, of shape "
                f"({num_examples},), got {tuple(values.shape)}."
            )
        return values.sum()

    functional = transforms_active()
    points = origin
    with torch.enable_grad():
        for step in range(1, num_steps + 1):
            gradient = _gradient(total_loss, points, functional)
            ascent = scale * gradient - (points - origin)
            points = points + ascent / math.sqrt(step)
    return points.detach().to(inputs.dtype)


def _half_inverse_penalty(
    penalty: float | torch.Tensor, origin: torch.Tensor
) -> float | torch.Tensor:
    r"""Return $1 / (2\gamma)$, shaped to broadcast against `origin`.

    Args:
        penalty: The penalty $\gamma$, a float or a tensor of shape `()`,
            `(1,)` or `(n,)`.
        origin: Detached original points of shape `(n, ...)`, whose device
            and dtype a tensor penalty is moved to.

    Returns:
        A float for a float penalty, otherwise a detached tensor of shape
        `()` or `(n, 1, ..., 1)` with one trailing singleton per dimension
        of an example.

    Raises:
        ValueError: If a float `penalty` is not positive, or a tensor
            `penalty` is not of shape `()`, `(1,)` or `(n,)`.
    """
    if not isinstance(penalty, torch.Tensor):
        if not penalty > 0:
            raise ValueError(f"penalty must be positive, got {penalty}.")
        return 0.5 / penalty
    if penalty.ndim > 1 or (
        penalty.ndim == 1 and penalty.shape[0] not in (1, origin.shape[0])
    ):
        raise ValueError(
            f"penalty must have shape (), (1,) or ({origin.shape[0]},), got "
            f"{tuple(penalty.shape)}."
        )
    scale = 0.5 / penalty.detach().to(device=origin.device, dtype=origin.dtype)
    if scale.ndim == 0:
        return scale
    return scale.reshape((-1,) + (1,) * (origin.ndim - 1))


def _gradient(
    objective: Callable[[torch.Tensor], torch.Tensor],
    points: torch.Tensor,
    functional: bool,
) -> torch.Tensor:
    """Return the gradient of a scalar objective at detached points.

    Args:
        objective: Scalar-valued function of the points.
        points: Points the gradient is taken at, left unchanged.
        functional: Whether to differentiate with `torch.func.grad`, as a
            `torch.func` transform of the caller requires.

    Returns:
        The gradient of `objective` with respect to `points`.

    Raises:
        ValueError: If `functional` is unset and `objective` does not depend
            on the points through autograd.
    """
    if functional:
        gradient: torch.Tensor = torch.func.grad(objective)(points)
        return gradient
    variable = points.detach().requires_grad_(True)
    (raw_gradient,) = torch.autograd.grad(
        objective(variable), variable, allow_unused=True
    )
    return require_gradient(raw_gradient, "the points")


def transport_cost(
    points: torch.Tensor, inputs: torch.Tensor, ground: float
) -> torch.Tensor:
    r"""Return the cost $\lVert x_i' - x_i \rVert_r$ of moving every example.

    Args:
        points: Moved points $x_i'$ of shape `(n, ...)`, with the examples
            along the first dimension.
        inputs: Original points $x_i$, of the same shape as `points`.
        ground: Ground norm $r$, 2 or `math.inf`.

    Returns:
        Tensor of shape `(n,)` holding the norm of each move over every
        dimension but the first. It is computed in
        `optora.core.working_dtype(points, inputs)` and returned in the
        promoted dtype of `points` and `inputs`.

    Raises:
        ValueError: If `ground` is not supported, or `points` and `inputs`
            differ in shape or are zero-dimensional.
    """
    _check_exponent("ground", ground)
    _check_pair(points, inputs)
    dtype = working_dtype(points, inputs)
    costs = _norms(points.to(dtype) - inputs.to(dtype), ground)
    return costs.to(torch.promote_types(points.dtype, inputs.dtype))


def wasserstein_distance(
    points: torch.Tensor, inputs: torch.Tensor, order: float, ground: float
) -> torch.Tensor:
    r"""Return the cost of the coupling that pairs each example with its move.

    The cost is $(\frac1n \sum_i \lVert x_i' - x_i \rVert_r^p)^{1/p}$ for
    $p = 2$ and $\max_i \lVert x_i' - x_i \rVert_r$ for $p = \infty$. It
    bounds the $p$-Wasserstein distance between the empirical distributions
    of `inputs` and `points` from above, and equals it when this coupling is
    optimal, for example when every move is short compared with the
    distances between the inputs. A cost of at most $\delta$ therefore puts
    the moved distribution in the ball of radius $\delta$.

    Args:
        points: Moved points $x_i'$ of shape `(n, ...)`, with the examples
            along the first dimension.
        inputs: Original points $x_i$, of the same shape as `points`.
        order: Wasserstein order $p$, 2 or `math.inf`.
        ground: Ground norm $r$, 2 or `math.inf`.

    Returns:
        Scalar tensor in the promoted dtype of `points` and `inputs`,
        computed in `optora.core.working_dtype(points, inputs)`.

    Raises:
        ValueError: If an exponent is not supported, `points` and `inputs`
            differ in shape or are zero-dimensional, or the batch is empty.
    """
    _check_exponent("order", order)
    _check_exponent("ground", ground)
    _check_pair(points, inputs)
    _check_nonempty("points", points)
    dtype = working_dtype(points, inputs)
    cost = _power_mean(_norms(points.to(dtype) - inputs.to(dtype), ground), order)
    return cost.to(torch.promote_types(points.dtype, inputs.dtype))


def first_order_sensitivity(
    gradient: torch.Tensor, order: float, ground: float
) -> torch.Tensor:
    r"""Return the first-order sensitivity $\Upsilon$ of the worst-case loss.

    With $q$ and $s$ the conjugate exponents of the order $p$ and the
    ground norm $r$,

    $$
    \Upsilon = \Big( \frac1n \sum_{i=1}^n \lVert g_i \rVert_s^q \Big)^{1/q},
    \qquad g_i = \nabla_x \ell(\theta; x_i),
    $$

    which is the derivative at $\delta = 0$ of the worst-case loss over the
    ball of radius $\delta$ (Theorem 4.1 of Bai et al. 2023). Hence
    $V(0) + \delta \Upsilon$ is the first-order estimate of the worst case.
    For $p = \infty$ it is the mean dual norm of the gradients, and for
    $p = 2$ their root mean square.

    Args:
        gradient: Gradient $g_i$ of the loss of each example with respect
            to its input, of shape `(n, ...)`.
        order: Wasserstein order $p$, 2 or `math.inf`.
        ground: Ground norm $r$, 2 or `math.inf`.

    Returns:
        Scalar tensor in the dtype of `gradient`, computed in
        `optora.core.working_dtype(gradient)`.

    Raises:
        ValueError: If an exponent is not supported, or `gradient` is
            zero-dimensional or holds no example.
    """
    _check_exponent("order", order)
    _check_exponent("ground", ground)
    _check_examples("gradient", gradient)
    _check_nonempty("gradient", gradient)
    norms = _norms(gradient.to(working_dtype(gradient)), _conjugate(ground))
    return _power_mean(norms, _conjugate(order)).to(gradient.dtype)


def steepest_ascent(
    gradient: torch.Tensor, order: float, ground: float
) -> torch.Tensor:
    r"""Return the move of unit cost along which the loss rises fastest.

    It maximizes the rate $\frac1n \sum_i \langle g_i, u_i \rangle$ over
    the moves $u$ of unit cost in `wasserstein_distance`, and attains the
    rate $\Upsilon$ of `first_order_sensitivity` by Hoelder's inequality.
    With $q$ and $s$ the conjugate exponents of $p$ and $r$, it is the
    direction of Eq. (11) of Bai et al. (2023),

    $$
    u_i \propto \operatorname{sign}(g_i) \odot \lvert g_i \rvert^{s - 1}
        \lVert g_i \rVert_s^{q - s},
    $$

    with the powers taken entrywise. For $p = \infty$ every example takes a
    unit step of its own, $\operatorname{sign}(g_i)$ for $r = \infty$ and
    $g_i / \lVert g_i \rVert_2$ for $r = 2$. For $p = 2$ the field is
    divided by its cost, so the examples with the largest gradients take
    the largest share of one budget. An example with a zero gradient does
    not move, and a batch of zero gradients gives a zero field.

    Args:
        gradient: Gradient $g_i$ of the loss of each example with respect
            to its input, of shape `(n, ...)`.
        order: Wasserstein order $p$, 2 or `math.inf`.
        ground: Ground norm $r$, 2 or `math.inf`.

    Returns:
        Tensor of the shape and dtype of `gradient`, computed in
        `optora.core.working_dtype(gradient)`.

    Raises:
        ValueError: If an exponent is not supported or `gradient` is
            zero-dimensional.
    """
    _check_exponent("order", order)
    _check_exponent("ground", ground)
    _check_examples("gradient", gradient)
    field = gradient.to(working_dtype(gradient))
    dual_order, dual_ground = _conjugate(order), _conjugate(ground)
    norms = _norms(field, dual_ground)
    scale = torch.where(norms > 0, norms, 1.0).pow(dual_order - dual_ground)
    if ground == math.inf:
        field = field.sign()
    direction = field * _per_example(scale, field.ndim)
    if order == 2.0:
        cost = _power_mean(_norms(direction, ground), order)
        direction = direction / torch.where(cost > 0, cost, 1.0)
    return direction.to(gradient.dtype)


def project_ball(
    points: torch.Tensor,
    inputs: torch.Tensor,
    radius: float | torch.Tensor,
    order: float,
    ground: float,
) -> torch.Tensor:
    r"""Return the Euclidean projection of moved points onto the Wasserstein ball.

    The ball holds the points whose moves $d_i = x_i' - x_i$ have a cost of
    at most $\delta$ in `wasserstein_distance`, and the projection is the
    nearest such points in the Euclidean norm over the whole batch. For
    $p = \infty$ every move is projected onto its own ball
    $\{\lVert d \rVert_r \le \delta\}$, by clipping each entry to
    $[-\delta, \delta]$ for $r = \infty$ and by the factor
    $\min\{1, \delta / \lVert d_i \rVert_2\}$ for $r = 2$. For
    $(p, r) = (2, 2)$ the ball is a Euclidean ball of radius
    $\sqrt{n}\,\delta$ in the space of all moves, so every move is scaled
    by $\min\{1, \delta / C\}$ with $C$ the cost of the coupling.

    For $(p, r) = (2, \infty)$ the projection solves

    $$
    \min_{y} \sum_{i=1}^n \lVert y_i - d_i \rVert_2^2
    \quad \text{s.t.} \quad
    \frac1n \sum_{i=1}^n \lVert y_i \rVert_\infty^2 \le \delta^2 .
    $$

    Each $y_i$ clips $d_i$ to $[-t_i, t_i]$, and by the KKT conditions the
    bound $t_i$ solves $\sum_j (\lvert d_{ij} \rvert - t_i)_+ = \lambda t_i$
    for one multiplier $\lambda \ge 0$. One sort of $\lvert d_i \rvert$ and
    its cumulative sums give $t_i(\lambda)$ in closed form, as in the
    projection onto the simplex. The mean of $t_i(\lambda)^2$ decreases in
    $\lambda$, so $\lambda$ is found by bisection on
    $\log(1 + \lambda)$, with a trip count fixed by the working dtype and
    the upper end kept, which keeps the result in the ball. The bounds
    $t_i$ are computed without autograd, so a gradient through this case
    treats them as constants. The authors' code instead clips every move to
    $\kappa \lVert d_i \rVert_\infty$ with one factor
    $\kappa = \min\{1, \delta / C\}$, which reaches the boundary of the
    ball but is not the projection.

    Every case has a fixed trip count and reads nothing back to the host.
    Under `torch.func.vmap` over the radius, the case $(p, r) = (2, \infty)$
    makes PyTorch warn once that a `torch.searchsorted` input is
    non-contiguous. The batching rule of `searchsorted` moves the radius
    batch behind the examples, which copies one value per example and radius
    at each bisection step. The result equals a loop over the radii.

    Args:
        points: Moved points $x_i'$ of shape `(n, ...)`, with the examples
            along the first dimension.
        inputs: Original points $x_i$, of the same shape as `points`.
        radius: Radius $\delta \ge 0$, a float or a tensor of shape `()`.
            The value of a tensor radius is not checked, since the check
            would read it on the host.
        order: Wasserstein order $p$, 2 or `math.inf`.
        ground: Ground norm $r$, 2 or `math.inf`.

    Returns:
        The projected points, of the shape of `points` and in the promoted
        dtype of `points` and `inputs`, computed in
        `optora.core.working_dtype(points, inputs)`.

    Raises:
        ValueError: If an exponent is not supported, `points` and `inputs`
            differ in shape or are zero-dimensional, a float `radius` is
            negative or NaN, or a tensor `radius` is not of shape `()`.
    """
    _check_exponent("order", order)
    _check_exponent("ground", ground)
    _check_pair(points, inputs)
    if isinstance(radius, torch.Tensor):
        if radius.ndim != 0:
            raise ValueError(f"radius must have shape (), got {tuple(radius.shape)}.")
    elif not radius >= 0:
        raise ValueError(f"radius must be nonnegative, got {radius}.")
    dtype = working_dtype(points, inputs)
    origin = inputs.to(dtype)
    moves = points.to(dtype) - origin
    bound = torch.as_tensor(radius, dtype=dtype, device=moves.device)
    if order == math.inf and ground == math.inf:
        projected = torch.minimum(torch.maximum(moves, -bound), bound)
    elif order == math.inf:
        projected = moves * _per_example(_shrink(_norms(moves, 2.0), bound), moves.ndim)
    elif ground == 2.0:
        projected = moves * _shrink(_power_mean(_norms(moves, 2.0), 2.0), bound)
    else:
        projected = _project_mixed_ball(moves, bound)
    return (origin + projected).to(torch.promote_types(points.dtype, inputs.dtype))


def _project_mixed_ball(moves: torch.Tensor, radius: torch.Tensor) -> torch.Tensor:
    r"""Project moves onto $\{\frac1n \sum_i \lVert y_i \rVert_\infty^2 \le \delta^2\}$.

    The bounds $t_i(\lambda) = S_{k_i} / (k_i + \lambda)$ come from the
    magnitudes $a_{i(1)} \ge a_{i(2)} \ge \dots$ of each move, sorted in
    decreasing order, and their cumulative sums $S_k$. The count
    $k_i = \#\{k : a_{i(k)} (k + \lambda) > S_k\}$ is the number of
    entries above $t_i$. Since $a_{i(k)} (k + \lambda) - S_k$ does not
    increase in $k$, the thresholds
    $\beta_{ik} = (S_k - k a_{i(k)}) / a_{i(k)}$ do not decrease, and
    $k_i = \#\{k : \beta_{ik} < \lambda\}$ is one binary search per
    example. They are computed once, with $\beta_{i1} = 0$ exactly, so that
    a multiplier below the machine precision still counts the largest
    entry, and made monotone by a running maximum against rounding. Each
    bisection step then costs $O(n \log D)$ for $D$ entries per example,
    after one sort of $O(n D \log D)$. The multiplier lies in
    $[0, \sqrt{\frac1n \sum_i \lVert d_i \rVert_1^2} / \delta]$, because
    $t_i(\lambda) \le \lVert d_i \rVert_1 / \lambda$. In every
    floating-point dtype $\log(1 + \lambda)$ is below $2^{10}$, so
    $m + 10$ bisection steps, with $m$ the bits of the significand, leave an
    interval of width $2^{-m}$. Because
    $\lvert \partial t_i / \partial \lambda \rvert = t_i / (k_i + \lambda)
    \le t_i / (1 + \lambda)$, each bound then has a relative error of
    about $2^{-m}$.

    Args:
        moves: Moves $d_i$ of shape `(n, ...)` in a floating-point dtype.
        radius: Radius $\delta \ge 0$ of shape `()`, in the dtype of `moves`.

    Returns:
        The projected moves, of the shape of `moves`.
    """
    flat = _flatten(moves)
    magnitudes, _ = flat.detach().abs().sort(dim=1, descending=True)
    partial = magnitudes.cumsum(dim=1)
    ranks = torch.arange(1, flat.shape[1] + 1, dtype=flat.dtype, device=flat.device)
    nonzero = magnitudes > 0
    thresholds = torch.where(
        nonzero,
        (partial - ranks * magnitudes) / torch.where(nonzero, magnitudes, 1.0),
        math.inf,
    ).cummax(dim=1)[0]

    def bounds(multiplier: torch.Tensor) -> torch.Tensor:
        values = multiplier.expand(flat.shape[0], 1).contiguous()
        counts = torch.searchsorted(thresholds, values)
        sums = partial.gather(1, (counts - 1).clamp_min(0)).squeeze(1)
        counts = counts.squeeze(1)
        return torch.where(counts > 0, sums / (counts + multiplier), 0.0)

    peaks = magnitudes[:, 0]
    positive = radius > 0
    safe_radius = torch.where(positive, radius, 1.0)
    lower = torch.zeros((), dtype=flat.dtype, device=flat.device)
    upper = torch.log1p(_power_mean(partial[:, -1], 2.0) / safe_radius)
    significand_bits = round(-math.log2(torch.finfo(flat.dtype).eps))
    for _ in range(significand_bits + 10):
        middle = 0.5 * (lower + upper)
        inside = _power_mean(bounds(torch.expm1(middle)), 2.0) <= radius
        lower = torch.where(inside, lower, middle)
        upper = torch.where(inside, middle, upper)
    inactive = _power_mean(peaks, 2.0) <= radius
    limits = torch.where(inactive, peaks, bounds(torch.expm1(upper)))
    limits = _per_example(torch.where(positive, limits, 0.0), 2)
    return torch.minimum(torch.maximum(flat, -limits), limits).reshape(moves.shape)
