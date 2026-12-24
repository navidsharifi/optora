# Paper reproductions

The other pages of this tab check Optora against closed forms. The
[optora-reproductions](https://github.com/navidsharifi/optora-reproductions)
repository checks it against published experiments. Each reproduction
installs the released `optora` package from PyPI, calls the public API
only, and reruns an experiment from a paper on distributionally robust
optimization.

[:simple-googlecolab: Open the notebook in Colab](https://colab.research.google.com/github/navidsharifi/optora-reproductions/blob/main/notebooks/reproductions.ipynb){ .md-button .md-button--primary }
[:fontawesome-brands-github: Notebook on GitHub](https://github.com/navidsharifi/optora-reproductions/blob/main/notebooks/reproductions.ipynb){ .md-button }

One notebook holds every reproduction. It opens with the recorded results
of all papers, which are visible without running anything, and a setup
cell that clones and installs the repository on Colab. Each paper then has
its report, its recorded results, and cells that rerun its smoke and full
configurations.

## How a claim is checked

Each paper is reduced to a few numbered claims. For every claim, the
location in the paper, the metric, the value the paper reports and a
tolerance are committed before the full run. A claim counts as reproduced
when the mean over seeds lies within that tolerance. When the problem
has a convex reformulation, the reproduction also solves it with a
reference solver that shares no code with Optora, either HiGHS or
Clarabel. When a result disagrees with the paper,
the report traces the cause, and a cause that lies in the library becomes
an issue on the Optora tracker.

## Papers

| Paper | Experiment | Optora component | Claims within tolerance |
| --- | --- | --- | --- |
| [Bai, He, Jiang and Obłój (2023)](https://github.com/navidsharifi/optora-reproductions/blob/main/papers/bai2023_wasserstein_robustness/README.md)[^bai] | CIFAR-10 attacks and bounds of Section 6 | [`steepest_ascent`, `project_ball`, `first_order_sensitivity`](../api/dro/continuous_wasserstein.md), prototyped in the reproductions repository first ([#130](https://github.com/navidsharifi/optora/issues/130)) | 7 of 7 |
| [Duchi and Namkoong (2019)](https://github.com/navidsharifi/optora-reproductions/blob/main/papers/duchi2019_variance_regularization/README.md)[^duchi] | Simulation of Section 5.2 | [`ChiSquareAmbiguitySet`](../api/dro/phi_dro.md) | 2 of 3 |
| [Hashimoto, Srivastava, Namkoong and Liang (2018)](https://github.com/navidsharifi/optora-reproductions/blob/main/papers/hashimoto2018_fairness_without_demographics/README.md)[^hashimoto] | Repeated loss minimization of Section 5.1 and the median estimate of Section 4.2 | [`ChiSquareAmbiguitySet`](../api/dro/phi_dro.md) | 1 of 4 |
| [Ho, Petrik and Wiesemann (2018)](https://github.com/navidsharifi/optora-reproductions/blob/main/papers/ho2018_fast_bellman_updates/README.md)[^ho] | Robust Bellman update of Section 5 under an $L_1$ ambiguity set | [`TotalVariationAmbiguitySet`](../api/dro/phi_dro.md) | 1 of 2 |
| [Levy, Carmon, Duchi and Sidford (2020)](https://github.com/navidsharifi/optora-reproductions/blob/main/papers/levy2020_large_scale_dro/README.md)[^levy] | Digits experiment of Section 7 | [`CVaRAmbiguitySet`](../api/dro/phi_dro.md), [`ChiSquareAmbiguitySet`](../api/dro/phi_dro.md), [`PenalizedChiSquareDRO`](../api/dro/phi_dro.md) | 3 of 4 |
| [Mohajerin Esfahani and Kuhn (2018)](https://github.com/navidsharifi/optora-reproductions/blob/main/papers/mohajerin2018_wasserstein_dro/README.md)[^mohajerin] | Mean-risk portfolio of Section 7.2 | [`WassersteinAmbiguitySet`](../api/dro/wasserstein_dro.md) | 3 of 3 |
| [Sagawa, Koh, Hashimoto and Liang (2020)](https://github.com/navidsharifi/optora-reproductions/blob/main/papers/sagawa2020_group_dro/README.md)[^sagawa] | Waterbirds experiment of Section 3 | [`OnlineGroupDRO`](../api/dro/group_dro.md), [`group_losses`](../api/dro/group_dro.md) | 5 of 5 |
| [Sinha, Namkoong and Duchi (2018)](https://github.com/navidsharifi/optora-reproductions/blob/main/papers/sinha2018_certifiable_robustness/README.md)[^sinha] | Synthetic data and MNIST of Section 4 | [`transport_map`](../api/dro/continuous_wasserstein.md), prototyped in the reproductions repository first ([#122](https://github.com/navidsharifi/optora/issues/122)) | 6 of 6 |
| [Staib and Jegelka (2019)](https://github.com/navidsharifi/optora-reproductions/blob/main/papers/staib2019_kernel_dro/README.md)[^staib] | Kernel ridge regression of Section 6 and the worst case of Section 5 | [`MMDAmbiguitySet`](../api/dro/mmd_dro.md) | 2 of 4 |

Each link opens the full report, with the setup, every deviation from the
paper and the findings. The numbers below are taken from those reports as
of 24 December 2026, after the rerun with `v0.5.1`. The
[results table](https://github.com/navidsharifi/optora-reproductions#results)
of the repository is generated from the result records and stays the
reference for every value. The figures below are those of the reports.
The repository draws them from the same records and this page loads them
from its `main` branch.

### Wasserstein distributional robustness of neural networks

Bai, He, Jiang and Obłój replace the pointwise threat model of adversarial
attacks by a $p$-Wasserstein ball of radius $\delta$ around the test
distribution $P$, with the ground cost $\lVert x - x' \rVert_r$ on the
images and the labels held fixed. For $p = \infty$ every image moves
within its own $\ell_r$ ball, and for $p = 2$ the adversary may move some
images far and leave others in place. With $q$ and $s$ the conjugates of
$p$ and $r$, their Theorem 4.1 gives the first-order expansion of the
worst-case loss,

$$
V(\delta) = \sup_{Q \,:\, \mathcal{W}_p(Q, P) \le \delta} \mathbb{E}_Q[J]
= V(0) + \delta\, \Upsilon + o(\delta), \qquad
\Upsilon = \big( \mathbb{E}_P \lVert \nabla_x J \rVert_s^q \big)^{1/q}.
$$

Iterating the first-order optimal move with a projection back onto the
ball gives the attack W-PGD, and the same expansion gives bounds on the
ratio of adversarial to clean accuracy that cost about one gradient pass.
Optora `v0.4.0` had no constrained Wasserstein adversary over a
continuous input space, so the reproduction ran the ascent direction,
the projection and $\Upsilon$ from a prototype in its own repository.

All seven claims reproduce on nine RobustBench networks for CIFAR-10. At
$\delta = 4/255$ the distributional attack $(W_2, \ell_\infty)$ costs
9.02 accuracy points more than the pointwise PGD-50 attack (9.20 in the
paper), and at 8/255 it leaves an accuracy of 43.38% (42.77%). The bounds
bracket the accuracy ratio for every network at 2/255 and 4/255 and
compute about 35 times faster than PGD-50, against about 50 times in the
paper. Most of that difference comes from our PGD-50, which records each
iterate in the pass that differentiates it instead of a separate
evaluation pass. Every clean accuracy matches the paper to within one
image. The report also finds that the two appendix tables of $W_2$ bounds
agree with our run at half the radius they state, while the accuracy
tables agree at the stated radius. The prototype ran unchanged through
the whole run, and its interface is now part of Optora as
[`steepest_ascent`, `project_ball` and `first_order_sensitivity`](../api/dro/continuous_wasserstein.md)
([#130](https://github.com/navidsharifi/optora/issues/130)). For
$(W_2, \ell_\infty)$ the library computes the Euclidean projection onto the
ball, while the authors' code, and so the prototype, shrinks every move
by one common factor. The functions ship in `v0.5.0`, and the
reproduction now imports them. It keeps the authors' own map for
$(W_2, \ell_\infty)$ and $(W_\infty, \ell_2)$, so that the attack stays the
one behind the paper's tables. Run back to back on one network, the four
pointwise $\ell_2$ attacks with the library direction and with the
prototype's moved the accuracy by at most two of the 10,000 images, as
much as two runs of the same code differ on that GPU. A full rerun with
`v0.5.1` keeps all seven claims in tolerance. The accuracies and bounds
differ from the prototype run only by that run-to-run variation. The mean
speedup of the bounds is about 33 in the rerun, because two networks were
timed while the machine was slower, and it stays at about 35 over the
other seven.

<figure class="figure" markdown="span">
  ![Accuracy of the nine networks under the distributional attack against their accuracy under the pointwise attack at 2/255 and 4/255, ours and the paper's](https://raw.githubusercontent.com/navidsharifi/optora-reproductions/main/papers/bai2023_wasserstein_robustness/figures/accuracy_drop-light.svg#only-light){ loading=lazy }
  ![Accuracy of the nine networks under the distributional attack against their accuracy under the pointwise attack at 2/255 and 4/255, ours and the paper's](https://raw.githubusercontent.com/navidsharifi/optora-reproductions/main/papers/bai2023_wasserstein_robustness/figures/accuracy_drop-dark.svg#only-dark){ loading=lazy }
  <figcaption>Accuracy under $(W_2, \ell_\infty)$ against accuracy under
  $(W_\infty, \ell_\infty)$, as in Figure 2 of the paper. Every network
  lies below the diagonal, and our points sit on the paper's.</figcaption>
</figure>

### Variance-based regularization

Duchi and Namkoong minimize the robustly regularized risk

$$
R_n(\theta) = \sup_{P} \left\{ \mathbb{E}_P[\ell(\theta; X)] \,:\,
D_\varphi(P \,\|\, \hat{P}_n) \le \rho / n \right\},
\qquad \varphi(t) = \tfrac{1}{2}(t - 1)^2,
$$

and compare its minimizer with the empirical risk minimizer. Optora
defines the chi-square divergence as
$D_{\chi^2}(q \,\|\, p) = \sum_i (q_i - p_i)^2 / p_i = 2 D_\varphi(q \,\|\, p)$,
so the same ball has radius $2\rho / n$.

```python
ambiguity_set = ChiSquareAmbiguitySet(nominal, radius=2.0 * rho / n)
robust_risk = ambiguity_set.worst_case_expectation(losses)
```

The robust solution has a lower population risk than the empirical risk
minimizer in all 24,000 replications, and for $n \ge 500$ it recovers the
true parameter, as the paper reports. The third claim does not reproduce.
At $n = 100$ the paper reports a robust risk of 0.18 times the empirical
one, and the exact minimizer of $R_n$ gives 0.0055. At this sample size
the ball is large enough to contain every distribution on the tied highest
losses, so $R_n$ is not differentiable at its minimizer. The gradient
method with a line search described in the paper stalls there at a ratio
of 0.52. A projected subgradient method with averaged iterates reaches the
minimizer that an independent conic solver confirms. The value in the
paper lies between the two, and without the simulation code of the authors
the report cannot say which solver setting produces it. The
[training guide](../training.md) describes where the worst case of each
set has such kinks.

<figure class="figure" markdown="span">
  ![Ratio of the mean robust risk to the mean ERM risk at n = 100 for four noise levels and two solvers, against the value of the paper](https://raw.githubusercontent.com/navidsharifi/optora-reproductions/main/papers/duchi2019_variance_regularization/figures/risk_ratio-light.svg#only-light){ loading=lazy }
  ![Ratio of the mean robust risk to the mean ERM risk at n = 100 for four noise levels and two solvers, against the value of the paper](https://raw.githubusercontent.com/navidsharifi/optora-reproductions/main/papers/duchi2019_variance_regularization/figures/risk_ratio-dark.svg#only-dark){ loading=lazy }
  <figcaption>Mean robust risk over mean ERM risk at $n = 100$. The band is the
  tolerance around the value of the paper, which lies between the
  line-search method and the exact minimizer at every noise level.</figcaption>
</figure>

### Fairness without demographics

Hashimoto, Srivastava, Namkoong and Liang study a service that refits its
model while users arrive and leave. A group that the model serves badly
loses users, so its share of the next training sample falls, and under ERM
this can repeat until the model ignores the group. They train instead on
the worst-case risk over a chi-square ball around the empirical
distribution, which bounds the risk of every group of proportion at least
$\alpha_{\min}$ without group labels. Their Eq. (5) writes this risk in
dual form,

$$
\mathcal{R}_{\mathrm{dual}}(\theta; \eta)
= C \, \mathbb{E}_{\hat{P}}\big[(\ell(\theta; Z) - \eta)_+^2\big]^{1/2} + \eta,
\qquad C = \big(2 (1/\alpha_{\min} - 1)^2 + 1\big)^{1/2}.
$$

Minimized over $\eta$, this is the worst case over the ball
$D_{\chi^2}(Q \,\|\, \hat{P}) \le r$ with $\sqrt{1 + r} = C$, so the
radius is $r = 2 (1/\alpha_{\min} - 1)^2$, which is 32 at
$\alpha_{\min} = 0.2$. `ChiSquareAmbiguitySet` computes that minimum
exactly, so the reproduction trains no dual variable.

```python
radius = 2.0 * (1.0 / alpha_min - 1.0) ** 2
ambiguity_set = ChiSquareAmbiguitySet(nominal, radius=radius)
loss = ambiguity_set.worst_case_expectation(losses)
```

One of the four claims reproduces. On the two-group task of Section 5.1,
the DRO arm keeps the minority accuracy at 0.804 over rounds 450 to 499,
against about 0.80 in Figure 5 of the paper, and keeps the two groups at
equal size. Under ERM the minority shrinks to 3.1% of the users and its
accuracy falls to 0.556, where Figure 5 shows about 0.665. The gap between
the two methods is 0.247 against 0.135 in the paper, so the first claim
holds in its direction and misses its tolerance of 0.0675 because the
effect is larger. The setup follows the authors' code, and the report has
not found why its ERM dynamics lose more of the minority.

The authors' code does not minimize Eq. (5). It fixes $\eta = 0.95$ and
minimizes $\mathbb{E}[(\ell - \eta)_+^2]$, and the reproduction runs this
loss as a third arm. It gives the same dynamics as the exact worst case,
with a minority accuracy of 0.800. The paper states 0.95 as the optimal
$\eta$ of Eq. (5) at $\alpha_{\min} = 0.2$. At round 0 the minimizing
$\eta$ is 0.830 on average over the 10 replicates, below the tolerance
band from 0.85 to 1.05, and it stays near 0.83 over all 500 rounds. The
two smaller radii found in the paper and in the code, 6 and 4, give 0.661
and 0.617.

<figure class="figure" markdown="span">
  ![Minority accuracy and minority proportion over 500 rounds for ERM, the fixed-eta loss of the authors' code and Optora's chi-square DRO](https://raw.githubusercontent.com/navidsharifi/optora-reproductions/main/papers/hashimoto2018_fairness_without_demographics/figures/dynamics-light.svg#only-light){ loading=lazy }
  ![Minority accuracy and minority proportion over 500 rounds for ERM, the fixed-eta loss of the authors' code and Optora's chi-square DRO](https://raw.githubusercontent.com/navidsharifi/optora-reproductions/main/papers/hashimoto2018_fairness_without_demographics/figures/dynamics-dark.svg#only-dark){ loading=lazy }
  <figcaption>Minority accuracy and minority proportion, as medians over 10
  replicates of a running mean over 50 rounds with the 10% to 90% band. The
  crosses are the values read off Figure 5 of the paper at round
  450.</figcaption>
</figure>

Trained once on a sample with a 1% minority, DRO reaches an accuracy of
0.573 on that group, against about 0.78 in Figure 6 and a tolerance of
0.05. The loss of the authors' code reaches 0.623 there, so the gap does
not come from the exact worst case. A group of 1% also lies far below
$\alpha_{\min} = 0.2$, the smallest proportion whose risk the ball
bounds. DRO still improves on ERM, by 0.036 at a 1% minority and by 0.140
at 5%. The fourth claim reproduces. For a median estimate with a 10%
minority, ERM returns $-0.973$, next to the majority, and DRO at the radius
of Eq. (5) returns $-0.056$, within the tolerance of 0.25 around the fair
value 0. The run needed no change to Optora and raised no issue.

<figure class="figure" markdown="span">
  ![Held-out accuracy of the minority and the majority against the minority proportion for ERM, the fixed-eta loss and chi-square DRO](https://raw.githubusercontent.com/navidsharifi/optora-reproductions/main/papers/hashimoto2018_fairness_without_demographics/figures/imbalance-light.svg#only-light){ loading=lazy }
  ![Held-out accuracy of the minority and the majority against the minority proportion for ERM, the fixed-eta loss and chi-square DRO](https://raw.githubusercontent.com/navidsharifi/optora-reproductions/main/papers/hashimoto2018_fairness_without_demographics/figures/imbalance-dark.svg#only-dark){ loading=lazy }
  <figcaption>Held-out accuracy against the minority proportion, as means
  over five seeds. Solid lines are the minority and dotted lines the
  majority. Both robust arms improve on ERM below one half and stay under
  the 0.78 of the paper.</figcaption>
</figure>

### Fast Bellman updates for robust MDPs

Ho, Petrik and Wiesemann compute the robust value of one state-action
pair under an $L_1$ ambiguity set. Total variation is half the $L_1$
distance, so this value is one worst-case expectation,

$$
q(\xi) = \min_{p \in \Delta^S} \left\{ p^\top z \,:\, \lVert p - \bar{p} \rVert_1 \le \xi \right\}
= -\sup_{p} \left\{ \mathbb{E}_p[-z] \,:\, \mathrm{TV}(p, \bar{p}) \le \xi / 2 \right\}.
$$

```python
ambiguity_set = TotalVariationAmbiguitySet(nominal, radius=budget / 2.0)
q = -ambiguity_set.worst_case_expectation(-z)
```

The values agree with the linear program solved by HiGHS to
$1.8 \cdot 10^{-13}$ over every problem size, budget and run. The speed
claim does not reproduce. The paper reports a speedup of about three
orders of magnitude over a general linear programming solver. A single
Optora call at $S = 400$ takes 0.144 ms on a CPU against 10.3 ms for HiGHS,
a factor of about 72, close to the 68 of the first run with `v0.2.0`. The time of that call barely changes with $S$,
because it is spent in the fixed overhead of about fifteen small eager
PyTorch operations rather than in the sort. The paper times a C++
implementation against Gurobi, so its ratio compares a different pair of
programs. A measurement made after the run, and not part of any claim,
evaluates 400 instances at nine budgets in one batched call in 22.7 ms,
about 6 $\mu$s per value.

<figure class="figure" markdown="span">
  ![Largest error of Optora against the linear program and the time of one call for HiGHS and Optora, against the number of states](https://raw.githubusercontent.com/navidsharifi/optora-reproductions/main/papers/ho2018_fast_bellman_updates/figures/bellman_update-light.svg#only-light){ loading=lazy }
  ![Largest error of Optora against the linear program and the time of one call for HiGHS and Optora, against the number of states](https://raw.githubusercontent.com/navidsharifi/optora-reproductions/main/papers/ho2018_fast_bellman_updates/figures/bellman_update-dark.svg#only-dark){ loading=lazy }
  <figcaption>Left, the largest error against HiGHS for each number of states,
  with the tolerance of the first claim. Right, the time of a single
  call, where the HiGHS time grows with $S$ and the Optora time does
  not.</figcaption>
</figure>

### Large-scale methods for DRO

Levy, Carmon, Duchi and Sidford train a linear classifier on fixed
features of the Digits data, the 60,000 MNIST training images and 600
typed digits, under three robust objectives over the training
distribution $P_0$,

$$
\mathrm{CVaR}_{\alpha}(\ell), \qquad
\sup_{Q} \left\{ \mathbb{E}_Q[\ell] \,:\, D_{\chi^2}(Q \,\|\, P_0) \le \rho \right\}, \qquad
\sup_{Q} \left\{ \mathbb{E}_Q[\ell] - \lambda D_{\chi^2}(Q \,\|\, P_0) \right\},
$$

with $\alpha = 0.02$, $\rho = 1$ and $\lambda = 0.05$. Each minibatch
method takes stochastic gradient steps on the plug-in robust loss of a
batch of $n$ samples. The paper defines
$D_{\chi^2}(Q \,\|\, P) = \tfrac{1}{2} \mathbb{E}_P[(dQ/dP - 1)^2]$, half
of the chi-square divergence of Optora, so the ball has radius $2\rho$ and
the penalty is $\lambda / 2$.

```python
nominal = torch.full((n,), 1.0 / n)
cvar = CVaRAmbiguitySet(nominal, alpha=0.02).worst_case_expectation(losses)
ball = ChiSquareAmbiguitySet(nominal, radius=2.0).worst_case_expectation(losses)
penalized = PenalizedChiSquareDRO(nominal, penalty=0.025)(losses)
```

Three of the four claims reproduce. The best minibatch size reaches 2% of
the optimal training objective in 8.7, 9.5 and 11.6 times fewer epochs
than the full-batch method, against 9.0, 9.5 and 16.2 in the paper. Every
minibatch epoch count lies within about one standard deviation of the
paper. The count that differs is the full batch on the penalized
objective, 1215 epochs against 1680, and the report could not trace its
cause. The fourth claim, a worst-group test loss 17.5% to 27% lower than
ERM, does not reproduce under the comparison fixed before the run. After
the last epoch, DRO lowers the loss of the worst group, the typed digit 9,
by 14.9% against the better of the two ERM baselines and by about 25%
against the other one. The paper reads its range from training curves
that show both baselines and does not name the epoch. With the group
losses recorded after every epoch, the same comparison lies inside the
range from epoch 17 to epoch 47, while ERM is still fitting the typed
digits, and settles near 15% once both methods converge.

<figure class="figure" markdown="span">
  ![Reduction of the worst-group test loss against ERM read at every epoch, against the range of the paper](https://raw.githubusercontent.com/navidsharifi/optora-reproductions/main/papers/levy2020_large_scale_dro/figures/group_loss_reduction-light.svg#only-light){ loading=lazy }
  ![Reduction of the worst-group test loss against ERM read at every epoch, against the range of the paper](https://raw.githubusercontent.com/navidsharifi/optora-reproductions/main/papers/levy2020_large_scale_dro/figures/group_loss_reduction-dark.svg#only-dark){ loading=lazy }
  <figcaption>The fourth claim read at every epoch, mean over five seeds with one
  sample standard deviation. The band is the range of the paper, and
  the claim fixed before the run is the last point.</figcaption>
</figure>

### Wasserstein DRO with performance guarantees

Mohajerin Esfahani and Kuhn solve a mean-risk portfolio problem over a
type-1 Wasserstein ball around the empirical distribution of $N$ return
vectors in $\mathbb{R}^m$. `WassersteinAmbiguitySet` works on a finite
support, so the reproduction uses the $N$ samples together with $2m$
distant points that carry no nominal mass. By Corollary 5.1 of the paper
this support gives the worst case over $\mathbb{R}^m$ up to an error that
vanishes with the distance of those points. One batched ground cost covers
the 200 simulated datasets, and the radii form a second batch dimension.

```python
ambiguity_set = WassersteinAmbiguitySet(nominal, cost.unsqueeze(1), radii)
value = ambiguity_set.worst_case_expectation(portfolio_loss(points, x, tau))
```

All three claims reproduce. At a large radius the robust portfolio is the
equally weighted one in every simulation, with a largest weight error of
$3.7 \cdot 10^{-8}$. The certificate bounds the out-of-sample performance
in all 200 simulations at $\varepsilon = 1$ and $N = 300$. With $N = 30$
samples, the best radius improves the out-of-sample performance over the
nearly nonrobust one by 0.154 on average, against about 0.2 read from the
figure in the paper. Every certificate is within $1.6 \cdot 10^{-6}$ of
the optimal value of the linear program in the paper, solved by HiGHS.
The panels for $N = 3000$ are not reproduced, because a dense ground cost
for 200 such datasets needs about 14.6 GB.

<figure class="figure" markdown="span">
  ![Out-of-sample performance and reliability of the certificate against the Wasserstein radius for N = 30](https://raw.githubusercontent.com/navidsharifi/optora-reproductions/main/papers/mohajerin2018_wasserstein_dro/figures/radius_sweep-light.svg#only-light){ loading=lazy }
  ![Out-of-sample performance and reliability of the certificate against the Wasserstein radius for N = 30](https://raw.githubusercontent.com/navidsharifi/optora-reproductions/main/papers/mohajerin2018_wasserstein_dro/figures/radius_sweep-dark.svg#only-dark){ loading=lazy }
  <figcaption>Out-of-sample performance and reliability over the radius for
  $N = 30$, as in Figure 5(a) of the paper. The performance is best
  at an intermediate radius, where the certificate already holds in
  90% of the simulations.</figcaption>
</figure>

The example [Batched ground costs](ambiguity_sets/batched_ground_costs.md)
shows the same batching on a small problem.

### Group DRO under subgroup shift

Sagawa, Koh, Hashimoto and Liang train a ResNet-50 on Waterbirds, where
the background matches the label in 95% of the training images. Group DRO
minimizes the worst empirical risk over the $m = 4$ groups of label and
background,

$$
\min_{\theta} \max_{g \le m} \; \mathbb{E}_{\hat{P}_g}[\ell(\theta; (x, y))],
$$

with the exponentiated-gradient update of the group weights $q$ from
their Algorithm 1. `OnlineGroupDRO` holds $q$, and `group_losses` averages
the per-sample losses within each group.

```python
adversary = OnlineGroupDRO(torch.full((4,), 0.25), step_size=0.01)
adversary.step(group_losses(losses.detach(), groups, 4))
loss = adversary(group_losses(losses, groups, 4))
```

All five claims reproduce. With the default $\ell_2$ penalty and 300
epochs both methods fit every training group, and the worst-group test
accuracy of ERM ends at 69.3% (60.0% in the paper). With the penalty
$\lambda = 1$, group DRO reaches a worst-group test accuracy of 84.6%
against 27.6% for ERM (84.6% and 21.3%). With early stopping after one
epoch it reaches 85.0% against 17.8%, means over five seeds (86.0% and
6.7%). In both regularized regimes the average test accuracy of group DRO
stays within about one point of ERM. The runs used micro-batches of 64
under bfloat16 autocast to fit a 6 GB GPU, which raised the question of
how the online update combines with gradient accumulation. The
[training guide](../training.md) now answers it.

<figure class="figure" markdown="span">
  ![Average and worst-group test accuracy of ERM and group DRO in the three training regimes](https://raw.githubusercontent.com/navidsharifi/optora-reproductions/main/papers/sagawa2020_group_dro/figures/test_accuracy-light.svg#only-light){ loading=lazy }
  ![Average and worst-group test accuracy of ERM and group DRO in the three training regimes](https://raw.githubusercontent.com/navidsharifi/optora-reproductions/main/papers/sagawa2020_group_dro/figures/test_accuracy-dark.svg#only-dark){ loading=lazy }
  <figcaption>Test accuracy on Waterbirds in the three regimes of Table 1. The
  average accuracies of the two methods agree within two points,
  and the worst-group accuracies differ by up to 67 points.</figcaption>
</figure>

### Certifiable distributional robustness

Sinha, Namkoong and Duchi train with the Lagrangian relaxation of the
worst case over a Wasserstein ball with transport cost
$c(z, z_0) = \lVert x - x_0 \rVert_2^2$ on the inputs,

$$
\min_{\theta} \; \mathbb{E}_{\hat{P}_n}\big[\phi_\gamma(\theta; Z)\big], \qquad
\phi_\gamma(\theta; z_0) = \sup_{z} \big\{ \ell(\theta; z) - \gamma\, c(z, z_0) \big\},
$$

and certify the trained model with the bound
$\gamma \rho + \mathbb{E}_{\hat{P}_n}[\phi_\gamma(\theta; Z)]$ on the
worst-case loss over the ball of radius $\rho$ (their Theorem 3). For a
smooth loss and a large enough $\gamma$ the inner problem is strongly
concave, so gradient ascent solves it. Optora `v0.4.0` had no continuous
adversary of this kind, so the reproduction ran the inner ascent from a
prototype in its own repository.

All six claims reproduce. On MNIST the robustness level reached on the
training set is $\hat\rho_n = 0.192$ (0.209 in the paper), where the
certificate of 0.695 bounds the test worst-case loss of 0.321 (0.707 and
0.329). Under an $\ell_2$ PGM attack at the training radius WRM errs on
2.2% of the test set and ERM on 11.3% (2.3% and 10.8%). Under an
$\ell_\infty$ attack with $\epsilon = 0.1$ WRM errs on 17.2% against 26.6%
for the best of the three adversarially trained baselines (14.7% and
25.2%). The interface the prototype needed, a batched ascent for any
differentiable loss with a step size of order $1/\sqrt{t}$ and a penalty
that may differ per example, is now part of Optora as
[`transport_map`](../api/dro/continuous_wasserstein.md)
([#122](https://github.com/navidsharifi/optora/issues/122)). It ships in `v0.5.0`, and the reproduction
now imports it. A rerun with `v0.5.1` gives the same results as the
prototype run.

<figure class="figure" markdown="span">
  ![Certificate of the WRM model and its test worst-case loss against the robustness level, on synthetic data and on MNIST](https://raw.githubusercontent.com/navidsharifi/optora-reproductions/main/papers/sinha2018_certifiable_robustness/figures/certificate-light.svg#only-light){ loading=lazy }
  ![Certificate of the WRM model and its test worst-case loss against the robustness level, on synthetic data and on MNIST](https://raw.githubusercontent.com/navidsharifi/optora-reproductions/main/papers/sinha2018_certifiable_robustness/figures/certificate-dark.svg#only-dark){ loading=lazy }
  <figcaption>Certificate and test worst-case loss of the WRM model for each of
  the five seeds, as in Figure 2 of the paper. The marker is the
  level $\hat\rho_n$ reached in training.</figcaption>
</figure>

### DRO and generalization in kernel methods

Staib and Jegelka bound the worst-case risk over an MMD ball around the
empirical distribution, and derive from the bound a regularizer for kernel
ridge regression with a Gaussian kernel $k_\sigma$. For
$f = \sum_i a_i k_\sigma(x_i, \cdot)$ it replaces the usual penalty
$\lambda \lVert f \rVert_\sigma^2$ by

$$
\lambda \lVert f^2 \rVert_{\sigma/\sqrt 2}^2
= \lambda\, \mathrm{tr}\big((D_a \tilde K)^4\big), \qquad
\tilde K_{ij} = k_{\sqrt 2 \sigma}(x_i, x_j).
$$

Their Section 5 also gives the worst case in closed form when the support
is fixed to the samples and the constraint $q \ge 0$ is inactive. This is
the problem that `MMDAmbiguitySet` solves as a cone program.

```python
ambiguity_set = MMDAmbiguitySet(nominal, gram, radius)
worst_case = ambiguity_set.worst_case_expectation(losses)
```

Two of the four claims reproduce. In the hard regime of Section 6, with 20
samples and noise of standard deviation 1, the new regularizer lowers the
best mean population RMSE by 0.0199 against the RKHS norm (0.0159 in the
authors' notebook). In the easy regime, with 100 samples and noise of
standard deviation 0.1, it is worse than the norm by 0.0026, where the
notebook shows a gain of 0.0037. The report traces the difference to the
authors' code. Its penalty takes an elementwise power where the formula
has a matrix power, which gives $\lVert a \rVert_4^2$ for a Gaussian
kernel. Fitted with that function the gain is 0.0038, so the left panel of
Figure 1 reproduces with the function in the code and not with the
regularizer that the paper derives. In the hard regime the two give
similar gains. The run uses the sample sizes of the notebooks, 100 and 20,
where Section 6 states $10^3$ and $10^2$.

<figure class="figure" markdown="span">
  ![Population RMSE against the regularization strength for the RKHS norm, the regularizer of the paper and the one of the authors' code, in the easy and the hard regime](https://raw.githubusercontent.com/navidsharifi/optora-reproductions/main/papers/staib2019_kernel_dro/figures/regularizers-light.svg#only-light){ loading=lazy }
  ![Population RMSE against the regularization strength for the RKHS norm, the regularizer of the paper and the one of the authors' code, in the easy and the hard regime](https://raw.githubusercontent.com/navidsharifi/optora-reproductions/main/papers/staib2019_kernel_dro/figures/regularizers-dark.svg#only-dark){ loading=lazy }
  <figcaption>Mean population RMSE with its 95% band, each strength divided by
  the best one of its arm as in Figure 1 of the paper. The dotted lines
  are the best values of the authors' notebooks.</figcaption>
</figure>

The other two claims compare `MMDAmbiguitySet` with the closed forms
while $q \ge 0$ is inactive. For $K = aI + b \mathbf 1 \mathbf 1^\top$,
the case of Lemma 5.2, the value equals the mean plus
$\epsilon \sqrt{n \, \mathrm{Var} / a}$ to within $7.3 \cdot 10^{-12}$
of the loss spread. For the Gaussian Gram matrix of 10 standard normal
points, the case of Lemma 5.1, the error lies between $2.9 \cdot 10^{-9}$
and $1.6 \cdot 10^{-4}$ of the loss spread, and four of the five
instances miss the tolerance of $10^{-8}$. The cause is numerical. These
matrices have condition numbers $\kappa(K)$ from $2.9 \cdot 10^{10}$ to
$1.3 \cdot 10^{15}$, and the worst case depends on $K^{-1}$. Every
error stays at least two orders of magnitude below
$\kappa(K)\,\varepsilon$, with $\varepsilon$ the float64 machine epsilon
and the reference computed in exact rational arithmetic. The tolerance had
been taken from the docstring of `MMDAmbiguitySet`, which named the
condition number only for float32. The docstring and
[Numerical behaviour](../numerics.md) now state it for float64 as well
([#150](https://github.com/navidsharifi/optora/issues/150)). In float32
the error on these matrices is 2% to 8% of the loss spread, the case in
which the documentation asks for float64 inputs.

<figure class="figure" markdown="span">
  ![Error of the MMD worst case against the closed forms of Lemma 5.1 and Lemma 5.2, against the condition number of the Gram matrix](https://raw.githubusercontent.com/navidsharifi/optora-reproductions/main/papers/staib2019_kernel_dro/figures/identities-light.svg#only-light){ loading=lazy }
  ![Error of the MMD worst case against the closed forms of Lemma 5.1 and Lemma 5.2, against the condition number of the Gram matrix](https://raw.githubusercontent.com/navidsharifi/optora-reproductions/main/papers/staib2019_kernel_dro/figures/identities-dark.svg#only-dark){ loading=lazy }
  <figcaption>Error relative to the loss spread for each instance. The float64
  errors of Lemma 5.1 grow with the condition number, and those of
  Lemma 5.2 stay near $10^{-12}$.</figcaption>
</figure>

## What the reproductions changed in Optora

Twelve issues came out of these runs. All of them are closed, by the
`v0.3.0`, `v0.4.0`, `v0.5.0` and `v0.5.1` releases or by changes to the
documentation.

| Issue | Found in | Change |
| --- | --- | --- |
| [#108](https://github.com/navidsharifi/optora/issues/108) | Duchi and Namkoong | `ChiSquareAmbiguitySet` finds its tilt exactly from one sort instead of a bisection, which removes most of the kernel launches of a solve on a GPU (`v0.3.0`). |
| [#109](https://github.com/navidsharifi/optora/issues/109) | Duchi and Namkoong | The scalar search behind the KL, Sinkhorn and general $\varphi$ sets tests more tilts per step on a GPU, where small problems are bound by kernel launches (`v0.3.0`). |
| [#112](https://github.com/navidsharifi/optora/issues/112) | Mohajerin Esfahani and Kuhn | `WassersteinAmbiguitySet` accepts a batch of ground costs, so datasets with different supports are solved in one call (`v0.3.0`). |
| [#114](https://github.com/navidsharifi/optora/issues/114) | Duchi and Namkoong | The [training guide](../training.md) notes that a descent method with a line search stalls on a saturated chi-square ball and that a nonsmooth outer solver is needed. |
| [#116](https://github.com/navidsharifi/optora/issues/116) | Levy et al. | `PenalizedChiSquareDRO` adds the penalized chi-square objective (`v0.4.0`). |
| [#117](https://github.com/navidsharifi/optora/issues/117) | Levy et al. | Capturing a minibatch step in a CUDA graph is tested, and the chi-square set is built without a copy to the host (`v0.4.0`). |
| [#120](https://github.com/navidsharifi/optora/issues/120) | Sagawa et al. | The [training guide](../training.md) shows how to combine `OnlineGroupDRO` with gradient accumulation over micro-batches. |
| [#122](https://github.com/navidsharifi/optora/issues/122) | Sinha et al. | `transport_map` and `squared_distance` add the continuous Wasserstein adversary that the reproduction prototyped (`v0.5.0`). |
| [#130](https://github.com/navidsharifi/optora/issues/130) | Bai et al. | `steepest_ascent`, `project_ball` and `first_order_sensitivity` add the constrained form of that adversary over a Wasserstein ball, with the exact projection for every threat model (`v0.5.0`). |
| [#136](https://github.com/navidsharifi/optora/issues/136) | Sinha et al., Bai et al. | The wheel ships the PEP 561 `py.typed` marker, so type checkers read the annotations of `optora` instead of treating every symbol as `Any` (`v0.5.1`). |
| [#138](https://github.com/navidsharifi/optora/issues/138) | Bai et al. | Under `torch.func.vmap` over radii, PyTorch warns that `project_ball` passes a non-contiguous input to `searchsorted`. The copy comes from the batching rule of `searchsorted` and costs under 2% of the device time, and the docstring of `project_ball` and the formulations page now explain it. |
| [#150](https://github.com/navidsharifi/optora/issues/150) | Staib and Jegelka | The docstring of `MMDAmbiguitySet` and [Numerical behaviour](../numerics.md) state that the float64 accuracy also depends on the condition number of the Gram matrix, at up to about $\kappa(K)\,\varepsilon$ of the loss spread. |

Rerun with `v0.5.1`, the full simulation of Duchi and Namkoong takes 3,406
seconds of GPU time instead of 13,777 with `v0.2.0`, and its claim values
do not change. The searches of #108 and #109 are described under
[Mathematical formulations](../formulations.md#tilt-solved-sets-and-the-bracketed-scalar-search).
A component that a reproduction needs and Optora does not ship is
prototyped in the reproductions repository first, and it is proposed here
once a reproduction has shown which interface it needs.

## Running a reproduction

The repository needs Python 3.11 or newer.

```bash
git clone https://github.com/navidsharifi/optora-reproductions
cd optora-reproductions
pip install -e ".[dev,reference]"
python -m papers.ho2018_fast_bellman_updates.run --config papers/ho2018_fast_bellman_updates/configs/smoke.toml
```

Every paper has a `smoke.toml` that runs in seconds on a CPU and a
`full.toml` with the settings of the paper. The full runs recorded above
all use `v0.5.1`. Three of them ran on a CPU, in 12 minutes for Ho, Petrik
and Wiesemann, 3 minutes for Staib and Jegelka and about 5 hours for
Hashimoto et al. The other six ran on a laptop GPU with 6 GB of memory and
took between one hour for Duchi and Namkoong and 16 hours for Bai et al.
The networks of Bai et al. come from RobustBench, which the `adversarial`
extra installs.

[^bai]: Xingjian Bai, Guangyi He, Yifan Jiang and Jan Obłój. Wasserstein
    distributional robustness of neural networks. *Advances in Neural
    Information Processing Systems 36*, 2023.
[^duchi]: John Duchi and Hongseok Namkoong. Variance-based regularization
    with convex objectives. *Journal of Machine Learning Research*,
    20(68):1-55, 2019.
[^hashimoto]: Tatsunori B. Hashimoto, Megha Srivastava, Hongseok Namkoong
    and Percy Liang. Fairness without demographics in repeated loss
    minimization. *Proceedings of the 35th International Conference on
    Machine Learning*, PMLR 80:1929-1938, 2018.
[^ho]: Chin Pang Ho, Marek Petrik and Wolfram Wiesemann. Fast Bellman
    updates for robust MDPs. *Proceedings of the 35th International
    Conference on Machine Learning*, PMLR 80:1979-1988, 2018.
[^levy]: Daniel Levy, Yair Carmon, John C. Duchi and Aaron Sidford.
    Large-scale methods for distributionally robust optimization.
    *Advances in Neural Information Processing Systems 33*, pages
    8847-8860, 2020.
[^mohajerin]: Peyman Mohajerin Esfahani and Daniel Kuhn. Data-driven
    distributionally robust optimization using the Wasserstein metric:
    performance guarantees and tractable reformulations. *Mathematical
    Programming*, 171(1-2):115-166, 2018.
[^sagawa]: Shiori Sagawa, Pang Wei Koh, Tatsunori B. Hashimoto and Percy
    Liang. Distributionally robust neural networks. *International
    Conference on Learning Representations*, 2020.
[^sinha]: Aman Sinha, Hongseok Namkoong and John Duchi. Certifying some
    distributional robustness with principled adversarial training.
    *International Conference on Learning Representations*, 2018.
[^staib]: Matthew Staib and Stefanie Jegelka. Distributionally robust
    optimization and generalization in kernel methods. *Advances in Neural
    Information Processing Systems 32*, pages 9134-9144, 2019.
