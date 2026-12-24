---
title: 'Optora: A composable PyTorch library for distributionally robust optimization'
tags:
  - Python
  - PyTorch
  - distributionally robust optimization
  - ambiguity sets
  - optimal transport
  - machine learning
authors:
  - name: Navid Sharifi
    orcid: 0009-0006-1315-3403
    affiliation: 1
affiliations:
  - name: University of Essex, United Kingdom
    index: 1
    ror: 02nkf1q06
date: 21 December 2026
bibliography: paper.bib
---

# Summary

A model that is fitted by minimizing its average loss on a sample can
perform poorly when the data it meets later follow a different
distribution. Distributionally robust optimization (DRO) guards against
this by minimizing the largest expected loss over a set of distributions
close to the observed one, which is called the ambiguity set
[@rahimian2022; @kuhn2019]. Optora is a Python library that computes this
worst-case expected loss and returns it as a differentiable PyTorch tensor
[@paszke2019], so that it can take the place of the average loss in an
existing training loop. It implements ambiguity sets defined by the
Kullback-Leibler divergence, by a general $\varphi$-divergence with the
chi-square, total variation and conditional value-at-risk cases
[@bental2013; @duchi2021], by the Wasserstein distance [@mohajerin2018],
by its entropic regularization [@wang2026] and by the maximum mean
discrepancy [@staib2019]. The library also provides group DRO
[@sagawa2020], minibatch estimators of the robust loss [@levy2020], rules
that calibrate the radius of a set from the sample size, and adversaries
for Wasserstein balls over a continuous input space [@sinha2018; @bai2023].

# Statement of need

DRO is used in machine learning to train models that keep their
performance under subpopulation shift [@duchi2021; @sagawa2020], under
adversarial perturbations of the inputs [@sinha2018] and with small
samples [@mohajerin2018]. Each of these methods has its own inner
maximization, and its reference implementation is often research code in
which that maximization is tied to one model and one dataset. A researcher
who wants to compare two ambiguity sets on the same problem, or to apply a
set to a new model, then has to implement each inner problem again.

The numerical details of such an implementation are easy to overlook, and
they change the results. Examples are the tolerance of the inner solve,
the behaviour once the radius is large enough for the worst case to
concentrate on the highest losses, and the gradient that reaches the outer
optimizer. The simulation of @duchi2019 gives one case. At a sample size
of 100, the paper reports a robust risk of 0.18 times the empirical one.
The gradient method with a line search that the paper describes stops at
a ratio of 0.52, because the robust risk is not differentiable at its
minimizer, while the exact minimizer gives 0.0055.

Optora separates the inner problem from the model. An ambiguity set is an
object that maps a tensor of per-scenario losses to their worst-case
expectation, and the result is differentiable like any other loss.

```python
ambiguity_set = ChiSquareAmbiguitySet(nominal, radius=0.1)
robust_loss = ambiguity_set.worst_case_expectation(losses)
robust_loss.backward()
```

The library is written for researchers in machine learning, statistics and
operations research who train their own PyTorch models and need the exact
worst case of a standard ambiguity set as a loss. It also serves those who
compare several sets under one interface or develop a new set on tested
baselines.

# State of the field

Two other Python libraries address DRO for machine learning. `skwdro`
[@vincent2026] implements Wasserstein DRO with an entropic smoothing. Its
adversary is continuous and is sampled around each data point, the
smoothed dual is minimized by stochastic gradient methods, and the
interface consists of scikit-learn estimators and a wrapper that makes a
PyTorch loss robust. `dro` [@wang2025] covers a wide range of formulations
as scikit-learn-style estimators for fixed model families, namely linear
models, kernel methods, tree ensembles and neural networks, and it solves
the linear models as convex programs through a modelling layer. RSOME
[@chen2020] is a modelling language for robust and distributionally robust
linear and conic programs, which it passes to external solvers.

These tools are the better choice in several situations. `skwdro` and the
adversarial estimators of `dro` let the worst-case distribution move data
points anywhere in feature space, `dro` offers a ready-made robust
estimator for many model families, and RSOME handles general robust
optimization models. Optora exposes a different object, the worst-case
expectation over a finite support as a function of a loss tensor, solved
to the precision of the floating-point type and independent of the model
that produced the losses. Both machine learning libraries are organized
around estimators that own the model and its fitting procedure, and the
exact solves of `dro` depend on an external convex modelling layer. A
model-independent tensor operator with PyTorch as its only runtime
dependency would have replaced these central abstractions rather than
extended them, which is why Optora was built as a separate library.

# Software design

The public interface consists of three abstract classes. A divergence
measures the discrepancy between two distributions. An ambiguity set holds
a nominal distribution, a divergence and a radius, and it maps a loss
tensor of shape $(\dots, n)$ to its worst-case expectation over the $n$
scenarios. A solver runs a numerical method on a problem object. The
choice of an operator on the loss over an estimator with `fit` and
`predict` has a cost, since the user writes the training loop. In return,
every set works with any model and optimizer, a new set is one subclass,
and leading dimensions are batches, so a sweep over radii or seeds is a
single call.

Each set reduces its inner supremum to a problem with known structure
instead of calling a general-purpose optimizer. For the Kullback-Leibler
and Sinkhorn balls the maximizer is an exponential tilt of a known
distribution, and one scalar is found by a bracketed search. The
chi-square, total variation and conditional value-at-risk sets have closed
forms after one sort. The Wasserstein set bisects the monotone derivative
of its piecewise-linear dual, and the maximum mean discrepancy set solves
a second-order cone program with a batched primal-dual interior-point
method. This exactness is paid for with a finite support. The candidate
distributions live on scenarios that the user supplies, and the transport
sets need a dense $n \times n$ cost matrix. For continuous input spaces
the library offers only the penalized adversary of @sinha2018 and the
projected ascent of @bai2023.

The scalar searches run a fixed number of steps, set by the
floating-point type, instead of testing for convergence. Reading a
convergence flag back from an accelerator forces a synchronization, in
which the host waits for all work queued on the device. A fixed count
gives up early termination. In exchange, six of the eight ambiguity sets
solve without any synchronization, and the test suite asserts the number
of synchronizations of every set as an exact budget.

Gradients do not pass through these searches. By Danskin's theorem
[@danskin1967] the gradient of the worst case with respect to the loss is
the maximizing distribution, so the value is returned as the inner
product of the detached maximizer and the loss. Second derivatives come
from the implicit function theorem applied to the optimality conditions.
The tests compare both with finite differences in double precision.

PyTorch is the only runtime dependency. This required writing the
interior-point method for the cone program instead of calling an existing
solver, and it keeps every solve batched and on the device of its inputs.
SciPy [@virtanen2020] with its HiGHS solver [@huangfu2018] and Clarabel
[@goulart2024] are test dependencies only. The test suite compares every
ambiguity set with a reference that shares no code with the library,
which is a linear program, a cone program, a closed form or a separately
minimized dual. Property-based tests with Hypothesis [@maciver2019] check
invariants such as monotonicity in the radius on generated problems.
Continuous integration runs the suite on Linux, macOS and Windows against
the oldest supported and the latest PyTorch release.

# Research impact statement

Optora has not been cited yet, so the evidence offered here is
reproducibility. A separate repository [@optora_reproductions] reruns
experiments from nine published papers [@bai2023; @duchi2019;
@hashimoto2018; @ho2018; @levy2020; @mohajerin2018; @sagawa2020;
@sinha2018; @staib2019] with the released package and its public
interface only. Each paper is reduced to numbered claims, and the value
reported in the paper and a tolerance are committed before the full run.
With version 0.5.1, 30 of the 38 claims fall within their tolerance, and
the reports document where the other eight differ.
The result records, the configurations and a notebook that reruns every
experiment are public, so each entry of the results table can be
regenerated.

The reproductions also changed the library. Twelve issues came out of
them, and all are closed by the releases from 0.3.0 to 0.5.1 or by
changes to the documentation. One of them replaced the bisection of the
chi-square set by an exact solve from one sort. Between versions 0.2.0
and 0.5.1 the GPU time of the full simulation of @duchi2019 fell from
13,777 to 3,406 seconds, with unchanged claim values. The two continuous
Wasserstein adversaries were prototyped in reproductions before they
entered the library in version 0.5.0.

Optora is installable from the Python Package Index, and its releases are
archived on Zenodo under a concept DOI. The documentation site measures
the agreement with the reference solvers again on every build. The
repository has a contribution guide, issue forms and a stated policy on
the stability of the public interface.

# AI usage disclosure

Generative AI coding assistants were used throughout the development of
Optora and in the writing of this paper (TOOLS AND VERSIONS TO BE LISTED
BY THE AUTHOR). They drafted and refactored source code, tests and
documentation, and they drafted and copy-edited this paper, under the
author's direction. The author chose the scope, the public interfaces and
the numerical methods, reviewed and edited every change before it was
merged, and takes responsibility for all of it. The correctness of the
library does not rest on these tools. Every ambiguity set is tested
against references that share no code with it, against property-based
invariants and finite-difference gradient checks, and against the
published experiments described above.

# Acknowledgements

This work received no external funding.

# References
