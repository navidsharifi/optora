"""Ambiguity sets for DRO and the solvers, estimators and calibration built on them."""

from optora.dro.calibration import (
    chi_square_radius,
    kl_radius,
    phi_divergence_radius,
    wasserstein_radius,
)
from optora.dro.continuous_wasserstein import (
    first_order_sensitivity,
    project_ball,
    squared_distance,
    steepest_ascent,
    transport_cost,
    transport_map,
    wasserstein_distance,
)
from optora.dro.group_dro import OnlineGroupDRO, group_losses
from optora.dro.kl_dro import KLAmbiguitySet
from optora.dro.minibatch import MultilevelMonteCarloEstimator, StochasticPhiDual
from optora.dro.minimax_solver import MinimaxProblem, MinimaxResult, MinimaxSolver
from optora.dro.mmd_dro import MMDAmbiguitySet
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
from optora.dro.sinkhorn_dro import SinkhornAmbiguitySet
from optora.dro.wasserstein_dro import WassersteinAmbiguitySet

__all__ = [
    "KLAmbiguitySet",
    "PhiAmbiguitySet",
    "ChiSquareAmbiguitySet",
    "TotalVariationAmbiguitySet",
    "CVaRAmbiguitySet",
    "MMDAmbiguitySet",
    "SinkhornAmbiguitySet",
    "WassersteinAmbiguitySet",
    "MinimaxProblem",
    "MinimaxResult",
    "MinimaxSolver",
    "MultilevelMonteCarloEstimator",
    "StochasticPhiDual",
    "OnlineGroupDRO",
    "PenalizedChiSquareDRO",
    "chi_square_conjugate",
    "cvar_conjugate",
    "kl_conjugate",
    "group_losses",
    "first_order_sensitivity",
    "project_ball",
    "squared_distance",
    "steepest_ascent",
    "transport_cost",
    "transport_map",
    "wasserstein_distance",
    "chi_square_radius",
    "kl_radius",
    "phi_divergence_radius",
    "wasserstein_radius",
]
