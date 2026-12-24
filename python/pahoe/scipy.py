"""Clean SciPy-protocol facade: ``pahoe.scipy``.

Bridges are zero-dependency protocol adapters — SciPy itself is only imported
inside the bridged call that needs it (e.g. ``scipy.optimize.minimize``).
"""

from __future__ import annotations

from .fft import scipy_backend
from .linalg import cho_factor, cho_solve, lu_factor, lu_solve, solve_triangular
from .scipy_bridge import (
    ScipyObjective,
    SlangLinearOperator,
    SlangOdeRhs,
    SlangResiduals,
    least_squares_slang,
    linear_operator,
    minimize_slang,
    ode_rhs,
    scipy_objective,
    scipy_residuals,
    solve_ivp_slang,
)
from .sparse import CSRMatrix, bicgstab, cg, eigsh, gmres
from .spatial import cdist, pdist, squareform, vq

__all__ = [
    "CSRMatrix",
    "ScipyObjective",
    "SlangLinearOperator",
    "SlangOdeRhs",
    "SlangResiduals",
    "bicgstab",
    "cdist",
    "cg",
    "cho_factor",
    "cho_solve",
    "eigsh",
    "gmres",
    "least_squares_slang",
    "linear_operator",
    "lu_factor",
    "lu_solve",
    "minimize_slang",
    "ode_rhs",
    "pdist",
    "scipy_backend",
    "scipy_objective",
    "scipy_residuals",
    "solve_ivp_slang",
    "solve_triangular",
    "squareform",
    "vq",
]
