"""One entry point to the linear-programming solver, imported on first use.

``scipy.optimize`` and ``scipy.sparse`` take most of the start-up time of the package, so
nothing imports them before a problem has to be solved.
"""

from __future__ import annotations

from typing import Any

import numpy as np

HIGHS = {"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10}
INFEASIBLE = 2
"""``status`` of an infeasible problem."""


def solve_lp(c: np.ndarray, **constraints: Any) -> Any:
    """``scipy.optimize.linprog`` with HiGHS and the tolerances used throughout."""
    from scipy.optimize import linprog

    return linprog(c, method="highs", options=HIGHS, **constraints)
