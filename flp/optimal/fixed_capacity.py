"""Optimal solution when the capacity of every level is given."""

import gurobipy as gp
from gurobipy import GRB

from .common import (
    add_location_variables,
    add_siting_constraints,
    assignment_expressions,
    build_solution,
    optimize,
)


def solve_with_fixed_capacity(P, C, p, revenue, F, c, gamma, location_factor, capacity, verbose=True, **solver_options):
    """
    Capacitated profit-based model with specified capacity levels.

    Parameters
    ----------
    P : list
        Demand of each demand point.
    C : list of lists
        C[i][j] is the distance from demand point i to facility j.
    p : int
        Number of facilities.
    revenue : float
        Revenue per unit of demand served.
    F : float
        Fixed facility cost.
    c : float
        Unit capacity cost coefficient.
    gamma : float
        Degree of economies of scale.
    location_factor : list
        Location cost factor of each candidate facility.
    capacity : dict
        {level name: capacity size}, e.g. {"S": 350, "L": 550}.
    solver_options
        See flp.optimal.common.optimize().

    Returns
    -------
    Solution
    """
    n_demand, n_facility = len(P), len(C[0])
    levels = list(capacity)
    I, J = range(n_demand), range(n_facility)

    model = gp.Model("capacitated_fixed_capacity")
    if not verbose:
        model.Params.OutputFlag = 0

    x, y, z = add_location_variables(model, n_demand, n_facility, levels)
    add_siting_constraints(model, y, z, p, n_facility, levels)

    # Capacity coverage
    model.addConstrs(
        (
            gp.quicksum(P[i] * x[i, j] for i in I)
            <= gp.quicksum(capacity[t] * z[j, t] for t in levels)
            for j in J
        ),
        name="capacity_coverage",
    )

    revenue_expr, social_cost = assignment_expressions(x, P, C, revenue)
    facility_cost = gp.quicksum(
        location_factor[j] * gp.quicksum((F + c * capacity[t] ** gamma) * z[j, t] for t in levels)
        for j in J
    )
    model.setObjective(revenue_expr - facility_cost - social_cost, GRB.MAXIMIZE)

    optimize(model, **solver_options)

    return build_solution(model, x, y, z, capacity, n_demand, n_facility,
                          revenue_expr, facility_cost, social_cost)
