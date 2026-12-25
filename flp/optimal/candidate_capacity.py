"""Optimal solution when S and L capacities are chosen from a candidate list."""

import gurobipy as gp
from gurobipy import GRB

from ..common.cli import as_number
from .common import (
    add_location_variables,
    add_siting_constraints,
    assignment_expressions,
    build_solution,
    optimize,
)

LEVELS = ["S", "L"]


def solve_with_candidate_capacities(P, C, p, revenue, F, c, gamma,
                                    location_factor, candidates,
                                    verbose=True, **solver_options):
    """
    Capacitated profit-based model with discrete capacity selection.

    One value from `candidates` is selected for level S and one for level L,
    with capacity(L) >= capacity(S) (the two may be equal). The other
    parameters are the same as in solve_with_fixed_capacity().

    Returns
    -------
    Solution
        Solution.capacity holds the selected S and L capacities.
    """
    values = sorted(set(float(q) for q in candidates))
    if len(values) < 2:
        raise ValueError("At least two distinct candidate capacities are required.")
    if values[0] <= 0:
        raise ValueError("Capacity values must be positive.")

    n_demand, n_facility = len(P), len(C[0])
    I, J, K = range(n_demand), range(n_facility), range(len(values))

    model = gp.Model("capacitated_discrete_capacity")
    if not verbose:
        model.Params.OutputFlag = 0

    x, y, z = add_location_variables(model, n_demand, n_facility, LEVELS)

    # select[t,k] = 1 if candidate value k is used for level t.
    select = model.addVars(LEVELS, K, vtype=GRB.BINARY, name="select_capacity")
    model.addConstrs(
        (gp.quicksum(select[t, k] for k in K) == 1 for t in LEVELS),
        name="select_one_capacity",
    )
    # Forbid capacity(L) < capacity(S).
    model.addConstrs(
        (
            select["S", k_s] + select["L", k_l] <= 1
            for k_s in K
            for k_l in K
            if values[k_l] < values[k_s]
        ),
        name="L_not_smaller_than_S",
    )

    # w[j,t,k] = z[j,t] AND select[t,k]
    w = model.addVars(J, LEVELS, K, vtype=GRB.BINARY, name="w")
    model.addConstrs(
        (w[j, t, k] <= z[j, t] for j in J for t in LEVELS for k in K),
        name="capacity_link_1",
    )
    model.addConstrs(
        (w[j, t, k] <= select[t, k] for j in J for t in LEVELS for k in K),
        name="capacity_link_2",
    )
    model.addConstrs(
        (
            w[j, t, k] >= z[j, t] + select[t, k] - 1
            for j in J
            for t in LEVELS
            for k in K
        ),
        name="capacity_link_3",
    )

    add_siting_constraints(model, y, z, p, n_facility, LEVELS)

    # Capacity coverage
    model.addConstrs(
        (
            gp.quicksum(P[i] * x[i, j] for i in I)
            <= gp.quicksum(values[k] * w[j, t, k] for t in LEVELS for k in K)
            for j in J
        ),
        name="capacity_coverage",
    )

    revenue_expr, social_cost = assignment_expressions(x, P, C, revenue)
    facility_cost = gp.quicksum(
        location_factor[j]
        * (
            F * (z[j, "S"] + z[j, "L"])
            + c * gp.quicksum(
                values[k] ** gamma * w[j, t, k] for t in LEVELS for k in K
            )
        )
        for j in J
    )
    model.setObjective(revenue_expr - facility_cost - social_cost, GRB.MAXIMIZE)

    optimize(model, **solver_options)

    capacity = {
        t: as_number(next(values[k] for k in K if select[t, k].X > 0.5))
        for t in LEVELS
    }
    return build_solution(model, x, y, z, capacity, n_demand, n_facility,
                          revenue_expr, facility_cost, social_cost)
