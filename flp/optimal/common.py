"""Parts shared by the two optimal-solution models."""

import gurobipy as gp
from gurobipy import GRB

from ..common.solution import Solution
from ..common.solver_utils import configure_nodefiles


def add_location_variables(model, n_demand, n_facility, levels):
    """
    Add the variables and constraints that both models share.

    x[i,j]: demand i is served by facility j
    y[j]:   facility j is open
    z[j,t]: facility j has capacity level t
    """
    I = range(n_demand)
    J = range(n_facility)

    x = model.addVars(I, J, vtype=GRB.BINARY, name="x")
    y = model.addVars(J, vtype=GRB.BINARY, name="y")
    z = model.addVars(J, levels, vtype=GRB.BINARY, name="z")

    # Every demand point is assigned exactly once.
    model.addConstrs(
        (gp.quicksum(x[i, j] for j in J) == 1 for i in I),
        name="assignment",
    )
    # Demand can only be assigned to an open facility.
    model.addConstrs((x[i, j] <= y[j] for i in I for j in J), name="open")

    return x, y, z


def add_siting_constraints(model, y, z, p, n_facility, levels):
    """Open exactly p facilities, each with one capacity level."""
    J = range(n_facility)
    model.addConstr(gp.quicksum(y[j] for j in J) == p, name="num_facilities")
    model.addConstrs(
        (gp.quicksum(z[j, t] for t in levels) == y[j] for j in J),
        name="capacity_level",
    )


def assignment_expressions(x, P, C, revenue):
    """Return the revenue and social cost expressions."""
    I = range(len(P))
    J = range(len(C[0]))
    revenue_expr = gp.quicksum(revenue * P[i] * x[i, j] for i in I for j in J)
    social_cost = gp.quicksum(P[i] * C[i][j] * x[i, j] for i in I for j in J)
    return revenue_expr, social_cost


def optimize(model, threads=4, method=6, pdhg_gpu=1, nodefile_dir=None, mip_gap=None):
    """Set the solver parameters, solve, and require an optimal status."""
    model.Params.Threads = threads
    model.Params.Heuristics = 0.5
    model.Params.Method = method      # 6 = PDHG
    model.Params.Crossover = 0
    model.Params.PDHGGPU = pdhg_gpu
    if mip_gap is not None:
        model.Params.MIPGap = mip_gap
    configure_nodefiles(model, nodefile_dir)

    model.optimize()

    if model.Status != GRB.OPTIMAL:
        message = f"No optimal solution (Gurobi status {model.Status})."
        if model.SolCount > 0:
            message += f" Best objective found: {model.ObjVal}"
        raise RuntimeError(message)


def build_solution(model, x, y, z, capacity, n_demand, n_facility, revenue_expr, facility_cost, social_cost):
    """Read the solved model into a Solution object."""
    levels = list(capacity)
    selected = [j for j in range(n_facility) if y[j].X > 0.5]

    return Solution(
        selected=selected,
        selected_levels=[
            next(t for t in levels if z[j, t].X > 0.5) for j in selected
        ],
        capacity=dict(capacity),
        objective=model.ObjVal,
        revenue_value=revenue_expr.getValue(),
        facility_cost=facility_cost.getValue(),
        social_cost=social_cost.getValue(),
        mip_gap=model.MIPGap,
        assignment=[
            next(j for j in range(n_facility) if x[i, j].X > 0.5)
            for i in range(n_demand)
        ],
    )
