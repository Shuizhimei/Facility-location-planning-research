"""Exact assignment feasibility model (persistent Gurobi model)."""

import gurobipy as gp
from gurobipy import GRB

from .layout import normalize_layout
from ..common.solver_utils import configure_nodefiles


class PersistentAllFacilityAssignmentModel:
    """One persistent Gurobi assignment model for all search facilities."""

    def __init__(
        self, candidate_facilities, P, C, revenue, F, c, gamma,
        location_factor, threshold, total_demand, capacity_dict=None,
        threads=4, nodefile_dir=None, verbose=False,
    ):
        if capacity_dict is None:
            raise ValueError("capacity_dict must be provided.")

        self.candidate_facilities = tuple(sorted(set(candidate_facilities)))
        if not self.candidate_facilities:
            raise ValueError("candidate_facilities cannot be empty.")

        self.P = P
        self.C = C
        self.revenue = revenue
        self.F = F
        self.c = c
        self.gamma = gamma
        self.location_factor = location_factor
        self.threshold = threshold
        self.capacity_dict = capacity_dict
        self.n_demand = len(P)
        self.I = range(self.n_demand)
        self.revenue_value = revenue * total_demand

        self.model = gp.Model("persistent_all_facility_assignment")
        if not verbose:
            self.model.Params.OutputFlag = 0
        if threads is not None:
            self.model.Params.Threads = threads
        self.model.Params.Heuristics = 0.5
        self.model.Params.MIPFocus = 1
        self.model.Params.SolutionLimit = 1
        self.model.Params.Presolve = 2
        configure_nodefiles(self.model, nodefile_dir)

        self.x = self.model.addVars(
            self.I, self.candidate_facilities,
            vtype=GRB.BINARY, name="x"
        )

        self.assignment_constr = self.model.addConstrs(
            (
                gp.quicksum(self.x[i, j] for j in self.candidate_facilities) == 1
                for i in self.I
            ), name="assignment"
        )

        # RHS is a placeholder (0); solve_layout() sets the real capacity.
        self.capacity_constr = {}
        for j in self.candidate_facilities:
            self.capacity_constr[j] = self.model.addConstr(
                gp.quicksum(self.P[i] * self.x[i, j] for i in self.I) <= 0,
                name=f"capacity_{j}"
            )

        self.social_cost = gp.quicksum(
            self.P[i] * self.C[i][j] * self.x[i, j]
            for i in self.I
            for j in self.candidate_facilities
        )

        # RHS is a placeholder (0); solve_layout() sets the real bound.
        self.objective_constr = self.model.addConstr(
            self.social_cost <= 0,
            name="objective_threshold"
        )


        self.model.setObjective(self.social_cost, GRB.MINIMIZE)

        self.model.update()

        print(
            "Persistent assignment model created: "
            f"{len(self.candidate_facilities)} facilities, "
            f"{self.n_demand * len(self.candidate_facilities):,} binary assignment variables"
        )


    def solve_layout(self, layout):
        layout = normalize_layout(layout)
        layout_dict = dict(layout)

        unknown = set(layout_dict) - set(self.candidate_facilities)
        if unknown:
            raise ValueError(
                "Layout contains facilities outside the persistent candidate pool: "
                f"{sorted(unknown)}"
            )

        facility_cost = sum(
            self.location_factor[j] * (
                self.F + self.c * self.capacity_dict[q] ** self.gamma
            )
            for j, q in layout
        )

        for j in self.candidate_facilities:
            self.capacity_constr[j].RHS = (
                self.capacity_dict[layout_dict[j]]
                if j in layout_dict else 0.0
            )

        allowed_social_cost = (
            self.revenue_value - facility_cost - self.threshold
        )

        if allowed_social_cost < 0:
            return {
                "feasible": False,
                "objective": None,
                "assignment": None,
                "reason": "objective_ub",
            }

        self.objective_constr.RHS = allowed_social_cost

        self.model.optimize()

        # --------------------------------------------------------
        # Check whether a feasible solution exists
        # --------------------------------------------------------

        if self.model.SolCount == 0:

            return {
                "feasible": False,
                "objective": None,
                "assignment": None,
                "status": self.model.Status,
            }

        active_facilities = tuple(layout_dict.keys())
        assignment = {}
        for i in self.I:
            for j in active_facilities:
                if self.x[i, j].X > 0.5:
                    assignment[i] = j
                    break

        if len(assignment) != self.n_demand:
            return {
                "feasible": False,
                "objective": None,
                "assignment": None,
                "status": "assignment_recovery_failed",
            }

        social_cost_value = sum(
            self.P[i] * self.C[i][assignment[i]]
            for i in self.I
        )
        objective = self.revenue_value - facility_cost - social_cost_value

        if objective < self.threshold:
            return {
                "feasible": False,
                "objective": objective,
                "assignment": assignment,
                "status": "threshold_violation",
            }

        return {
            "feasible": True,
            "objective": objective,
            "assignment": assignment,
        }


def exact_assignment_check(
    layout, assignment_model=None,
):
    """Exact check using the already-created persistent assignment model."""
    if assignment_model is None:
        raise ValueError(
            "assignment_model must be provided. Build one "
            "PersistentAllFacilityAssignmentModel before the search."
        )
    return assignment_model.solve_layout(layout)
