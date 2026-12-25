"""Master MILP that maximizes the size of the Cartesian R-set."""

import math

import gurobipy as gp
from gurobipy import GRB

from ..common.solver_utils import configure_nodefiles


class RSetMasterModel:
    """
    Master model for maximizing the Cartesian R-set size.

    For each original facility m and each alternative a in its
    fixed candidate pool:

        z[m,a] = 1  <=>  alternative a is included in R_m

    The master objective is

        maximize sum_m log(|R_m|), represented exactly as a MILP
        using incremental binary variables for integer R-set sizes.

    This is equivalent to maximizing

        product_m |R_m|

    because log is strictly increasing.

    Feasibility of the Cartesian product is enforced by lazy constraints.
    At each integer master incumbent, the selected Cartesian product is
    separated; every discovered infeasible combination is added with
    cbLazy() during the same branch-and-bound run.
    """

    def __init__(
        self,
        alternatives,
        selected_order,
        capacity_level,
        threads=4,
        nodefile_dir=None,
        verbose=False,
        method=6,
        pdhg_gpu=1,
    ):

        self.alternatives = alternatives
        self.selected_order = list(selected_order)
        self.capacity_level = capacity_level
        self.p = len(self.selected_order)

        if self.p == 0:
            raise ValueError("selected_order cannot be empty.")

        self.model = gp.Model("R_set_master")

        if not verbose:
            self.model.Params.OutputFlag = 0

        if threads is not None:
            self.model.Params.Threads = threads

        self.model.Params.Presolve = 2
        self.model.Params.MIPFocus = 2
        # Method=6 is PDHG; PDHGGPU=1 requests GPU acceleration.
        self.model.Params.Method = method
        self.model.Params.PDHGGPU = pdhg_gpu
        configure_nodefiles(self.model, nodefile_dir)

        # The LOG objective is represented exactly on integer R-set sizes
        # using incremental binary variables (MILP reformulation).
        # No nonlinear function constraints or FuncPieces approximation
        # are used in this master model.

        # --------------------------------------------------------
        # Alternative index maps
        # --------------------------------------------------------

        self.alt_to_idx = {}
        self.idx_to_alt = {}

        for m, origin in enumerate(self.selected_order):

            self.alt_to_idx[origin] = {
                alternative: a_idx
                for a_idx, alternative in enumerate(
                    self.alternatives[origin]
                )
            }

            self.idx_to_alt[origin] = {
                a_idx: alternative
                for a_idx, alternative in enumerate(
                    self.alternatives[origin]
                )
            }

        # --------------------------------------------------------
        # z variables
        # --------------------------------------------------------

        self.z = {}
        self.size = {}
        self.size_increment = {}

        for m, origin in enumerate(self.selected_order):

            n_alt = len(self.alternatives[origin])

            if n_alt == 0:
                raise ValueError(
                    f"No alternatives available for origin {origin}."
                )

            for a_idx in range(n_alt):

                self.z[m, a_idx] = self.model.addVar(
                    vtype=GRB.BINARY,
                    name=f"z_{m}_{a_idx}"
                )

            # |R_m|
            self.size[m] = self.model.addVar(
                vtype=GRB.INTEGER,
                lb=1,
                ub=n_alt,
                name=f"Rsize_{m}"
            )

            self.model.addConstr(
                self.size[m]
                == gp.quicksum(
                    self.z[m, a_idx]
                    for a_idx in range(n_alt)
                ),
                name=f"Rsize_def_{m}"
            )

            # ----------------------------------------------------
            # Exact MILP representation of log(|R_m|).
            #
            # Let u[m,k] = 1 iff |R_m| >= k, for k = 2,...,n_alt.
            # Enforce a prefix of ones through monotonicity:
            #     u[m,k] >= u[m,k+1]
            # and link the integer size:
            #     size[m] = 1 + sum_k u[m,k]
            #
            # Then, exactly for every integer size n:
            # log(n) = sum_{k=2}^n (log(k)-log(k-1)).
            # ----------------------------------------------------
            for k in range(2, n_alt + 1):
                self.size_increment[m, k] = self.model.addVar(
                    vtype=GRB.BINARY,
                    name=f"size_ge_{m}_{k}"
                )

            if n_alt >= 2:
                self.model.addConstr(
                    self.size[m]
                    == 1 + gp.quicksum(
                        self.size_increment[m, k]
                        for k in range(2, n_alt + 1)
                    ),
                    name=f"Rsize_increment_def_{m}"
                )

                for k in range(2, n_alt):
                    self.model.addConstr(
                        self.size_increment[m, k]
                        >= self.size_increment[m, k + 1],
                        name=f"Rsize_increment_order_{m}_{k}"
                    )
            else:
                # Only one alternative exists, so |R_m| is fixed at 1.
                self.model.addConstr(
                    self.size[m] == 1,
                    name=f"Rsize_fixed_{m}"
                )

            # ----------------------------------------------------
            # The original optimal (facility, capacity) pair must
            # always remain in every R-set.
            # ----------------------------------------------------

            optimal_pair = (
                origin,
                capacity_level[origin]
            )

            if optimal_pair not in self.alt_to_idx[origin]:
                raise ValueError(
                    f"Optimal pair {optimal_pair} is not present "
                    f"in alternatives[{origin}]."
                )

            optimal_idx = self.alt_to_idx[origin][optimal_pair]

            self.model.addConstr(
                self.z[m, optimal_idx] == 1,
                name=f"keep_optimal_{m}"
            )

        # --------------------------------------------------------
        # Objective: maximize log Cartesian R-set size
        # --------------------------------------------------------

        # Exact linear objective: sum_m log(|R_m|), represented by
        # positive incremental coefficients log(k)-log(k-1).
        self.model.setObjective(
            gp.quicksum(
                (math.log(k) - math.log(k - 1))
                * self.size_increment[m, k]
                for m, origin in enumerate(self.selected_order)
                for k in range(2, len(self.alternatives[origin]) + 1)
            ),
            GRB.MAXIMIZE
        )

        self.model.update()

    def cartesian_cut_expr(self, combination):
        """Return the linear expression for a Cartesian no-good cut.

        combination must be ordered according to selected_order:

            (
                alternative_for_R1,
                alternative_for_R2,
                ...,
                alternative_for_Rp,
            )

        If the combination is infeasible, at least one of its
        selected alternatives must be removed from the corresponding
        R-set:

            sum_m z[m, a_m] <= p - 1
        """

        if len(combination) != self.p:
            raise ValueError(
                "Combination length must equal number of selected facilities."
            )

        terms = []

        for m, origin in enumerate(self.selected_order):

            alternative = tuple(combination[m])

            if alternative not in self.alt_to_idx[origin]:
                raise ValueError(
                    f"Alternative {alternative} not found for origin {origin}."
                )

            a_idx = self.alt_to_idx[origin][alternative]
            terms.append(self.z[m, a_idx])

        return gp.quicksum(terms)

    def add_cartesian_cut(self, combination):
        """Add a previously known Cartesian no-good cut as a regular constraint."""
        expr = self.cartesian_cut_expr(combination)
        self.model.addConstr(
            expr <= self.p - 1,
            name=f"cartesian_cut_{self.model.NumConstrs}"
        )

    def optimize(self, callback=None):
        """Optimize the master, optionally using a Gurobi callback."""
        if callback is None:
            self.model.optimize()
        else:
            self.model.Params.LazyConstraints = 1
            self.model.optimize(callback)
        return self.model.Status

    def get_current_rsets(self):
        """Return the R-sets selected by the current master solution."""

        if self.model.SolCount == 0:
            return None

        rsets = {}

        for m, origin in enumerate(self.selected_order):

            rsets[origin] = []

            for a_idx, alternative in self.idx_to_alt[origin].items():

                if self.z[m, a_idx].X > 0.5:
                    rsets[origin].append(alternative)

        return rsets

    def get_rset_sizes(self):
        """Return |R_m| for every original facility."""

        if self.model.SolCount == 0:
            return None

        return {
            origin: int(round(self.size[m].X))
            for m, origin in enumerate(self.selected_order)
        }

    def get_cartesian_size(self):
        """Return product_m |R_m| for the current solution."""

        sizes = self.get_rset_sizes()

        if sizes is None:
            return None

        value = 1
        for size in sizes.values():
            value *= size

        return value

    def get_objective_value(self):
        """Return the master objective value."""

        if self.model.SolCount == 0:
            return None

        return float(self.model.ObjVal)
