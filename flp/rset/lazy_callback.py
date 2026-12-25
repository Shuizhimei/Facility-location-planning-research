"""Gurobi MIPSOL callback that separates infeasible combinations lazily."""

import math

from gurobipy import GRB

from .separation import check_cartesian_product_for_infeasibility


class LazyFeasibilityCallback:
    """
    At each integer incumbent of the master model, search its Cartesian
    product for infeasible combinations and reject them with cbLazy().
    """

    def __init__(
        self,
        master,
        check_layout_func,
        visited_layouts,
        stats,
        min_cuts_per_batch=2,
        max_cuts_per_batch=10,
        batch_time_limit=60.0,
        max_iterations=None,
        print_every_iteration=True,
    ):
        self.master = master
        self.check_layout_func = check_layout_func
        self.visited_layouts = visited_layouts
        self.stats = stats
        self.min_cuts_per_batch = min_cuts_per_batch
        self.max_cuts_per_batch = max_cuts_per_batch
        self.batch_time_limit = batch_time_limit
        self.max_iterations = max_iterations
        self.print_every_iteration = print_every_iteration

        self.mipsol_calls = 0
        self.terminated_by_limit = False

    def __call__(self, model, where):
        if where != GRB.Callback.MIPSOL:
            return

        self.mipsol_calls += 1
        self.stats["master_iterations"] = self.mipsol_calls

        rsets = self._read_incumbent(model)
        master_obj = float(model.cbGet(GRB.Callback.MIPSOL_OBJ))

        self.stats["master_objective"] = master_obj
        self.stats["cartesian_rset_size"] = math.prod(
            len(items) for items in rsets.values()
        )

        if self.print_every_iteration:
            self._print_incumbent(rsets, master_obj)

        infeasible_batch, elapsed = check_cartesian_product_for_infeasibility(
            rsets=rsets,
            selected_order=self.master.selected_order,
            check_layout_func=self.check_layout_func,
            visited_layouts=self.visited_layouts,
            stats=self.stats,
            min_cuts_per_batch=self.min_cuts_per_batch,
            max_cuts_per_batch=self.max_cuts_per_batch,
            batch_time_limit=self.batch_time_limit,
        )
        self.stats["batch_search_seconds"].append(elapsed)
        self.stats["batch_cuts_found"].append(len(infeasible_batch))

        if infeasible_batch:
            self._add_lazy_cuts(model, infeasible_batch, elapsed)
        else:
            # The entire Cartesian product was exhausted and found feasible.
            self.stats["last_incumbent_cartesian_feasible"] = True
            if self.print_every_iteration:
                print("All Cartesian combinations of this incumbent are feasible.")

        # Safeguard: limit on the number of incumbent separations. Stopping
        # here means optimality is not proven.
        if (
            self.max_iterations is not None
            and self.mipsol_calls >= self.max_iterations
        ):
            self.terminated_by_limit = True
            model.terminate()

    def _read_incumbent(self, model):
        """Read the incumbent R-sets from the callback solution values."""
        master = self.master
        rsets = {}
        for m, origin in enumerate(master.selected_order):
            rsets[origin] = [
                alternative
                for a_idx, alternative in master.idx_to_alt[origin].items()
                if model.cbGetSolution(master.z[m, a_idx]) > 0.5
            ]
        return rsets

    def _print_incumbent(self, rsets, master_obj):
        print("\n" + "=" * 78)
        print(f"R-SET MASTER INCUMBENT {self.mipsol_calls}")
        print("=" * 78)
        print(f"Master objective (sum log |R_m|) = {master_obj:.8f}")
        print(
            "Current Cartesian R-set size       = "
            f"{self.stats['cartesian_rset_size']:,}"
        )
        print("Current R-set sizes:")
        for idx, origin in enumerate(self.master.selected_order, start=1):
            print(f"    R{idx} (origin={origin}) = {len(rsets[origin])}")

    def _add_lazy_cuts(self, model, infeasible_batch, elapsed):
        self.stats["cut_batches"] += 1
        if self.print_every_iteration:
            print(
                f"Found {len(infeasible_batch)} infeasible combinations "
                f"in {elapsed:.1f}s; adding lazy cuts."
            )

        for combination, layout, result in infeasible_batch:
            reason = result.get("reason", result.get("status", "unknown"))
            self.visited_layouts.add_failed_layout(
                layout=layout,
                combination=combination,
                reason=reason,
            )
            # Constraints inside a callback must be added with cbLazy().
            # The cut is globally valid: this exact combination is infeasible.
            model.cbLazy(
                self.master.cartesian_cut_expr(combination) <= self.master.p - 1
            )
            self.stats["cartesian_cuts_added"] += 1
            if self.print_every_iteration:
                print("  Lazy cut for combination:", combination)
