"""Top-level search for the maximum Cartesian R-set."""

import os

import numpy as np
from gurobipy import GRB

from .assignment import PersistentAllFacilityAssignmentModel
from .candidates import build_fixed_alternatives, build_optimal_candidate_pools
from .checker import check_layout
from .database import PersistentSearchDB
from .lazy_callback import LazyFeasibilityCallback
from .master import RSetMasterModel
from .reporting import print_rsets, save_rsets_pkl


def optimize_max_cartesian_rset(
    selected,
    capacity_level,
    C,
    P,
    revenue,
    F,
    c,
    gamma,
    location_factor,
    threshold,
    K=20,
    candidate_ids=None,
    capacity_dict=None,
    capacity_levels=None,
    threads=4,
    nodefile_dir=None,
    verbose=False,
    max_iterations=None,
    print_every_iteration=True,
    db_path="rset_search.db",
    db_commit_every=1000,
    resume=True,
    min_cuts_per_batch=2,
    max_cuts_per_batch=10,
    batch_time_limit=60.0,
    rsets_pkl_path=None,
    master_method=6,
    pdhg_gpu=1,
):
    """
    Optimization-based maximum Cartesian R-set search.

    ---------------------------------------------------------------
    Core idea
    ---------------------------------------------------------------

    1. Build the fixed K-nearest candidate pool ONLY around the
       ORIGINAL optimal facilities.

    2. Generate fixed (facility, capacity) alternatives.

    3. Gurobi selects which alternatives belong to each R-set.

    4. The master objective maximizes

           product_m |R_m|

       through the equivalent objective

           sum_m log(|R_m|).

    5. At each integer master incumbent, the selected Cartesian product
       is checked using the existing check_layout() function.

    6. Infeasible Cartesian combinations are added through Gurobi's
       MIPSOL callback as lazy constraints (see lazy_callback.py):

           sum_m z[m,a_m] <= p - 1

       The master is solved in one branch-and-bound run.

    7. The lazy separator must exhaust the incumbent Cartesian product
       before it is accepted as feasible. Optimality is certified only
       when Gurobi terminates with GRB.OPTIMAL.

    -------
    Returns
    -------
    rsets
        Dict {original_facility: [(facility, capacity), ...]}

    visited_layouts
        PersistentSearchDB instance storing checked (Y,Q) layouts on disk.
        It can be reused in a later run for checkpoint/resume.

    stats
        Search statistics.

    master
        The final RSetMasterModel instance.
    """

    if capacity_dict is None:
        raise ValueError("capacity_dict must be provided.")

    if capacity_levels is None:
        capacity_levels = list(capacity_dict)

    selected_order = list(selected)

    if min_cuts_per_batch < 1:
        raise ValueError("min_cuts_per_batch must be >= 1.")
    if max_cuts_per_batch < min_cuts_per_batch:
        raise ValueError("max_cuts_per_batch must be >= min_cuts_per_batch.")
    if batch_time_limit <= 0:
        raise ValueError("batch_time_limit must be > 0.")

    if len(selected_order) == 0:
        raise ValueError("selected must contain at least one facility.")

    if len(set(selected_order)) != len(selected_order):
        raise ValueError("selected contains duplicate facilities.")

    DEMAND_SUM = float(np.sum(P))
    # ============================================================
    # 1. Fixed candidate pool
    # ============================================================

    candidate_pools = build_optimal_candidate_pools(
        C=C,
        selected=selected_order,
        K=K,
        candidate_ids=candidate_ids,
    )

    # ============================================================
    # 2. Fixed (facility, capacity) alternatives
    # ============================================================

    alternatives = build_fixed_alternatives(
        selected=selected_order,
        capacity_level=capacity_level,
        candidate_pools=candidate_pools,
        capacity_levels=capacity_levels,
    )

    # ============================================================
    # 3. Persistent assignment model
    # ============================================================

    search_facilities = set(selected_order)

    for origin in selected_order:
        for alternative in alternatives[origin]:
            search_facilities.add(alternative[0])

    assignment_model = PersistentAllFacilityAssignmentModel(
        candidate_facilities=search_facilities,
        P=P,
        C=C,
        revenue=revenue,
        F=F,
        c=c,
        gamma=gamma,
        location_factor=location_factor,
        threshold=threshold,
        total_demand=DEMAND_SUM,
        capacity_dict=capacity_dict,
        threads=threads,
        nodefile_dir=nodefile_dir,
        verbose=False,
    )

    # ============================================================
    # 4. Persistent memoization / checkpoint database
    # ============================================================

    if not resume and os.path.exists(db_path):
        # Start a clean search only when explicitly requested.
        # Remove the SQLite sidecar files as well when WAL is active.
        for path in (db_path, db_path + "-wal", db_path + "-shm"):
            if os.path.exists(path):
                os.remove(path)

    visited_layouts = PersistentSearchDB(
        db_path=db_path,
        commit_every=db_commit_every,
    )

    # ============================================================
    # 5. Statistics
    # ============================================================

    stats = {
        "master_iterations": 0,
        "cartesian_cuts_added": 0,
        "cut_batches": 0,
        "batch_search_seconds": [],
        "batch_cuts_found": [],
        "cartesian_combinations_examined": 0,
        "infeasible_cartesian_combinations": 0,
        "total_layout_checks": 0,
        "cache_hits": 0,
        "master_status": None,
        "master_objective": None,
        "cartesian_rset_size": None,
        "candidate_pool_K": K,
        "candidate_pool_sizes": {
            origin: len(candidate_pools[origin])
            for origin in selected_order
        },
        "alternative_sizes": {
            origin: len(alternatives[origin])
            for origin in selected_order
        },
        "database_path": os.path.abspath(db_path),
        "visited_layouts_persisted": visited_layouts.count_visited(),
        "failed_layouts_persisted": visited_layouts.count_failed(),
        "resumed": bool(resume),
    }

    # ============================================================
    # 6. Build master
    # ============================================================

    master = RSetMasterModel(
        alternatives=alternatives,
        selected_order=selected_order,
        capacity_level=capacity_level,
        threads=threads,
        nodefile_dir=nodefile_dir,
        verbose=verbose,
        method=master_method,
        pdhg_gpu=pdhg_gpu,
    )

    # ============================================================
    # 6b. Restore all previously generated Cartesian cuts
    # ============================================================

    restored_cuts = 0

    for combination, failed_reason in (
        visited_layouts.iter_failed_combinations()
    ):

        # The combination was stored in the same order as
        # selected_order, so it can be directly used by the Master.
        if len(combination) != len(selected_order):
            print(
                "WARNING: invalid stored combination length:",
                combination
            )
            continue

        try:
            master.add_cartesian_cut(combination)
            restored_cuts += 1

        except ValueError as e:
            print(
                "WARNING: failed to restore Cartesian cut:"
            )
            print(
                "    combination =",
                combination
            )
            print(
                "    reason =",
                failed_reason
            )
            print(
                "    error =",
                e
            )

    stats["cartesian_cuts_restored"] = restored_cuts

    if restored_cuts > 0:
        print(
            f"Restored {restored_cuts:,} Cartesian cuts "
            f"from {db_path}"
        )
        stats["master_iterations"]=restored_cuts

    # ============================================================
    # 7. Feasibility checker closure
    # ============================================================

    def _check_layout(layout):
        return check_layout(
            layout=layout,
            P=P,
            C=C,
            revenue=revenue,
            F=F,
            c=c,
            gamma=gamma,
            location_factor=location_factor,
            threshold=threshold,
            total_demand=DEMAND_SUM,
            capacity_dict=capacity_dict,
            threads=threads,
            nodefile_dir=nodefile_dir,
            verbose=verbose,
            assignment_model=assignment_model,
        )

    # ============================================================

    # ============================================================
    # 8. One branch-and-bound run with lazy constraints
    # ============================================================

    callback = LazyFeasibilityCallback(
        master=master,
        check_layout_func=_check_layout,
        visited_layouts=visited_layouts,
        stats=stats,
        min_cuts_per_batch=min_cuts_per_batch,
        max_cuts_per_batch=max_cuts_per_batch,
        batch_time_limit=batch_time_limit,
        max_iterations=max_iterations,
        print_every_iteration=print_every_iteration,
    )

    status = master.optimize(callback=callback)
    stats["master_status"] = status
    stats["lazy_callback_mipsol_calls"] = callback.mipsol_calls
    stats["terminated_by_iteration_limit"] = callback.terminated_by_limit

    if status == GRB.INFEASIBLE:
        print("R-set master problem became infeasible.")
    elif status not in (GRB.OPTIMAL, GRB.SUBOPTIMAL, GRB.TIME_LIMIT, GRB.INTERRUPTED):
        print(f"R-set master stopped with Gurobi status {status}.")

    if status == GRB.OPTIMAL:
        print("\n" + "=" * 78)
        print("MAXIMUM CARTESIAN R-SET FOUND")
        print("=" * 78)
        print("Gurobi proved the master optimum with lazy feasibility cuts.")
    elif callback.terminated_by_limit:
        print("Stopped by max_iterations callback limit; optimality is not guaranteed.")

    # ============================================================
    # 9. Final output
    # ============================================================

    final_rsets = master.get_current_rsets()

    if final_rsets is not None:
        stats["master_objective"] = master.get_objective_value()
        stats["cartesian_rset_size"] = master.get_cartesian_size()

    print("\n" + "=" * 78)
    print("FINAL MAX-CARTESIAN R-SET SUMMARY")
    print("=" * 78)

    if final_rsets is None:
        print("No master solution available.")
    else:
        for idx, origin in enumerate(selected_order, start=1):
            print(
                f"R{idx} (origin={origin}): "
                f"{len(final_rsets[origin])} elements"
            )

        print(
            f"Cartesian R-set size = "
            f"{master.get_cartesian_size():,}"
        )

    visited_layouts.commit()
    stats["visited_layouts_persisted"] = visited_layouts.count_visited()
    stats["failed_layouts_persisted"] = visited_layouts.count_failed()

    print("\nStatistics:")
    for key, value in stats.items():
        print(f"    {key:40s}: {value}")

    if final_rsets is not None:
        print_rsets(final_rsets)

    if rsets_pkl_path is not None:
        save_rsets_pkl(final_rsets, rsets_pkl_path)

    return (
        final_rsets,
        visited_layouts,
        stats,
        master,
    )
