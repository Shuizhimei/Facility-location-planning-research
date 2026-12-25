"""
Step 2: search for the maximum Cartesian R-set.

With --solution, the optimal solution and problem parameters are read from
the file written by solve_optimal.py. Without it, they come from the command
line, with the default 15 x 15 virtual instance as fallback.
"""

import argparse
import hashlib
import json
from pathlib import Path

from flp.common.cli import (
    DEFAULTS,
    ROOT,
    add_data_arguments,
    add_problem_arguments,
    add_solver_arguments,
    as_number,
    fill_defaults,
    parse_capacity,
)
from flp.common.data import data_hash, load_data
from flp.common.solution import Solution
from flp.rset import optimize_max_cartesian_rset

# Used only when --solution is not given.
SOLUTION_DEFAULTS = {
    "selected": [54, 123, 175],
    "selected_levels": ["S", "S", "S"],
    "optimal_obj": 28797.391757891895,
    "capacity": [("S", 450), ("L", 550)],
}


def build_parser():
    parser = argparse.ArgumentParser(
        description="Maximum Cartesian R-set search (capacitated).",
    )
    add_data_arguments(parser)
    add_problem_arguments(parser)

    sol = parser.add_argument_group(
        "optimal solution (use --solution, or give these by hand)"
    )
    sol.add_argument("--solution", type=Path,
                     help="JSON file written by solve_optimal.py")
    sol.add_argument("--selected", type=int, nargs="+",
                     help="0-based positions of the optimal facilities "
                          "(default: 54 123 175)")
    sol.add_argument("--selected-levels", nargs="+",
                     help="capacity level of each one (default: S S S)")
    sol.add_argument("--optimal-obj", type=float,
                     help="optimal objective value (default: 28797.39...)")
    sol.add_argument("--capacity", type=parse_capacity, nargs="+",
                     metavar="NAME=SIZE",
                     help="capacity levels (default: S=450 L=550)")

    rset = parser.add_argument_group("R-set")
    rset.add_argument("--alpha", type=float, default=88,
                      help="threshold as a percentage of the optimal "
                           "objective (default: 88)")
    rset.add_argument("-K", "--neighbors", type=int, default=20,
                      help="number of nearest alternative facilities "
                           "(default: 20)")

    search = add_solver_arguments(parser)
    search.add_argument("--min-cuts", type=int, default=2,
                        help="minimum cuts per batch")
    search.add_argument("--max-cuts", type=int, default=200,
                        help="maximum cuts per batch")
    search.add_argument("--batch-time-limit", type=float, default=120.0,
                        help="seconds per batch")
    search.add_argument("--max-iterations", type=int, default=None,
                        help="stop after this many incumbents")
    search.add_argument("--master-method", type=int, default=6,
                        help="Gurobi Method for the master model (6 = PDHG)")
    search.add_argument("--verbose", action="store_true",
                        help="show the Gurobi log of the master model")

    out = parser.add_argument_group("checkpoint and output")
    out.add_argument("--db-dir", type=Path, default=ROOT / "results/db")
    out.add_argument("--db-path", type=Path, default=None,
                     help="use this database file instead of the generated name")
    out.add_argument("--db-commit-every", type=int, default=1000)
    out.add_argument("--no-resume", action="store_true",
                     help="delete the existing database and start over")
    out.add_argument("--output-dir", type=Path, default=ROOT / "results/rsets",
                     help="directory for the R-set pickle file")
    return parser


def apply_solution(parser, args):
    """Fill the problem settings from --solution, or from the defaults."""
    if args.solution is None:
        fill_defaults(args, {**DEFAULTS, **SOLUTION_DEFAULTS})
        return None

    given = [
        "--" + key.replace("_", "-")
        for key in (*DEFAULTS, *SOLUTION_DEFAULTS)
        if getattr(args, key) is not None
    ]
    if given:
        parser.error(f"{', '.join(given)} cannot be used with --solution; "
                     "the values come from the solution file")

    solution = Solution.load(args.solution)
    for key, value in solution.parameters.items():
        setattr(args, key, value)
    args.selected = solution.selected
    args.selected_levels = solution.selected_levels
    args.optimal_obj = solution.objective
    args.capacity = list(solution.capacity.items())
    return solution


def run_name(args, capacity, C, P):
    """
    File name stem for the database and pickle files.

    The hash covers every input that affects feasibility, so a run with
    different settings never reuses another run's cached results or cuts.
    """
    problem = [
        C, P, args.selected, args.selected_levels, args.optimal_obj,
        list(capacity.items()),
        *(as_number(v) for v in (args.revenue, args.fixed_cost,
                                 args.unit_cost, args.gamma, args.alpha)),
        args.neighbors,
    ]
    digest = hashlib.sha256(json.dumps(problem).encode()).hexdigest()[:8]
    suffix = "_".join(f"{level}{size}" for level, size in capacity.items())
    return (
        f"rset_alpha{args.alpha:g}_K{args.neighbors}_p{len(args.selected)}"
        f"_c{args.unit_cost:g}_{suffix}_{digest}"
    )


def main():
    parser = build_parser()
    args = parser.parse_args()
    solution = apply_solution(parser, args)

    capacity = dict(args.capacity)
    if len(args.selected_levels) != len(args.selected):
        parser.error("--selected and --selected-levels must have the same length")
    unknown = set(args.selected_levels) - set(capacity)
    if unknown:
        parser.error(f"levels not defined in --capacity: {sorted(unknown)}")

    C, P = load_data(
        args.od_matrix, args.demand, args.distance_scale, args.demand_scale
    )
    if solution is not None and solution.data_hash != data_hash(C, P):
        parser.error("the input data differs from the data used for --solution")
    if any(not 0 <= j < len(C) for j in args.selected):
        parser.error(f"--selected must be between 0 and {len(C) - 1}")

    threshold = args.optimal_obj * args.alpha / 100
    name = run_name(args, capacity, C, P)
    db_path = args.db_path or args.db_dir / f"{name}.db"
    pkl_path = args.output_dir / f"{name}.pkl"
    db_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"p = {len(args.selected)}")
    print(f"K = {args.neighbors}")
    print(f"c = {args.unit_cost:g}")
    print(f"Alpha = {args.alpha:g}%")
    print("Capacity = " + ", ".join(f"{k}{v}" for k, v in capacity.items()))
    print(f"Optimal objective = {args.optimal_obj:.6f}")
    print(f"Objective threshold = {threshold:.6f}")
    print(f"Database = {db_path}")

    _, visited_layouts, _, _ = optimize_max_cartesian_rset(
        selected=args.selected,
        capacity_level=dict(zip(args.selected, args.selected_levels)),
        C=C,
        P=P,
        revenue=args.revenue,
        F=args.fixed_cost,
        c=args.unit_cost,
        gamma=args.gamma,
        location_factor=[1] * len(C),
        threshold=threshold,
        K=args.neighbors,
        capacity_dict=capacity,
        capacity_levels=list(capacity),
        threads=args.threads,
        nodefile_dir=args.nodefile_dir,
        verbose=args.verbose,
        max_iterations=args.max_iterations,
        db_path=str(db_path),
        db_commit_every=args.db_commit_every,
        resume=not args.no_resume,
        min_cuts_per_batch=args.min_cuts,
        max_cuts_per_batch=args.max_cuts,
        batch_time_limit=args.batch_time_limit,
        rsets_pkl_path=pkl_path,
        master_method=args.master_method,
        pdhg_gpu=args.pdhg_gpu,
    )
    visited_layouts.close()


if __name__ == "__main__":
    main()
