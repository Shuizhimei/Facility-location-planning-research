"""
Step 1: solve for the optimal solution.

Capacities are either given (--capacity) or chosen by the model from a list
of candidates (--capacity-candidates or --candidate-range, the default).
The result is written to a JSON file that run_rset.py reads.
"""

import argparse
from pathlib import Path

from flp.common.cli import (
    ROOT,
    add_data_arguments,
    add_problem_arguments,
    add_solver_arguments,
    as_number,
    fill_defaults,
    parse_capacity,
)
from flp.common.data import data_hash, load_data
from flp.optimal import solve_with_candidate_capacities, solve_with_fixed_capacity


def build_parser():
    parser = argparse.ArgumentParser(
        description="Solve the capacitated facility location problem.",
    )
    add_data_arguments(parser)
    add_problem_arguments(parser)

    model = parser.add_argument_group("facilities and capacity")
    model.add_argument("-p", "--num-facilities", type=int, default=3,
                       help="number of facilities to open (default: 3)")
    mode = model.add_mutually_exclusive_group()
    mode.add_argument("--capacity", type=parse_capacity, nargs="+",
                      metavar="NAME=SIZE",
                      help="mode 1: given capacity levels, e.g. S=350 L=550")
    mode.add_argument("--capacity-candidates", type=float, nargs="+",
                      metavar="SIZE",
                      help="mode 2: choose S and L from these values")
    mode.add_argument("--candidate-range", type=int, nargs=3,
                      metavar=("START", "STOP", "STEP"),
                      help="mode 2: choose S and L from START..STOP inclusive "
                           "(default: 50, total demand, 50)")

    solver = add_solver_arguments(parser)
    solver.add_argument("--method", type=int, default=6,
                        help="Gurobi Method (default: 6 = PDHG)")
    solver.add_argument("--mip-gap", type=float, default=None,
                        help="relative MIP gap (default: Gurobi's 1e-4)")
    solver.add_argument("--quiet", action="store_true", help="hide the Gurobi log")

    parser.add_argument("--output", type=Path,
                        default=ROOT / "results/solutions/optimal.json",
                        help="solution file (default: results/solutions/optimal.json)")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    fill_defaults(args)

    C, P = load_data(
        args.od_matrix, args.demand, args.distance_scale, args.demand_scale
    )
    p = args.num_facilities
    if not 1 <= p <= len(C[0]):
        parser.error(f"-p must be between 1 and {len(C[0])}")

    common = dict(
        P=P, C=C, p=p,
        revenue=args.revenue, F=args.fixed_cost, c=args.unit_cost,
        gamma=args.gamma, location_factor=[1] * len(C[0]),
        verbose=not args.quiet, threads=args.threads, method=args.method,
        pdhg_gpu=args.pdhg_gpu, nodefile_dir=args.nodefile_dir,
        mip_gap=args.mip_gap,
    )

    if args.capacity:
        solution = solve_with_fixed_capacity(
            capacity=dict(args.capacity), **common
        )
    else:
        candidates = args.capacity_candidates
        if candidates is None:
            start, stop, step = args.candidate_range or (50, int(sum(P)), 50)
            candidates = range(start, stop + 1, step)
        solution = solve_with_candidate_capacities(
            candidates=candidates, **common
        )

    solution.parameters = {
        key: as_number(getattr(args, key))
        for key in ("distance_scale", "demand_scale", "revenue",
                    "fixed_cost", "unit_cost", "gamma")
    }
    solution.data_hash = data_hash(C, P)
    solution.save(args.output)

    print("\n========== Optimization Results ==========")
    print("Capacity:", solution.capacity)
    print("Selected facilities:", solution.selected)
    print("Capacity levels:", solution.selected_levels)
    print("Revenue:", solution.revenue_value)
    print("Facility cost:", solution.facility_cost)
    print("Social cost:", solution.social_cost)
    print("Objective:", solution.objective)
    print("MIP gap:", solution.mip_gap)
    print("Saved to:", args.output)


if __name__ == "__main__":
    main()
