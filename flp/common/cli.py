"""Command-line options shared by the two entry points."""

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# Problem parameters. Both scripts use these values when not given.
DEFAULTS = {
    "distance_scale": 0.01,
    "demand_scale": 1000.0,
    "revenue": 50,
    "fixed_cost": 3000,
    "unit_cost": 10,
    "gamma": 0.8,
}


def as_number(value):
    """Turn integral floats into int, so that 50 and 50.0 are written alike."""
    value = float(value)
    return int(value) if value.is_integer() else value


def parse_capacity(text):
    """Parse one capacity level written as NAME=SIZE, e.g. S=450."""
    name, sep, size = text.partition("=")
    # ':' and '|' are reserved by the layout keys stored in the database.
    if not sep or not name or ":" in name or "|" in name:
        raise argparse.ArgumentTypeError(f"expected NAME=SIZE, got '{text}'")
    try:
        value = as_number(size)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid capacity size in '{text}'")
    if value <= 0:
        raise argparse.ArgumentTypeError(f"capacity must be positive: '{text}'")
    return name, value


def add_data_arguments(parser):
    group = parser.add_argument_group("input data")
    group.add_argument("--od-matrix", type=Path,
                       default=ROOT / "virtual_data/odmatrix.csv",
                       help="square OD matrix CSV (first column is the index)")
    group.add_argument("--demand", type=Path,
                       default=ROOT / "virtual_data/demand_centroid.csv",
                       help="demand CSV with a 'demand' column")


def add_problem_arguments(parser):
    """
    Scaling and cost parameters. They default to None so that a script can
    tell whether the user set them; see fill_defaults().
    """
    group = parser.add_argument_group("problem parameters")
    helps = {
        "distance_scale": "multiplier applied to OD distances",
        "demand_scale": "divisor applied to demand",
        "revenue": "revenue per unit of demand",
        "fixed_cost": "fixed facility cost F",
        "unit_cost": "capacity cost coefficient c",
        "gamma": "capacity cost exponent",
    }
    for key, text in helps.items():
        group.add_argument(
            "--" + key.replace("_", "-"), type=float,
            help=f"{text} (default: {DEFAULTS[key]})",
        )


def fill_defaults(args, defaults=DEFAULTS):
    """Replace unset (None) options with their default values."""
    for key, value in defaults.items():
        if getattr(args, key) is None:
            setattr(args, key, value)


def add_solver_arguments(parser):
    group = parser.add_argument_group("solver")
    group.add_argument("--threads", type=int, default=4, help="Gurobi threads")
    group.add_argument("--pdhg-gpu", type=int, choices=[0, 1], default=1, help="Gurobi PDHGGPU (default: 1)")
    group.add_argument("--nodefile-dir", default=None,
                       help="Gurobi node file directory (default: ./gurobi_nodefiles)")
    return group
