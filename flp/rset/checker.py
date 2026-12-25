"""Unified feasibility checker for one layout."""

from .assignment import exact_assignment_check
from .layout import normalize_layout
from .screening import capacity_necessary_check, greedy_assignment, objective_upper_bound


def check_layout(
    layout,
    P, C, revenue, F, c, gamma, location_factor, threshold, total_demand,
    capacity_dict=None, threads=4, nodefile_dir=None, verbose=False,
    assignment_model=None,
):
    """
    Staged feasibility screening:

        1. Capacity necessary condition
        2. Objective upper bound
        3. Greedy assignment
        4. Exact assignment only if necessary

    (A duplicate-facility check runs before stage 1.)

    Returns a dictionary containing the reason/method.
    """

    if capacity_dict is None:
        raise ValueError("capacity_dict must be provided.")

    # --------------------------------------------------------
    # Canonicalize
    # --------------------------------------------------------

    layout = normalize_layout(layout)

    # --------------------------------------------------------
    # 0. Duplicate facility check
    # --------------------------------------------------------

    facilities = [
        j for j, q in layout
    ]

    if len(facilities) != len(set(facilities)):

        return {
            "status": "infeasible",
            "reason": "duplicate_facility",
        }

    # --------------------------------------------------------
    # 1. Capacity necessary condition
    # --------------------------------------------------------

    if not capacity_necessary_check(
        layout,
        P,
        total_demand,
        capacity_dict,
    ):

        return {
            "status": "infeasible",
            "reason": "capacity",
        }

    # --------------------------------------------------------
    # 2. Objective upper bound
    # --------------------------------------------------------

    ub = objective_upper_bound(
        layout,
        P,
        C,
        revenue,
        F,
        c,
        gamma,
        total_demand,
        location_factor,
        capacity_dict,
    )

    if ub < threshold:
        return {
            "status": "infeasible",
            "reason": "objective_ub",
            "upper_bound": ub,
        }

    # --------------------------------------------------------
    # 3. Greedy assignment
    # --------------------------------------------------------

    greedy = greedy_assignment(
        layout,
        P,
        C,
        revenue,
        F,
        c,
        gamma,
        total_demand,
        location_factor,
        capacity_dict,
    )

    if (
        greedy is not None
        and greedy["objective"] >= threshold
    ):

        return {
            "status": "feasible",
            "method": "greedy",
            "objective": greedy["objective"],
            "assignment": greedy["assignment"],
            "upper_bound": ub,
        }

    # --------------------------------------------------------
    # 4. Exact assignment
    # --------------------------------------------------------

    exact = exact_assignment_check(
        layout,
        assignment_model=assignment_model,
    )

    if exact["feasible"]:

        return {
            "status": "feasible",
            "method": "exact",
            "objective": exact["objective"],
            "assignment": exact["assignment"],
            "upper_bound": ub,
        }

    return {
        "status": "infeasible",
        "reason": "exact",
        "upper_bound": ub,
    }
