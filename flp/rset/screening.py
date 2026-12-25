"""
Fast screening tests for a fixed layout: necessary capacity conditions, an objective upper bound, and a greedy assignment heuristic.
"""

import numpy as np


def capacity_necessary_check(
    layout,
    P,
    total_demand,
    capacity_dict=None,
):
    """
    Fast necessary capacity checks.

    Checks:
        1. total facility capacity >= total demand
        2. maximum individual demand <= maximum facility capacity

    These are necessary but NOT sufficient.
    """

    if capacity_dict is None:
        raise ValueError("capacity_dict must be provided.")

    total_capacity = sum(
        capacity_dict[q]
        for _, q in layout
    )

    if total_capacity < total_demand:
        return False

    max_demand = float(
        np.max(P)
    )

    max_capacity = max(
        capacity_dict[q]
        for _, q in layout
    )

    if max_demand > max_capacity:
        return False

    return True


def objective_upper_bound(
    layout,
    P,
    C,
    revenue,
    F,
    c,
    gamma,
    total_demand,
    location_factor,
    capacity_dict=None,
):
    """
    Calculate an optimistic upper bound for the objective.

    Objective:
        Revenue - FacilityCost - SocialCost

    Since every demand is assigned exactly once:

        Revenue = revenue * sum(P)

    For social cost, we ignore capacity restrictions and let every demand point choose its nearest selected facility.

    Therefore:

        social_cost_lower_bound <= true minimum social cost

    Hence:

        objective_upper_bound >= true optimal objective for this fixed (Y,Q).

    If:

        UB < threshold (Optimal obj value * alpha)

    then this layout can be safely rejected.
    """

    if capacity_dict is None:
        raise ValueError("capacity_dict must be provided.")

    facilities = [
        j for j, q in layout
    ]

    # --------------------------------------------------------
    # Revenue
    # --------------------------------------------------------

    revenue_value = (
        revenue * total_demand
    )

    # --------------------------------------------------------
    # Facility cost
    # --------------------------------------------------------

    facility_cost = 0.0

    for j, q in layout:

        facility_cost += (
            location_factor[j]
            *
            (
                F
                + c * capacity_dict[q] ** gamma
            )
        )

    # --------------------------------------------------------
    # Optimistic lower bound on social cost
    #
    # Ignore capacity constraints.
    # Every demand point goes to nearest selected facility.
    # --------------------------------------------------------

    social_cost_lb = 0.0

    for i in range(len(P)):

        min_distance = min(
            C[i][j]
            for j in facilities
        )

        social_cost_lb += (
            P[i] * min_distance
        )

    # --------------------------------------------------------
    # Objective UB
    # --------------------------------------------------------

    ub = (
        revenue_value
        - facility_cost
        - social_cost_lb
    )

    return ub


def greedy_assignment(
    layout,
    P,
    C,
    revenue,
    F,
    c,
    gamma,
    total_demand,
    location_factor,
    capacity_dict=None,
):
    """
    Greedy assignment for a FIXED (Y,Q) layout.

    This is NOT an optimization solver. It is only used as a fast feasibility/objective screening method.

    Demand is processed from large to small.

    Each demand is assigned to the nearest currently capacity-feasible facility.

    Returns None if greedy cannot construct an assignment.
    """

    if capacity_dict is None:
        raise ValueError("capacity_dict must be provided.")

    facilities = [
        j for j, q in layout
    ]

    remaining_capacity = {
        j: capacity_dict[q]
        for j, q in layout
    }

    assignment = {}

    social_cost = 0.0

    # --------------------------------------------------------
    # Largest demand first
    # --------------------------------------------------------

    demand_order = sorted(
        range(len(P)),
        key=lambda i: P[i],
        reverse=True,
    )

    for i in demand_order:

        feasible_facilities = [
            j
            for j in facilities
            if remaining_capacity[j] >= P[i]
        ]

        if not feasible_facilities:

            return None

        # Nearest currently feasible facility
        best_j = min(
            feasible_facilities,
            key=lambda j: C[i][j]
        )

        assignment[i] = best_j

        remaining_capacity[best_j] -= P[i]

        social_cost += (
            P[i] * C[i][best_j]
        )

    # --------------------------------------------------------
    # Objective
    # --------------------------------------------------------

    revenue_value = (
        revenue * total_demand
    )

    facility_cost = sum(
        location_factor[j]
        *
        (
            F
            + c * capacity_dict[q] ** gamma
        )
        for j, q in layout
    )

    objective = (
        revenue_value
        - facility_cost
        - social_cost
    )

    return {
        "assignment": assignment,
        "objective": objective,
        "social_cost": social_cost,
    }
