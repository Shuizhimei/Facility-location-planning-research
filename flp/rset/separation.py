"""
Search a Cartesian product for infeasible combinations, visiting the most "critical" combinations (those appearing in earlier cuts) first.
"""

import heapq
import time

from .layout import normalize_layout


def _build_alternative_criticality(visited_layouts):
    """
    Build the criticality of each (facility, capacity) alternative from
    previously discovered infeasible Cartesian combinations.

    Criticality is defined as the number of previously generated
    Cartesian cuts that contain the alternative.

    A larger value means that the alternative has participated in more
    infeasible combinations and is therefore treated as more critical
    during the next Cartesian-product traversal.
    """
    criticality = {}

    for failed_layout, _reason in visited_layouts.iter_failed_combinations():
        for alternative in failed_layout:
            alternative = (int(alternative[0]), str(alternative[1]))
            criticality[alternative] = criticality.get(alternative, 0) + 1

    return criticality


def _cartesian_combination_risk_score(
    combination,
    alternative_criticality,
):
    """
    Alternative-criticality-only score for a Cartesian combination.

    For a Cartesian cut

        sum_m z[m, a_m] <= p - 1,

    at least one alternative in the combination must be removed.
    Therefore, a useful combination for cut generation should contain
    alternatives that are individually critical.

    The score is the minimum criticality among the alternatives in the
    combination.
    """
    if not combination:
        return 0

    return min(
        alternative_criticality.get(
            (int(facility_id), str(capacity_level)),
            0,
        )
        for facility_id, capacity_level in combination
    )

def check_cartesian_product_for_infeasibility(
    rsets, selected_order, check_layout_func, visited_layouts, stats,
    min_cuts_per_batch=2, max_cuts_per_batch=10, batch_time_limit=60.0,
):
    """Collect infeasible combinations from one fixed Cartesian product.

    Stop when the time budget is reached after collecting at least the
    minimum number of cuts, when the maximum batch size is reached, or
    when the Cartesian product is exhausted. A single layout check cannot
    be interrupted, so elapsed time can exceed the limit by one check.
    """
    current_sets = [rsets[origin] for origin in selected_order]
    if any(len(items) == 0 for items in current_sets):
        return [], 0.0

    dimensions = len(current_sets)
    alternative_criticality = _build_alternative_criticality(visited_layouts)

    def combination_score(combination):
        return _cartesian_combination_risk_score(
            combination, alternative_criticality
        )

    initial_indices = tuple(0 for _ in range(dimensions))
    initial_combination = tuple(current_sets[m][0] for m in range(dimensions))
    heap = [(-combination_score(initial_combination), initial_indices)]
    frontier_visited = {initial_indices}
    found_infeasible = []
    search_start = time.perf_counter()

    while heap:
        _, indices = heapq.heappop(heap)
        combination = tuple(current_sets[m][indices[m]] for m in range(dimensions))
        stats["cartesian_combinations_examined"] += 1
        layout = normalize_layout(combination)

        result = visited_layouts.get(layout)
        if result is not None:
            stats["cache_hits"] += 1
        else:
            result = check_layout_func(layout)
            visited_layouts.add(layout, result)
            stats["total_layout_checks"] += 1

        if result.get("status") != "feasible":
            stats["infeasible_cartesian_combinations"] += 1
            found_infeasible.append((combination, layout, result))

        # Continue traversal even after finding an infeasible combination.
        for m in range(dimensions):
            next_idx = indices[m] + 1
            if next_idx >= len(current_sets[m]):
                continue
            next_indices = list(indices)
            next_indices[m] = next_idx
            next_indices = tuple(next_indices)
            if next_indices in frontier_visited:
                continue
            frontier_visited.add(next_indices)
            next_combination = tuple(
                current_sets[k][next_indices[k]] for k in range(dimensions)
            )
            heapq.heappush(
                heap, (-combination_score(next_combination), next_indices)
            )

        elapsed = time.perf_counter() - search_start
        if len(found_infeasible) >= max_cuts_per_batch:
            break
        if len(found_infeasible) >= min_cuts_per_batch and elapsed >= batch_time_limit:
            break

    return found_infeasible, time.perf_counter() - search_start
