"""Fixed candidate pools and (facility, capacity) alternatives."""

import numpy as np


def build_optimal_candidate_pools(
    C,
    selected,
    K=20,
    candidate_ids=None,
):
    """
    Build fixed K-nearest candidate pools around the ORIGINAL
    optimal solution.

    Important:
        The neighborhood is constructed only once.

        If facility j is replaced by facility k later,
        we NEVER search neighbors of k.

    Parameters
    ----------
    C : array-like
        Facility-to-facility OD matrix.

        C[i][j] = distance from facility i to facility j.

    selected : list
        Facility IDs in the optimal solution.

    K : int
        Number of nearest alternative facilities.

    candidate_ids : list or None
        Facility IDs corresponding to rows/columns of C.

        If None:
            candidate_ids = [0, 1, ..., n-1]

    Returns
    -------
    candidate_pools : dict

        Example:
        {
            96: [96, 102, 85, ...],
            524: [524, 530, 510, ...],
        }

        The first element is always the original optimal
        facility itself.
    """

    C = np.asarray(C, dtype=float)

    n = C.shape[0]

    if C.shape[1] != n:
        raise ValueError(
            "C must be a square facility-to-facility OD matrix."
        )

    if candidate_ids is None:
        candidate_ids = list(range(n))
    else:
        candidate_ids = list(candidate_ids)

    if len(candidate_ids) != n:
        raise ValueError(
            "len(candidate_ids) must equal C.shape[0]."
        )

    id_to_idx = {
        fid: idx
        for idx, fid in enumerate(candidate_ids)
    }

    idx_to_id = {
        idx: fid
        for idx, fid in enumerate(candidate_ids)
    }

    candidate_pools = {}

    for origin in selected:

        if origin not in id_to_idx:
            raise ValueError(
                f"Facility {origin} is not found in candidate_ids."
            )

        origin_idx = id_to_idx[origin]

        distances = C[origin_idx].copy()

        # ----------------------------------------------------
        # Exclude itself when searching nearest K
        # ----------------------------------------------------

        distances[origin_idx] = np.inf

        K_eff = min(K, n - 1)

        if K_eff > 0:

            nearest_idx = np.argpartition(
                distances,
                K_eff - 1
            )[:K_eff]

            # Sort by actual distance
            nearest_idx = nearest_idx[
                np.argsort(
                    distances[nearest_idx]
                )
            ]

            nearest_ids = [
                idx_to_id[idx]
                for idx in nearest_idx
            ]

        else:
            nearest_ids = []

        # ----------------------------------------------------
        # Include original optimal facility itself
        # ----------------------------------------------------

        candidate_pools[origin] = [
            origin
        ] + nearest_ids

    return candidate_pools


def build_fixed_alternatives(
    selected,
    capacity_level,
    candidate_pools,
    capacity_levels=None,
):
    """
    For every ORIGINAL optimal facility, construct all
    fixed (facility, capacity) alternatives.

    Example:

        alternatives[96] = [
            (96, "S"),
            (96, "M"),
            (96, "L"),
            (102, "S"),
            (102, "M"),
            (102, "L"),
            ...
        ]

    The order of the candidate pool is preserved:
        original facility first,
        then its K nearest facilities.
    """

    if capacity_levels is None:
        raise ValueError("capacity_levels must be provided.")

    alternatives = {}

    for origin in selected:

        alternatives[origin] = []

        for facility in candidate_pools[origin]:

            for q in capacity_levels:

                alternatives[origin].append(
                    (facility, q)
                )

    return alternatives
