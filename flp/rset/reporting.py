"""Printing and saving of results."""

import pickle
from pathlib import Path


def print_rsets(rsets):

    print("\n")
    print("=" * 70)
    print("FINAL CARTESIAN R-SETS")
    print("=" * 70)

    for idx, (origin, rset) in enumerate(
        rsets.items(),
        start=1,
    ):

        print(
            f"\nR{idx} "
            f"(origin facility = {origin})"
        )

        print(
            f"Number of elements = {len(rset)}"
        )

        print("{")

        for pair in rset:
            print(
                f"    {pair}"
            )

        print("}")


def print_search_statistics(stats):

    print("\n")
    print("=" * 70)
    print("SEARCH STATISTICS")
    print("=" * 70)

    for key, value in stats.items():

        print(
            f"{key:25s}: {value}"
        )


def save_rsets_pkl(rsets, pkl_path):
    """Save R-sets to a pickle file for later analysis or visualization."""
    path = Path(pkl_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump(rsets, f, protocol=pickle.HIGHEST_PROTOCOL)
