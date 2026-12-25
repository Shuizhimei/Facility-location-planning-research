"""Canonical representation of a facility layout."""


def normalize_layout(layout):
    """
    Convert layout into a canonical hashable representation.

    Layout:
        [(96, "M"), (524, "M"), ...]

    Canonical representation:
        ((96, "M"), (524, "M"), ...)
    """

    return tuple(
        sorted(
            (
                int(j),
                str(q)
            )
            for j, q in layout
        )
    )


def layout_to_dict(layout):
    """
    Convert canonical layout into:

        {facility: capacity_level}
    """

    return {
        j: q
        for j, q in layout
    }
