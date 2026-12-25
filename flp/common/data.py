"""Input data loading."""

import hashlib
import json

import pandas as pd


def load_data(od_path, demand_path, distance_scale, demand_scale):
    """
    Return the scaled distance matrix C and demand vector P.

    Demand rows are matched to the OD matrix by index, so the two files do
    not need to be in the same order.
    """
    od_df = pd.read_csv(od_path, index_col=0)
    demand_df = pd.read_csv(demand_path, index_col=0)

    if od_df.shape[0] != od_df.shape[1]:
        raise ValueError(f"OD matrix must be square, got {od_df.shape}.")

    demand = demand_df.reindex(od_df.index)["demand"]
    if demand.isna().any():
        raise ValueError("Some OD matrix rows have no demand value.")

    C = [[d * distance_scale for d in row] for row in od_df.to_numpy().tolist()]
    P = (demand / demand_scale).tolist()
    return C, P


def data_hash(C, P):
    """Fingerprint of the scaled input data."""
    return hashlib.sha256(json.dumps([C, P]).encode()).hexdigest()
