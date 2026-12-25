"""Small Gurobi helpers shared by the models."""

import os

DEFAULT_NODEFILE_DIR = "./gurobi_nodefiles"
NODEFILE_START_GB = 2.0


def configure_nodefiles(model, nodefile_dir=None):
    """
    Write branch-and-bound nodes to disk once they exceed NODEFILE_START_GB,
    so that large searches do not exhaust RAM.
    """
    directory = nodefile_dir or DEFAULT_NODEFILE_DIR
    os.makedirs(directory, exist_ok=True)
    model.Params.NodefileDir = directory
    model.Params.NodefileStart = NODEFILE_START_GB
