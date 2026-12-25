# Facility location planning with flexibility

This project solves a profit-based capacitated facility location problem and then finds near-optimal alternatives around the optimal solution.

1. **Optimal solution** (`solve_optimal.py`): choose `p` facility locations, their capacity levels and the demand assignment that maximize revenue - facility cost - social (distance) cost.
2. **R-set search** (`run_rset.py`): for each selected facility, find a set of (facility, capacity) alternatives such that **every** combination taken from these sets keeps the objective at or above `alpha`% of the optimum. The number of combinations is maximized.

## Structure

```
solve_optimal.py           step 1 entry point
run_rset.py                step 2 entry point
flp/
  common/
    data.py                input data loading
    cli.py                 shared command-line options and defaults
    solution.py            optimal solution file
    solver_utils.py        shared Gurobi settings
  optimal/
    fixed_capacity.py      model with given capacities
    candidate_capacity.py  model that chooses capacity values from a candidate list
    common.py              shared variables, constraints and solving
  rset/
    optimizer.py           top-level search
    master.py              master mixed integer linear programming 
    lazy_callback.py       lazy-constraint callback
    separation.py          search for infeasible combinations
    checker.py             staged feasibility check of one layout
    screening.py           capacity check, objective bound, greedy assignment
    assignment.py          exact demand assignment model
    candidates.py          K-nearest candidate pools and alternatives development
    database.py            SQLite checkpoint and cache
    layout.py              canonical layout representation
    reporting.py           print and pickle output
virtual_data/              input data (see virtual_data/README.md)
results/                   solutions, checkpoints and R-sets
```

## Requirements

- Python 3.9+
- Gurobi 13.0+ with a valid license (PDHG with GPU settings is the default)

```bash
pip install -r requirements.txt
```

## Quick start

```bash
python solve_optimal.py
python run_rset.py --solution results/solutions/optimal.json
```

## Step 1: optimal solution

Choose one of two ways to set the capacities:

```bash
# Mode 1: given capacities (any number of named levels)
python solve_optimal.py --capacity S=350 L=550

# Mode 2: the model picks S and L from a candidate list (L >= S)
python solve_optimal.py --capacity-candidates 350 450 550 650
python solve_optimal.py --candidate-range 50 1200 50
```

Without any of these, mode 2 is used with 50, 100, ... up to the total (scaled) demand. 



## Step 2: R-set search

```bash
python run_rset.py --solution results/solutions/optimal.json --alpha 90 -K 20
```

With `--solution`, the facilities, capacities, optimal objective, costs and data scaling come from the file, so they cannot also be set by hand. Use the same input data as in step 1.

A solution can also be given by hand:

```bash
python run_rset.py --selected 54 123 175 --selected-levels S S S --capacity S=450 L=550 --optimal-obj 28797.391757891895 --alpha 90 -K 20
```
## Other examples

<details>
<summary>Run without GPU</summary>

```bash
python solve_optimal.py --pdhg-gpu 0
python run_rset.py --solution results/solutions/optimal.json --pdhg-gpu 0
```

</details>

## Notes

- Facilities are identified by their 0-based row/column position.
- Progress is saved in `results/db/`. A rerun with the same settings resumes from it. Use `--db-path` to resume a specific database, and `--no-resume` to start over.
