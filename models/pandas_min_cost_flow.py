"""Minimum cost flow with data from CSV files (pandas_min_cost_flow/min_cost_flow.ipynb, min_cost_flow.py).

A negative bound in arcs.csv means that the arc has no such bound.
"""

from pathlib import Path

import gamspy as gp
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data" / "pandas_min_cost_flow"


def solve():
    nodes = pd.read_csv(DATA / "nodes.csv")
    arcs = pd.read_csv(DATA / "arcs.csv")

    m = gp.Container()
    n = gp.Set(m, "n", records=nodes["Node"], description="nodes")
    i, j = gp.Alias(m, "i", n), gp.Alias(m, "j", n)
    arc = gp.Set(m, "arc", domain=[n, n], records=arcs[["Start", "End"]])
    imbalance = gp.Parameter(m, "imbalance", domain=n, records=nodes[["Node", "Imbalance"]])
    cost = gp.Parameter(m, "cost", domain=[n, n], records=arcs[["Start", "End", "Cost"]])
    upper = gp.Parameter(m, "upper", domain=[n, n], records=arcs[["Start", "End", "UpperBound"]])
    lower = gp.Parameter(m, "lower", domain=[n, n], records=arcs[["Start", "End", "LowerBound"]])

    y = gp.Variable(m, "y", type="positive", domain=[n, n], description="flow")

    flow_bal = gp.Equation(m, "flow_bal", domain=n)
    flow_bal[n] = gp.Sum(arc[i, n], y[i, n]) - gp.Sum(arc[n, j], y[n, j]) == imbalance[n]
    upper_bound = gp.Equation(m, "upper_bound", domain=[n, n])
    upper_bound[arc[i, j]].where[upper[i, j] >= 0] = y[i, j] <= upper[i, j]
    lower_bound = gp.Equation(m, "lower_bound", domain=[n, n])
    lower_bound[arc[i, j]].where[lower[i, j] >= 0] = y[i, j] >= lower[i, j]

    equations = [flow_bal, upper_bound]
    if (arcs["LowerBound"] >= 0).any():  # the sample data has no lower bounds
        equations.append(lower_bound)
    model = gp.Model(
        m,
        "min_cost_flow",
        equations=equations,
        problem="LP",
        sense="min",
        objective=gp.Sum(arc[i, j], cost[i, j] * y[i, j]),
    )
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value, "flow": y.toDict()}


if __name__ == "__main__":
    print(solve())
