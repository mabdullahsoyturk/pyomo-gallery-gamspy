"""p-median problem (p_median/p_median.ipynb, p-median.py).

The unit costs are the ones the original draws with random.seed(1000); they are
stored in data/p_median.json. Every customer has demand 1.
"""

import json
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parents[1] / "data" / "p_median.json"


def solve():
    data = json.loads(DATA.read_text())
    costs = [(i, j, v) for i, row in enumerate(data["c"], 1) for j, v in enumerate(row, 1)]

    m = gp.Container()
    i = gp.Set(m, "i", records=range(1, len(data["c"]) + 1), description="candidate locations")
    j = gp.Set(m, "j", records=range(1, len(data["c"][0]) + 1), description="customers")
    c = gp.Parameter(m, "c", domain=[i, j], records=costs, description="unit cost")
    d = gp.Parameter(m, "d", domain=j, description="demand")
    d[j] = 1

    x = gp.Variable(m, "x", type="positive", domain=[i, j], description="share of customer j served by i")
    x.up[i, j] = 1
    y = gp.Variable(m, "y", type="binary", domain=i, description="facility is opened")

    demand = gp.Equation(m, "demand", domain=j)
    demand[j] = gp.Sum(i, x[i, j]) == 1
    facilities = gp.Equation(m, "facilities")
    facilities[...] = gp.Sum(i, y[i]) == data["p"]
    openfac = gp.Equation(m, "openfac", domain=[i, j])
    openfac[i, j] = x[i, j] <= y[i]

    model = gp.Model(
        m,
        "p_median",
        equations=[demand, facilities, openfac],
        problem="MIP",
        sense="min",
        objective=gp.Sum([i, j], d[j] * c[i, j] * x[i, j]),
    )
    model.solve(options=gp.Options(relative_optimality_gap=0))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value, "open": [k for k, v in y.toDict().items() if v > 0.5]}


if __name__ == "__main__":
    print(solve())
