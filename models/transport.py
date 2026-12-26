"""Transportation problem of the GAMS tutorial (transport/transport.ipynb, transport.py)."""

import gamspy as gp

CAPACITY = {"seattle": 350, "san-diego": 600}
DEMAND = {"new-york": 325, "chicago": 300, "topeka": 275}
DISTANCE = {"seattle": [2.5, 1.7, 1.8], "san-diego": [2.5, 1.8, 1.4]}  # thousands of miles
FREIGHT = 90  # dollars per case per thousand miles


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=list(CAPACITY), description="canning plants")
    j = gp.Set(m, "j", records=list(DEMAND), description="markets")
    a = gp.Parameter(m, "a", domain=i, records=list(CAPACITY.items()), description="capacity in cases")
    b = gp.Parameter(m, "b", domain=j, records=list(DEMAND.items()), description="demand in cases")
    d = gp.Parameter(m, "d", domain=[i, j], records=[(p, q, v) for p, r in DISTANCE.items() for q, v in zip(DEMAND, r)])
    c = gp.Parameter(m, "c", domain=[i, j], description="cost in thousands of dollars per case")
    c[i, j] = FREIGHT * d[i, j] / 1000

    x = gp.Variable(m, "x", type="positive", domain=[i, j], description="shipments in cases")

    supply = gp.Equation(m, "supply", domain=i, description="observe supply limit at plant i")
    supply[i] = gp.Sum(j, x[i, j]) <= a[i]
    demand = gp.Equation(m, "demand", domain=j, description="satisfy demand at market j")
    demand[j] = gp.Sum(i, x[i, j]) >= b[j]

    model = gp.Model(
        m,
        "transport",
        equations=[supply, demand],
        problem="LP",
        sense="min",
        objective=gp.Sum([i, j], c[i, j] * x[i, j]),
    )
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value, "shipments": x.toDict()}


if __name__ == "__main__":
    print(solve())
