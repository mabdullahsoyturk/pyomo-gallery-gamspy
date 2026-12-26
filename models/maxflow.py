"""Maximum flow from the zoo to the residential area (maxflow/maxflow.ipynb, maxflow.py)."""

import gamspy as gp

SOURCE, SINK = "Zoo", "Home"
NODES = ["Zoo", "A", "B", "C", "D", "E", "Home"]
ARCS = [  # from, to, capacity
    ("Zoo", "A", 11),
    ("Zoo", "B", 8),
    ("A", "C", 5),
    ("A", "D", 8),
    ("B", "A", 4),
    ("B", "C", 3),
    ("C", "D", 2),
    ("C", "E", 4),
    ("D", "E", 5),
    ("D", "Home", 8),
    ("E", "Home", 6),
]


def solve():
    m = gp.Container()
    n = gp.Set(m, "n", records=NODES, description="nodes")
    i, j = gp.Alias(m, "i", n), gp.Alias(m, "j", n)
    a = gp.Set(m, "a", domain=[n, n], records=[arc[:2] for arc in ARCS], description="arcs")
    inner = gp.Set(m, "inner", domain=n, records=[k for k in NODES if k not in (SOURCE, SINK)])
    c = gp.Parameter(m, "c", domain=[n, n], records=ARCS, description="capacity")

    f = gp.Variable(m, "f", type="positive", domain=[n, n], description="flow")

    limit = gp.Equation(m, "limit", domain=[n, n])
    limit[a[i, j]] = f[i, j] <= c[i, j]

    flow = gp.Equation(m, "flow", domain=n)
    flow[inner[n]] = gp.Sum(a[i, n], f[i, n]) == gp.Sum(a[n, j], f[n, j])

    model = gp.Model(
        m, "maxflow", equations=[limit, flow], problem="LP", sense="max", objective=gp.Sum(a[i, SINK], f[i, SINK])
    )
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value, "flow": f.toDict()}


if __name__ == "__main__":
    print(solve())
