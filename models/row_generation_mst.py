"""Minimum spanning tree by row generation (row_generation_mst/mst.ipynb, mst.py).

The relaxation only asks for n - 1 edges. After every solve a subtour elimination
constraint is added for each connected component of the selected edges, until the
edges connect all nodes. The components are stored in the set `member`, so the
model is declared once and each round only adds records.
"""

from pathlib import Path

import gamspy as gp
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data" / "row_generation_mst" / "mst.csv"


def components(edges):
    """Connected components of the graph formed by the edges."""
    found = []
    for edge in edges:
        touching = [c for c in found if c & set(edge)]
        found = [c for c in found if c not in touching] + [set(edge).union(*touching)]
    return found


def solve():
    edges = pd.read_csv(DATA)
    nodes = sorted({*edges["startNode"], *edges["destNode"]})

    m = gp.Container()
    n = gp.Set(m, "n", records=nodes, description="nodes")
    i, j = gp.Alias(m, "i", n), gp.Alias(m, "j", n)
    edge = gp.Set(m, "edge", domain=[n, n], records=edges[["startNode", "destNode"]])
    dist = gp.Parameter(m, "dist", domain=[n, n], records=edges)
    k = gp.Set(m, "k", records=range(1, 101), description="subtour constraints")
    member = gp.Set(m, "member", domain=[k, n], description="nodes of the component behind constraint k")
    active = gp.Set(m, "active", domain=k, description="constraints added so far")

    y = gp.Variable(m, "y", type="binary", domain=[n, n], description="edge is in the tree")

    n_edges = gp.Equation(m, "n_edges")
    n_edges[...] = gp.Sum(edge[i, j], y[i, j]) == len(nodes) - 1
    subtour = gp.Equation(m, "subtour", domain=k)
    subtour[active[k]] = gp.Sum(edge[i, j].where[member[k, i] & member[k, j]], y[i, j]) <= gp.Sum(member[k, n], 1) - 1

    objective = gp.Sum(edge[i, j], dist[i, j] * y[i, j])
    relaxed = gp.Model(m, "relaxed", equations=[n_edges], problem="MIP", sense="min", objective=objective)
    model = gp.Model(m, "mst", equations=[n_edges, subtour], problem="MIP", sense="min", objective=objective)

    current, cuts = relaxed, []
    while True:
        current.solve(options=gp.Options(relative_optimality_gap=0))
        assert current.status == gp.ModelStatus.OptimalGlobal
        chosen = [e for e, level in y.toDict().items() if level > 0.5]
        parts = components(chosen)
        if len(parts[0]) == len(nodes):
            break
        cuts += parts
        member.setRecords([(c, node) for c, part in enumerate(cuts, 1) for node in sorted(part)])
        active.setRecords(range(1, len(cuts) + 1))
        current = model
    return {"objective": current.objective_value, "n_edges": len(chosen), "edges": chosen, "n_cuts": len(cuts)}


if __name__ == "__main__":
    print(solve())
