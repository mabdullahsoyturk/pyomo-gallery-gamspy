"""Interdiction of a maximum flow (network_interdiction/max_flow/max_flow_interdict.ipynb, .py).

An attacker removes up to a given number of arcs to minimize the maximum flow from
Start to End. The inner problem is replaced by its dual, which gives one MIP. The
flow that remains is then computed with the attacks fixed: flow on an attacked arc
costs more than it is worth.
"""

from pathlib import Path

import gamspy as gp
import pandas as pd

DATA = Path(__file__).resolve().parents[2] / "data" / "network_interdiction" / "max_flow"
PENALTY = 1.1


def solve():
    nodes = pd.read_csv(DATA / "sample_nodes_data.csv")
    arcs = pd.read_csv(DATA / "sample_arcs_data.csv")
    ends = ["StartNode", "EndNode"]

    m = gp.Container()
    n = gp.Set(m, "n", records=nodes["Node"], description="nodes")
    i, j = gp.Alias(m, "i", n), gp.Alias(m, "j", n)
    arc = gp.Set(m, "arc", domain=[n, n], records=arcs[ends])
    capacitated = gp.Set(m, "capacitated", domain=[n, n], records=arcs.loc[arcs["Capacity"] >= 0, ends])
    capacity = gp.Parameter(m, "capacity", domain=[n, n], records=arcs[[*ends, "Capacity"]])
    attackable = gp.Parameter(m, "attackable", domain=[n, n], records=arcs[[*ends, "Attackable"]])
    attacks = gp.Parameter(m, "attacks", description="number of arcs that can be attacked")
    xbar = gp.Parameter(m, "xbar", domain=[n, n], description="attacked arcs, input of the flow model")
    is_start = gp.math.same_as(n, "Start")
    is_end = gp.math.same_as(n, "End")

    # attacker: dual of the flow problem
    rho = gp.Variable(m, "rho", domain=n, description="dual of the flow balance")
    pi = gp.Variable(m, "pi", type="positive", domain=[n, n], description="dual of the capacity")
    x = gp.Variable(m, "x", type="binary", domain=[n, n], description="arc is attacked")

    dual_edge = gp.Equation(m, "dual_edge", domain=[n, n])
    dual_edge[arc[i, j]] = rho[j] - rho[i] + pi[i, j].where[capacitated[i, j]] >= -PENALTY * attackable[i, j] * x[i, j]
    dual_v = gp.Equation(m, "dual_v")
    dual_v[...] = rho["Start"] - rho["End"] == 1
    block_limit = gp.Equation(m, "block_limit")
    block_limit[...] = gp.Sum(arc[i, j], x[i, j]) <= attacks

    interdiction = gp.Model(
        m,
        "interdiction",
        equations=[dual_edge, dual_v, block_limit],
        problem="MIP",
        sense="min",
        objective=gp.Sum(capacitated[i, j], capacity[i, j] * pi[i, j]),
    )

    # operator: remaining flow
    y = gp.Variable(m, "y", type="positive", domain=[n, n], description="flow")
    v = gp.Variable(m, "v", type="positive", description="total flow")

    flow_balance = gp.Equation(m, "flow_balance", domain=n)
    flow_balance[n] = gp.Sum(arc[i, n], y[i, n]) - gp.Sum(arc[n, j], y[n, j]) == v.where[is_end] - v.where[is_start]
    limit = gp.Equation(m, "limit", domain=[n, n])
    limit[capacitated[i, j]] = y[i, j] <= capacity[i, j]

    flow = gp.Model(
        m,
        "flow",
        equations=[flow_balance, limit],
        problem="LP",
        sense="max",
        objective=v - PENALTY * gp.Sum(arc[i, j], xbar[i, j] * y[i, j]),
    )

    results = {"interdiction": [], "flow": [], "attacked": []}
    for n_attacks in range(3):
        attacks[...] = n_attacks
        interdiction.solve(options=gp.Options(relative_optimality_gap=0))
        assert interdiction.status == gp.ModelStatus.OptimalGlobal
        xbar[arc[i, j]] = gp.math.Round(x.l[i, j])
        flow.solve()
        assert flow.status == gp.ModelStatus.OptimalGlobal
        results["interdiction"].append(interdiction.objective_value)
        results["flow"].append(flow.objective_value)
        results["attacked"].append([a for a, level in x.toDict().items() if level > 0.5])
    return results


if __name__ == "__main__":
    print(solve())
