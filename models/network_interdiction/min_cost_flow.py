"""Interdiction of a minimum cost flow (network_interdiction/min_cost_flow/min_cost_flow_interdict.py).

An attacker removes up to a given number of arcs to maximize the minimum cost of the flow.
The inner problem is replaced by its dual, which gives one MIP. The flow that
remains is then computed with the attacks fixed. Supply and demand may stay
unserved at a cost of (number of nodes) * (largest arc cost) per unit.
"""

from pathlib import Path

import gamspy as gp
import pandas as pd

DATA = Path(__file__).resolve().parents[2] / "data" / "network_interdiction" / "min_cost_flow"


def solve():
    nodes = pd.read_csv(DATA / "sample_nodes_data.csv")
    arcs = pd.read_csv(DATA / "sample_arcs_data.csv")
    ends = ["StartNode", "EndNode"]
    unserved_cost = len(nodes) * int(arcs["Cost"].max())
    attack_cost = 2 * unserved_cost + 1

    m = gp.Container()
    n = gp.Set(m, "n", records=nodes["Node"], description="nodes")
    i, j = gp.Alias(m, "i", n), gp.Alias(m, "j", n)
    arc = gp.Set(m, "arc", domain=[n, n], records=arcs[ends])
    capacitated = gp.Set(m, "capacitated", domain=[n, n], records=arcs.loc[arcs["Capacity"] >= 0, ends])
    capacity = gp.Parameter(m, "capacity", domain=[n, n], records=arcs[[*ends, "Capacity"]])
    cost = gp.Parameter(m, "cost", domain=[n, n], records=arcs[[*ends, "Cost"]])
    attackable = gp.Parameter(m, "attackable", domain=[n, n], records=arcs[[*ends, "Attackable"]])
    imbalance = gp.Parameter(m, "imbalance", domain=n, records=nodes, description="demand, negative for supply")
    attacks = gp.Parameter(m, "attacks", description="number of arcs that can be attacked")
    xbar = gp.Parameter(m, "xbar", domain=[n, n], description="attacked arcs, input of the flow model")

    # attacker: dual of the flow problem
    rho = gp.Variable(m, "rho", domain=n, description="dual of the flow balance")
    pi = gp.Variable(m, "pi", type="negative", domain=[n, n], description="dual of the capacity")
    x = gp.Variable(m, "x", type="binary", domain=[n, n], description="arc is attacked")

    dual_edge = gp.Equation(m, "dual_edge", domain=[n, n])
    dual_edge[arc[i, j]] = (
        rho[j] - rho[i] + pi[i, j].where[capacitated[i, j]] <= cost[i, j] + attack_cost * attackable[i, j] * x[i, j]
    )
    dual_unsat = gp.Equation(m, "dual_unsat", domain=n)
    dual_unsat[n].where[imbalance[n] != 0] = gp.math.sign(imbalance[n]) * rho[n] <= unserved_cost
    block_limit = gp.Equation(m, "block_limit")
    block_limit[...] = gp.Sum(arc[i, j], x[i, j]) <= attacks

    interdiction = gp.Model(
        m,
        "interdiction",
        equations=[dual_edge, dual_unsat, block_limit],
        problem="MIP",
        sense="max",
        objective=gp.Sum(capacitated[i, j], capacity[i, j] * pi[i, j]) + gp.Sum(n, imbalance[n] * rho[n]),
    )

    # operator: remaining flow
    y = gp.Variable(m, "y", type="positive", domain=[n, n], description="flow")
    unsat_supply = gp.Variable(m, "unsat_supply", type="positive", domain=n)
    unsat_demand = gp.Variable(m, "unsat_demand", type="positive", domain=n)

    flow_balance = gp.Equation(m, "flow_balance", domain=n)
    flow_balance[n] = gp.Sum(arc[i, n], y[i, n]) - gp.Sum(arc[n, j], y[n, j]) == (
        imbalance[n] + unsat_supply[n].where[imbalance[n] < 0] - unsat_demand[n].where[imbalance[n] > 0]
    )
    limit = gp.Equation(m, "limit", domain=[n, n])
    limit[capacitated[i, j]] = y[i, j] <= capacity[i, j]

    flow = gp.Model(
        m,
        "flow",
        equations=[flow_balance, limit],
        problem="LP",
        sense="min",
        objective=gp.Sum(arc[i, j], (cost[i, j] + attack_cost * xbar[i, j]) * y[i, j])
        + gp.Sum(n, unserved_cost * (unsat_supply[n] + unsat_demand[n])),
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
