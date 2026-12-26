"""Interdiction of a multicommodity flow (multi_commodity_flow/multi_commodity_flow_interdict.ipynb, .py).

An attacker removes up to a given number of arcs, for all commodities at once, to
maximize the minimum cost of the flow. The inner problem is replaced by its dual,
which gives one MIP. The flow that remains is then computed with the attacks fixed.
Supply and demand may stay unserved at a cost of (number of nodes) * (largest arc
cost) per unit. A negative capacity in the data means that there is no limit.
"""

from pathlib import Path

import gamspy as gp
import pandas as pd

DATA = Path(__file__).resolve().parents[2] / "data" / "network_interdiction" / "multi_commodity_flow"


def solve():
    nodes = pd.read_csv(DATA / "sample_nodes_data.csv")
    node_commodity = pd.read_csv(DATA / "sample_nodes_commodity_data.csv")
    arcs = pd.read_csv(DATA / "sample_arcs_data.csv")
    arc_commodity = pd.read_csv(DATA / "sample_arcs_commodity_data.csv")
    ends = ["StartNode", "EndNode"]
    single = [*ends, "Commodity"]
    unserved_cost = len(nodes) * int(arc_commodity["Cost"].max())
    attack_cost = 2 * unserved_cost + 1

    m = gp.Container()
    n = gp.Set(m, "n", records=nodes["Node"], description="nodes")
    i, j = gp.Alias(m, "i", n), gp.Alias(m, "j", n)
    k = gp.Set(m, "k", records=sorted(node_commodity["Commodity"].unique()), description="commodities")
    arc = gp.Set(m, "arc", domain=[n, n], records=arcs[ends])
    carries = gp.Set(m, "carries", domain=[n, n, k], records=arc_commodity[single], description="arc carries k")
    joint_limited = gp.Set(m, "joint_limited", domain=[n, n], records=arcs.loc[arcs["Capacity"] >= 0, ends])
    single_limited = gp.Set(
        m, "single_limited", domain=[n, n, k], records=arc_commodity.loc[arc_commodity["Capacity"] >= 0, single]
    )
    joint_capacity = gp.Parameter(m, "joint_capacity", domain=[n, n], records=arcs[[*ends, "Capacity"]])
    single_capacity = gp.Parameter(m, "single_capacity", domain=[n, n, k], records=arc_commodity[[*single, "Capacity"]])
    cost = gp.Parameter(m, "cost", domain=[n, n, k], records=arc_commodity[[*single, "Cost"]])
    attackable = gp.Parameter(m, "attackable", domain=[n, n], records=arcs[[*ends, "Attackable"]])
    imbalance = gp.Parameter(
        m, "imbalance", domain=[n, k], records=node_commodity, description="demand, negative for supply"
    )
    attacks = gp.Parameter(m, "attacks", description="number of arcs that can be attacked")
    xbar = gp.Parameter(m, "xbar", domain=[n, n], description="attacked arcs, input of the flow model")
    has_single_limits = (arc_commodity["Capacity"] >= 0).any()  # not in the sample data

    # attacker: dual of the flow problem
    rho = gp.Variable(m, "rho", domain=[n, k], description="dual of the flow balance")
    pi_single = gp.Variable(m, "pi_single", type="negative", domain=[n, n, k], description="dual of the single limit")
    pi_joint = gp.Variable(m, "pi_joint", type="negative", domain=[n, n], description="dual of the joint limit")
    x = gp.Variable(m, "x", type="binary", domain=[n, n], description="arc is attacked")

    dual_edge = gp.Equation(m, "dual_edge", domain=[n, n, k])
    dual_edge[carries[i, j, k]] = (
        rho[j, k]
        - rho[i, k]
        + pi_single[i, j, k].where[single_limited[i, j, k]]
        + pi_joint[i, j].where[joint_limited[i, j]]
        <= cost[i, j, k] + attack_cost * attackable[i, j] * x[i, j]
    )
    dual_unsat = gp.Equation(m, "dual_unsat", domain=[n, k])
    dual_unsat[n, k].where[imbalance[n, k] != 0] = gp.math.sign(imbalance[n, k]) * rho[n, k] <= unserved_cost
    block_limit = gp.Equation(m, "block_limit")
    block_limit[...] = gp.Sum(arc[i, j], x[i, j]) <= attacks

    interdiction = gp.Model(
        m,
        "interdiction",
        equations=[dual_edge, dual_unsat, block_limit],
        problem="MIP",
        sense="max",
        objective=gp.Sum(joint_limited[i, j], joint_capacity[i, j] * pi_joint[i, j])
        + gp.Sum(single_limited[i, j, k], single_capacity[i, j, k] * pi_single[i, j, k])
        + gp.Sum([n, k], imbalance[n, k] * rho[n, k]),
    )

    # operator: remaining flow
    y = gp.Variable(m, "y", type="positive", domain=[n, n, k], description="flow")
    unsat_supply = gp.Variable(m, "unsat_supply", type="positive", domain=[n, k])
    unsat_demand = gp.Variable(m, "unsat_demand", type="positive", domain=[n, k])

    flow_balance = gp.Equation(m, "flow_balance", domain=[n, k])
    flow_balance[n, k] = gp.Sum(carries[i, n, k], y[i, n, k]) - gp.Sum(carries[n, j, k], y[n, j, k]) == (
        imbalance[n, k] + unsat_supply[n, k].where[imbalance[n, k] < 0] - unsat_demand[n, k].where[imbalance[n, k] > 0]
    )
    single_limit = gp.Equation(m, "single_limit", domain=[n, n, k])
    single_limit[single_limited[i, j, k]] = y[i, j, k] <= single_capacity[i, j, k]
    joint_limit = gp.Equation(m, "joint_limit", domain=[n, n])
    joint_limit[joint_limited[i, j]] = gp.Sum(carries[i, j, k], y[i, j, k]) <= joint_capacity[i, j]

    flow = gp.Model(
        m,
        "flow",
        equations=[flow_balance, joint_limit] + ([single_limit] if has_single_limits else []),
        problem="LP",
        sense="min",
        objective=gp.Sum(carries[i, j, k], (cost[i, j, k] + attack_cost * xbar[i, j]) * y[i, j, k])
        + gp.Sum([n, k], unserved_cost * (unsat_supply[n, k] + unsat_demand[n, k])),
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
