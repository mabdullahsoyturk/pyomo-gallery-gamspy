"""Run the original Pyomo Gallery scripts and record their results in oracle/expected.json.

    python oracle/run_reference.py <checkout of Pyomo/PyomoGallery>

The scripts date from 2015-2019. Patches applied to the source before it is executed:
  - glpk, gurobi and cplex are replaced by HiGHS with a zero gap (asl_io uses ipopt, which has to be on the PATH)
  - pandas `.ix` becomes `.loc`; the attack indicator column starts as a float
  - networkx.connected_component_subgraphs, which no longer exists, is spelled out
  - the interdiction classes rebuild a component with private Pyomo calls that no longer exist; the model is
    created again instead
  - min_cost_flow_interdict.py is a notebook in JSON format with Python 2 code; its code cell is extracted
The costs that p-median.py draws with random.seed(1000) are also written to data/p_median.json.
"""

import contextlib
import io
import json
import os
import re
import sys
from pathlib import Path

import pyomo.environ as pyo
import pyomo.opt

ROOT = Path(__file__).resolve().parent.parent
UPSTREAM = Path(sys.argv[1]).resolve()

original_factory = pyo.SolverFactory
solves = []  # (model, objective value) per solve of the running script


class RecordingSolver:
    def __init__(self, name):
        self.solver = original_factory("ipopt" if name == "ipopt" else "appsi_highs")
        if name != "ipopt":
            self.solver.options["mip_rel_gap"] = 0

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def solve(self, model, load_solutions=True, **kwargs):
        results = self.solver.solve(model)
        assert results.solver.termination_condition == pyomo.opt.TerminationCondition.optimal
        objective = next(model.component_data_objects(pyo.Objective, active=True))
        solves.append((model, pyo.value(objective)))
        return results


REBUILD = re.compile(r"self\.(Idual|primal)\.(?:BlockLimit|OBJ)\.construct\(\).*?self\.\1\.preprocess\(\)", re.DOTALL)


def patch(source):
    source = source.replace(".ix[", ".loc[").replace("['xbar'] = 0", "['xbar'] = 0.0")
    source = source.replace(
        "networkx.connected_component_subgraphs(graph)",
        "(graph.subgraph(c) for c in networkx.connected_components(graph))",
    )
    source = REBUILD.sub(
        lambda found: "self.createInterdictionDual()" if found[1] == "Idual" else "self.createPrimal()", source
    )
    return re.sub(
        r"self\.(Idual|primal)\.solutions\.load_from\(results\)|model\.solutions\.load_from\(results\)", "pass", source
    )


def read(path):
    text = path.read_text()
    if path.name != "min_cost_flow_interdict.py":
        return text
    notebook = json.loads(text[text.index("{") :])
    code = "".join(notebook["worksheets"][0]["cells"][1]["input"])
    code = re.sub(r"^(\s*)print$", r"\1print()", code, flags=re.MULTILINE)
    code = re.sub(r"^(\s*)print (.+)$", r"\1print(\2)", code, flags=re.MULTILINE)
    return code.replace("import scipy\n", "")


def run(source):
    path = UPSTREAM / source
    solves.clear()
    os.chdir(path.parent)
    namespace = {"__name__": "__main__", "__file__": str(path)}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(patch(read(path)), str(path), "exec"), namespace)
        if not solves:  # abstract models are solved by the `pyomo solve` command upstream
            instance = namespace["model"].create_instance(str(next(path.parent.glob("*.dat"))))
            RecordingSolver("glpk").solve(instance)


def objective():
    return {"objective": float(solves[-1][1])}


def variable(name):
    return {i: v.value for i, v in getattr(solves[-1][0], name).items()}


def interdiction():
    """The scripts solve the interdiction (dual) model and then the flow model for 0, 1 and 2 attacks."""
    values = [objective for _, objective in solves]
    return {"interdiction": values[0::2], "flow": values[1::2]}


def main():
    pyo.SolverFactory = pyomo.opt.SolverFactory = RecordingSolver
    models = {}

    def add(name, source, results, **extra):
        run(source)
        expected = results()
        print(source, expected)
        models[f"models/{name}.py"] = {"source": source, "kind": "executed", **extra, "expected": expected}

    def mst():
        return objective() | {"n_edges": sum(v > 0.5 for v in variable("Y").values())}

    add("asl_io", "asl_io/script.py", objective)
    add(
        "diet",
        "diet/diet.py",
        lambda: objective() | {"servings": variable("x")},
        note="results.yml in the original shows the same solution.",
    )
    add("maxflow", "maxflow/maxflow.py", objective, note="results.yml in the original shows the same value.")

    def p_median():
        model = solves[-1][0]
        costs = [[pyo.value(model.c[i, j]) for j in model.N] for i in model.M]
        (ROOT / "data" / "p_median.json").write_text(json.dumps({"p": 3, "c": costs}, indent=1) + "\n")
        return objective() | {"open": [str(i) for i, v in variable("y").items() if v > 0.5]}

    add("p_median", "p_median/p-median.py", p_median, note="results.yml in the original shows the same solution.")
    add("pandas_min_cost_flow", "pandas_min_cost_flow/min_cost_flow.py", objective)
    add("row_generation_mst", "row_generation_mst/mst.py", mst)
    add("transport", "transport/transport.py", objective, note="results.yml in the original shows the same value.")

    note = "Values for 0, 1 and 2 attacks. "
    for name, folder, script, remark in [
        ("max_flow", "max_flow", "max_flow_interdict", "The notebook shows the same totals."),
        ("min_cost_flow", "min_cost_flow", "min_cost_flow_interdict", "The notebook shows the same totals."),
        (
            "multi_commodity_flow",
            "multi_commodity_flow",
            "multi_commodity_flow_interdict",
            "The saved notebook ends with an error (no cplex).",
        ),
        ("shortest_path", "shortest_path", "sp_interdict", "The notebook shows the same totals."),
    ]:
        add(
            f"network_interdiction/{name}",
            f"network_interdiction/{folder}/{script}.py",
            interdiction,
            note=note + remark,
        )
    (ROOT / "oracle" / "expected.json").write_text(json.dumps(models, indent=2) + "\n")


main()
