# Pyomo Gallery in GAMSPy

GAMSPy translations of the examples in the
[Pyomo Gallery](https://github.com/Pyomo/PyomoGallery): transportation, diet,
maximum flow, p-median, minimum cost flow with pandas, minimum spanning tree by
row generation and four network interdiction models.

Translated from commit `0c00b58439b6465cb30b9bf806519b1ade228ecc`. This is an
independent adaptation, not affiliated with the Pyomo developers.

## Usage

```sh
uv sync
uv run python models/transport.py   # run one model
uv run pytest -n 4                  # compare every model with its reference value
```

All models run with the solvers bundled with GAMSPy (CPLEX).

## How the translations are checked

Each model defines `solve()`, which returns its results. The test suite compares
them with `oracle/expected.json`, which was recorded by running the original
scripts:

```sh
uv run --group oracle python oracle/run_reference.py <checkout of Pyomo/PyomoGallery>
```

The scripts were written for old versions of Python, pandas, networkx and Pyomo.
`run_reference.py` lists the replacements it makes to run them with current
versions, and uses HiGHS with a zero gap in place of glpk, gurobi and cplex. The
`asl_io` example needs an `ipopt` executable on the PATH. The recorded values
agree with the output saved in the original notebooks and `results.yml` files
wherever these show a result. Where a model has several optimal solutions, only
the objective is compared.

The original p-median model draws its costs at random with a fixed seed. The
values are stored in `data/p_median.json`.

## Models

| Model | Description | Translated from | Reference value |
|---|---|---|---|
| [asl_io](models/asl_io.py) | One-variable LP used to demonstrate NL and SOL files (asl_io/script.py). | `asl_io/script.py` | executed |
| [diet](models/diet.py) | Diet problem with fast food (diet/DietProblem.ipynb, diet.py). | `diet/diet.py` | executed |
| [maxflow](models/maxflow.py) | Maximum flow from the zoo to the residential area (maxflow/maxflow.ipynb, maxflow.py). | `maxflow/maxflow.py` | executed |
| [network_interdiction/max_flow](models/network_interdiction/max_flow.py) | Interdiction of a maximum flow (network_interdiction/max_flow/max_flow_interdict.ipynb, .py). | `network_interdiction/max_flow/max_flow_interdict.py` | executed |
| [network_interdiction/min_cost_flow](models/network_interdiction/min_cost_flow.py) | Interdiction of a minimum cost flow (network_interdiction/min_cost_flow/min_cost_flow_interdict.py). | `network_interdiction/min_cost_flow/min_cost_flow_interdict.py` | executed |
| [network_interdiction/multi_commodity_flow](models/network_interdiction/multi_commodity_flow.py) | Interdiction of a multicommodity flow (multi_commodity_flow/multi_commodity_flow_interdict.ipynb, .py). | `network_interdiction/multi_commodity_flow/multi_commodity_flow_interdict.py` | executed |
| [network_interdiction/shortest_path](models/network_interdiction/shortest_path.py) | Interdiction of a shortest path (network_interdiction/shortest_path/sp_interdict.ipynb, .py). | `network_interdiction/shortest_path/sp_interdict.py` | executed |
| [p_median](models/p_median.py) | p-median problem (p_median/p_median.ipynb, p-median.py). | `p_median/p-median.py` | executed |
| [pandas_min_cost_flow](models/pandas_min_cost_flow.py) | Minimum cost flow with data from CSV files (pandas_min_cost_flow/min_cost_flow.ipynb, min_cost_flow.py). | `pandas_min_cost_flow/min_cost_flow.py` | executed |
| [row_generation_mst](models/row_generation_mst.py) | Minimum spanning tree by row generation (row_generation_mst/mst.ipynb, mst.py). | `row_generation_mst/mst.py` | executed |
| [transport](models/transport.py) | Transportation problem of the GAMS tutorial (transport/transport.ipynb, transport.py). | `transport/transport.py` | executed |

The notebooks and scripts of an example contain the same model; the table names the script.

## Not translated

- `asl_io/write.py` and `asl_io/read.py`: write NL files and read SOL files through Pyomo's own interfaces. The small
  model they use is translated in `models/asl_io.py`.
- `test_notebooks.py`: test runner of the original repository.

## Notes on the originals

- `network_interdiction/min_cost_flow/min_cost_flow_interdict.py` is a notebook in JSON format, with a comment header in
  front and Python 2 code inside, so it runs neither as a script nor as a notebook.
- The scripts use `DataFrame.ix`, `networkx.connected_component_subgraphs` and Pyomo component methods that no longer
  exist, and do not run with current versions without changes.

## License

3-clause BSD style license of the original, kept in [LICENSE](LICENSE). The
models were rewritten for GAMSPy; data and problem statements come from the
Pyomo Gallery.
