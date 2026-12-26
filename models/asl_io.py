"""One-variable LP used to demonstrate NL and SOL files (asl_io/script.py).

Only the model is translated. The rest of the example is about Pyomo's file
interface to solvers built on the AMPL Solver Library.
"""

import gamspy as gp


def solve():
    m = gp.Container()
    x = gp.Variable(m, "x")
    c = gp.Equation(m, "c")
    c[...] = x >= 1
    model = gp.Model(m, "asl_example", equations=[c], problem="LP", sense="min", objective=x)
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value}


if __name__ == "__main__":
    print(solve())
