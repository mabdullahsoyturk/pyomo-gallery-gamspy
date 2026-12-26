"""Diet problem with fast food (diet/DietProblem.ipynb, diet.py)."""

import gamspy as gp

NUTRIENTS = {  # minimum, maximum
    "Cal": (2000, None),
    "Carbo": (350, 375),
    "Protein": (55, None),
    "VitA": (100, None),
    "VitC": (100, None),
    "Calc": (100, None),
    "Iron": (100, None),
}
FOODS = {  # cost, volume, amount of each nutrient
    "Cheeseburger": (1.84, 4.0, [510, 34, 28, 15, 6, 30, 20]),
    "Ham Sandwich": (2.19, 7.5, [370, 35, 24, 15, 10, 20, 20]),
    "Hamburger": (1.84, 3.5, [500, 42, 25, 6, 2, 25, 20]),
    "Fish Sandwich": (1.44, 5.0, [370, 38, 14, 2, 0, 15, 10]),
    "Chicken Sandwich": (2.29, 7.3, [400, 42, 31, 8, 15, 15, 8]),
    "Fries": (0.77, 2.6, [220, 26, 3, 0, 15, 0, 2]),
    "Sausage Biscuit": (1.29, 4.1, [345, 27, 15, 4, 0, 20, 15]),
    "Lowfat Milk": (0.60, 8.0, [110, 12, 9, 10, 4, 30, 0]),
    "Orange Juice": (0.72, 12.0, [80, 20, 1, 2, 120, 2, 2]),
}
MAX_VOLUME = 75


def solve():
    m = gp.Container()
    f = gp.Set(m, "f", records=list(FOODS), description="foods")
    n = gp.Set(m, "n", records=list(NUTRIENTS), description="nutrients")
    c = gp.Parameter(m, "c", domain=f, records=[(k, v[0]) for k, v in FOODS.items()])
    volume = gp.Parameter(m, "volume", domain=f, records=[(k, v[1]) for k, v in FOODS.items()])
    a = gp.Parameter(
        m, "a", domain=[f, n], records=[(k, j, x) for k, v in FOODS.items() for j, x in zip(NUTRIENTS, v[2])]
    )
    n_min = gp.Parameter(m, "n_min", domain=n, records=[(k, v[0]) for k, v in NUTRIENTS.items()])
    n_max = gp.Parameter(
        m, "n_max", domain=n, records=[(k, float("inf") if v[1] is None else v[1]) for k, v in NUTRIENTS.items()]
    )

    x = gp.Variable(m, "x", type="integer", domain=f, description="servings")

    nutrient_min = gp.Equation(m, "nutrient_min", domain=n)
    nutrient_min[n] = gp.Sum(f, a[f, n] * x[f]) >= n_min[n]
    nutrient_max = gp.Equation(m, "nutrient_max", domain=n)
    nutrient_max[n].where[n_max[n] < float("inf")] = gp.Sum(f, a[f, n] * x[f]) <= n_max[n]
    volume_limit = gp.Equation(m, "volume_limit")
    volume_limit[...] = gp.Sum(f, volume[f] * x[f]) <= MAX_VOLUME

    model = gp.Model(
        m,
        "diet",
        equations=[nutrient_min, nutrient_max, volume_limit],
        problem="MIP",
        sense="min",
        objective=gp.Sum(f, c[f] * x[f]),
    )
    model.solve(options=gp.Options(relative_optimality_gap=0))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value, "servings": x.toDict()}


if __name__ == "__main__":
    print(solve())
