"""Predict a ship's usual fuel per mile from thousands of ships that report to the EU.

calibrate.py corrects whole groups of ships. This goes one step further: a small model
learned from every reporting ship with a known gross tonnage and build year predicts the
fuel per mile of one ship at its usual speed.

It sets the *level* only. How fuel changes with *speed* still comes from the physics in
emissions.py: comparing different ships cannot show what one ship does when it slows down.

The simple model below is linear regression in logarithms, solved with NumPy. Gradient
boosting (scikit-learn, extra 'ml') is there to check that nothing better is missed:

    uv run --extra ml python -m sve.learn
"""
import numpy as np
import pandas as pd

from sve.emissions import F

FOLDS, SEED = F["calibration"]["folds"], F["uncertainty"]["seed"]


def usable(register):
    """Ships the model can learn from. One row per ship."""
    r = register
    return r[r.reported_speed.between(5, 25) & (r.reported_kg_per_nm > 5) & (r.tonnage > 500) & r.built.notna()]


def features(ships, speed=True):
    """Size, speed and age, with squares so the effect may bend."""
    size, age = np.log(ships.tonnage.to_numpy(float) / 30_000), (ships.built.to_numpy(float) - 2005) / 10
    columns = [np.ones(len(ships)), size, size**2, age, age**2]
    if speed:
        v = np.log(ships.reported_speed.to_numpy(float) / 11)
        columns += [v, v**2, size * v]
    return np.column_stack(columns)


def fit_linear(train, speed=True):
    weights, *_ = np.linalg.lstsq(features(train, speed), np.log(train.reported_kg_per_nm.to_numpy(float)), rcond=None)
    return lambda ships: np.exp(features(ships, speed) @ weights)


def fit_boosting(train, speed=True):
    from sklearn.ensemble import HistGradientBoostingRegressor
    model = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, min_samples_leaf=20, random_state=SEED)
    model.fit(features(train, speed), np.log(train.reported_kg_per_nm))
    return lambda ships: np.exp(model.predict(features(ships, speed)))


def fit(register, method=fit_linear, **options):
    """One model per ship type."""
    return {t: method(g, **options) for t, g in usable(register).groupby("ship_type")}


def predict(models, ships):
    """kg of fuel per mile at each ship's `reported_speed` column."""
    out = pd.Series(np.nan, index=ships.index)
    for t, g in ships.groupby("ship_type"):
        if t in models:
            out[g.index] = models[t](g)
    return out


def held_out(register, method=fit_linear, **options):
    """Reported / predicted, where no ship had a part in its own prediction."""
    ships = usable(register).sort_values("imo").reset_index(drop=True)
    fold = np.random.default_rng(SEED).permutation(len(ships)) % FOLDS
    ships["ratio"] = np.nan
    for k in range(FOLDS):
        test = ships[fold == k]
        ships.loc[test.index, "ratio"] = test.reported_kg_per_nm / predict(fit(ships[fold != k], method, **options), test)
    return ships


def predict_unseen(register, ships, method=fit_linear):
    """Fuel per mile at each ship's `usual_speed`, from a model that never saw that ship's report."""
    known = usable(register).sort_values("imo").reset_index(drop=True)
    fold = pd.Series(np.random.default_rng(SEED).permutation(len(known)) % FOLDS, index=known.imo)
    ships = ships.assign(reported_speed=ships.usual_speed.clip(5, 25))
    out = pd.Series(np.nan, index=ships.index)
    for k in range(FOLDS):
        part = ships[ships.imo.map(fold).eq(k)]
        out[part.index] = predict(fit(known[fold.to_numpy() != k], method), part)
    return out


def quality(ratio):
    """Judge reported / predicted ratios."""
    low, high = np.percentile(ratio, [5, 95])
    return pd.Series({"ships": len(ratio), "median": np.median(1 / ratio), "within_30": (1 / ratio).between(0.7, 1.3).mean(),
                      "half_range": (high - low) / 2 / np.median(ratio)})


if __name__ == "__main__":
    from sve import registers
    ships = registers.read()
    for label, method, options in [("linear", fit_linear, {}), ("linear, without speed", fit_linear, {"speed": False}),
                                   ("boosting", fit_boosting, {}), ("boosting, without speed", fit_boosting, {"speed": False})]:
        h = held_out(ships, method, **options)
        print(f"\n{label}\n", h.groupby("ship_type").ratio.apply(quality).unstack().round(3).to_string())
