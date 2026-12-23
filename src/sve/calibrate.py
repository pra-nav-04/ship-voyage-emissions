"""Correct the published method with fuel that ships reported to the EU.

There are two corrections. This file has the simple one, a factor per group of similar
ships. learn.py has a finer one, a factor per ship. For each ship type the one that was
closer on left-out ships is used.

For every ship seen on AIS, run the model at the ship's own reported average speed and
compare fuel per mile. The median of reported / model in a group of similar ships is the
correction factor. The scatter that remains is how far a real ship is from its group, and
that measured scatter becomes the uncertainty range.

The check uses ships that were left out: the ships are cut into five parts, and each part
is judged with a factor fitted on the other four.
"""
import json
import logging

import numpy as np
import pandas as pd

from sve import learn
from sve.config import CALIBRATION, check
from sve.emissions import F, ship_spec, voyage_fuel

log = logging.getLogger(__name__)
C = F["calibration"]


def group_name(ship_type, capacity):
    return f"{ship_type}, {'small' if capacity < C['split_at'][ship_type] else 'large'}"


def model_at_reported_speed(r):
    """kg of fuel per mile by the published method."""
    spec = ship_spec(r.ship_type, r.length, r.beam, r.tonnage, r.built)
    return voyage_fuel([r.reported_speed], [1 / r.reported_speed], r.draught_ratio, spec)["fuel_t"] * 1000


def compare(ships):
    """One row per ship: reported / model."""
    s = ships[ships.reported_speed.between(5, 25) & (ships.reported_kg_per_nm > 0)].copy()
    s["group"] = [group_name(t, c) for t, c in zip(s.ship_type, s.capacity)]
    s["ratio"] = s.reported_kg_per_nm / s.apply(model_at_reported_speed, axis=1)
    # more than 4x off is a reporting error, not a ship
    return s[s.ratio.between(0.25, 4)]


def fit(s):
    """Ratios of each group, or of the whole type where a group is too small."""
    ratios = {}
    for (ship_type, group), g in s.groupby(["ship_type", "group"]):
        source = g if len(g) >= C["min_ships"]["value"] else s[s.ship_type == ship_type]
        ratios[group] = np.sort(source.ratio.to_numpy())
    for t in s.ship_type.unique():  # a group nobody was seen in still gets its type's factor
        for size in ("small", "large"):
            ratios.setdefault(f"{t}, {size}", np.sort(s[s.ship_type == t].ratio.to_numpy()))
    return ratios


def cross_validate(s):
    """model / reported for ships that had no part in their own correction factor."""
    s = s.sort_values("imo").reset_index(drop=True)
    fold = np.random.default_rng(F["uncertainty"]["seed"]).permutation(len(s)) % C["folds"]
    parts = []
    for k in range(C["folds"]):
        ratios, test = fit(s[fold != k]), s[fold == k].copy()
        test["published"] = 1 / test.ratio
        test["corrected"] = [np.median(ratios[g]) / r for g, r in zip(test.group, test.ratio)]
        low, high = zip(*(np.percentile(ratios[g], [5, 95]) for g in test.group))
        test["inside"] = test.ratio.between(np.array(low), np.array(high))
        parts.append(test)
    return pd.concat(parts)


def summary(held_out, by):
    g = held_out.groupby(by)
    return pd.DataFrame({"ships": g.size(), "published": g.published.median(), "corrected": g.corrected.median(),
                         "within_30": g.corrected.apply(lambda r: r.between(0.7, 1.3).mean()), "inside": g.inside.mean()})


def error(estimate_over_reported):
    """Mean distance from a perfect match, counting 2x too high and 2x too low alike."""
    return float(np.abs(np.log(estimate_over_reported)).mean())


def choose(held_out, learned):
    """Per ship type, use whichever correction was closer on the same left-out ships."""
    both = held_out.merge(learned[["imo", "ratio"]].rename(columns={"ratio": "learned_ratio"}), on="imo")
    methods = {}
    for t, g in both.groupby("ship_type"):
        group, model = error(g.corrected), error(1 / g.learned_ratio)
        methods[t] = {"method": "learned" if model < group and len(g) >= C["min_ships"]["value"] else "group",
                      "ships_compared": len(g), "error_group": group, "error_learned": model}
    return methods


def calibrate(ships, register):
    s = compare(ships)
    check(len(s) >= 100, f"only {len(s)} ships can be compared with reported fuel, at least 100 are needed; load more days")
    held_out, unseen = cross_validate(s), learn.held_out(register)
    methods = choose(held_out, unseen)

    # replace the group result by the learned one where that is the method in use
    held_out = held_out.merge(unseen[["imo", "ratio"]].rename(columns={"ratio": "learned_ratio"}), on="imo", how="left")
    learned = {t: np.sort(g.ratio.to_numpy()) for t, g in unseen.groupby("ship_type")}
    held_out["method"] = "group"
    for t, m in methods.items():
        if m["method"] == "learned":
            use = held_out.ship_type.eq(t) & held_out.learned_ratio.notna()
            low, high = np.percentile(learned[t], [5, 95])
            held_out.loc[use, "corrected"] = 1 / held_out.learned_ratio[use]
            held_out.loc[use, "inside"] = held_out.learned_ratio[use].between(low, high)
            held_out.loc[use, "method"] = "learned"
    held_out["inside"] = held_out.inside.astype(bool)

    spread = lambda r: np.quantile(r, np.linspace(0, 1, min(len(r), 400))).round(4).tolist()
    result = {
        "methods": methods,
        "learned_from": {t: len(r) for t, r in learned.items()},
        "learned": {t: spread(r) for t, r in learned.items()},
        "groups": {g: {"factor": float(np.median(r)), "ships": len(r), "deviation": (r / np.median(r)).round(4).tolist()}
                   for g, r in fit(s).items()},
        "held_out": {"by_type": summary(held_out, "ship_type").to_dict("index"),
                     "by_group": summary(held_out, "group").to_dict("index"),
                     "all": summary(held_out, lambda _: "all").loc["all"].to_dict()},
    }
    CALIBRATION.write_text(json.dumps(result, indent=1) + "\n")
    log.info("checked on %s ships\n%s\n%s", len(s), summary(held_out, "ship_type").round(2).to_string(),
             pd.DataFrame(methods).T.to_string())
    return result, held_out


def learned_factors(ships, register, calibration):
    """Expected / published fuel per mile at the ship's usual speed, or NaN where the group factor applies."""
    use = ships.ship_type.map(lambda t: calibration["methods"].get(t, {}).get("method") == "learned")
    published = [voyage_fuel([v], [1 / v], r, ship_spec(t, l, b, g, y), min_load=0)["fuel_t"] * 1000 for v, r, t, l, b, g, y in
                 zip(ships.usual_speed, ships.draught_ratio, ships.ship_type, ships.length, ships.beam, ships.tonnage, ships.built)]
    return (learn.predict_unseen(register, ships) / published).where(use)


def correction(v, calibration):
    """Factor and measured scatter for one ship."""
    if pd.notna(v.learned_factor):
        return {"factor": v.learned_factor, "deviation": calibration["learned"][v.ship_type], "method": "learned"}
    return calibration["groups"][group_name(v.ship_type, v.capacity)] | {"method": "group"}
