"""CO2 and contrail warming of every flight, with ranges and a 'what if' on height."""
import logging

import numpy as np
import pandas as pd

from sve.flights import contrails, fuel
from sve.flights.config import check, factors

log = logging.getLogger(__name__)
F = factors()
SHIFTS_FT = (-4000, -2000, 2000)
CRUISE_FT = 26000  # only the high part of a flight is moved


def both_models(t, ac_type, mass, flight_id):
    """Trip fuel (kg) by OpenAP and by Poll-Schumann, and the flight as pycontrails object."""
    ps = fuel.poll_schumann(t, ac_type, mass, flight_id)
    return fuel.burn(t, ac_type, mass)[2], float(np.nansum(ps["fuel_burn"])), ps


def fuel_estimates(flights, weather):
    """Adds the air data, the take-off mass and the fuel by both models at three load factors."""
    good, skipped = [], {}
    for f in flights:
        try:
            t = fuel.add_air(f["track"], weather)
            average = fuel.load_factor(f["from"], f["start"])
            low, high = F["load_factor_range"]["value"]
            runs = {lf: both_models(t, f["type"], fuel.takeoff_mass(t, f["type"], lf), f["flight_id"]) for lf in (low, average, high)}
        except (ValueError, KeyError, TypeError) as e:  # one of the two models does not know this aircraft
            skipped[f["type"]] = skipped.get(f["type"], 0) + 1
            log.debug("%s: %s", f["type"], e)
            continue
        openap, ps, flight = runs[average]
        if not (np.isfinite(openap) and ps > 0):
            skipped[f["type"]] = skipped.get(f["type"], 0) + 1
            continue
        good.append(f | {"track": t, "load_factor": average, "openap_kg": openap, "ps_kg": ps, "fuel_kg": (openap + ps) / 2,
                         "curves": np.array([[r[0], r[1]] for r in runs.values()]), "curve_lf": np.array(list(runs)), "flight": flight})
    log.info("%s flights estimated; skipped, not covered by both fuel models: %s", len(good), skipped)
    check(good, "no flight could be estimated")
    return good, skipped


def disagreement(good):
    """How far each of the two models is from their middle, as a share; the 95th percentile of all flights."""
    gap = [abs(f["openap_kg"] - f["ps_kg"]) / (f["openap_kg"] + f["ps_kg"]) for f in good]
    return float(np.percentile(gap, 95))


def fuel_draws(f, rng, error):
    """Random fuel for one flight.

    `error` is the error of the fuel model, the same for all flights in a draw. A model that is
    wrong is usually wrong for many flights, so this must not cancel out in the total. The
    share of filled seats is drawn for each flight, most often near the average.
    """
    low, high = F["load_factor_range"]["value"]
    lf, order = rng.triangular(low, f["load_factor"], high, len(error)), np.argsort(f["curve_lf"])
    return np.interp(lf, f["curve_lf"][order], f["curves"][order].mean(axis=1)) * (1 + error)


def contrail_draws(flights, met, rad, n):
    """Energy forcing per flight in n runs with other humidity corrections and other uncertain inputs."""
    corrections = F["humidity_corrections"]["value"]
    runs = {}
    for i in range(n):
        runs[i] = contrails.run(flights, met, rad, corrections[i % len(corrections)], seed=F["seed"] + i)[0]
    return pd.DataFrame(runs)


def estimate(flights, weather):
    good, skipped = fuel_estimates(flights, weather)
    met, rad = contrails.met_datasets(weather)
    objects = [f["flight"] for f in good]
    ef, length, points = contrails.run(objects, met, rad)
    n, rng = F["iterations"], np.random.default_rng(F["seed"])
    ef_draws = contrail_draws(objects, met, rad, n)
    kg = F["co2_per_kg_fuel"]["value"]
    limit = disagreement(good)
    rows, co2_draws, error = [], {}, rng.uniform(-limit, limit, 1000)
    for f in good:
        i = f["flight_id"]
        co2_draws[i] = fuel_draws(f, rng, error) * kg / 1000
        low, high = np.percentile(co2_draws[i], [5, 95])
        e_low, e_high = np.percentile(ef_draws.loc[i], [5, 95])
        rows.append({k: f[k] for k in ("flight_id", "callsign", "type", "from", "to", "start", "end", "distance_km", "load_factor", "openap_kg", "ps_kg", "fuel_kg")}
                    | {"co2_t": f["fuel_kg"] * kg / 1000, "co2_low": low, "co2_high": high, "contrail_km": length[i],
                       "ef": ef[i], "ef_low": min(e_low, ef[i]), "ef_high": max(e_high, ef[i])})
    table = pd.DataFrame(rows)
    totals = {"model_error": limit, "co2": np.percentile(sum(co2_draws.values()), [5, 95]), "ef": np.percentile(ef_draws.sum(), [5, 95])}
    return table, good, points, totals, ef_draws, skipped, (met, rad)


def shift_height(track, feet):
    """The same route and time with the high part of the flight moved up or down."""
    t = track.copy()
    high = t.alt_ft > CRUISE_FT
    t["alt_ft"] = t.alt_ft.where(~high, t.alt_ft + feet)
    return t


def what_if(table, good, weather, met, rad):
    """Fuel and contrail warming when the flights with contrails fly higher or lower."""
    warm = set(table[table.ef > 0].flight_id)
    chosen, rows = [f for f in good if f["flight_id"] in warm], []
    for feet in SHIFTS_FT:
        moved, used = [], {}
        for f in chosen:
            t = fuel.add_air(shift_height(f["track"][["unix", "lat", "lon", "alt_ft", "gs_kn", "track", "time"]], feet), weather)
            openap, ps, flight = both_models(t, f["type"], fuel.takeoff_mass(t, f["type"], f["load_factor"]), f["flight_id"])
            if np.isfinite(openap) and ps > 0 and np.isfinite(flight["fuel_flow"][:-1]).mean() > 0.95:
                moved.append(flight)
                used[f["flight_id"]] = (openap + ps) / 2
        ef = contrails.run(moved, met, rad)[0]
        before = table.set_index("flight_id").loc[list(used)]
        for i, kg in used.items():
            rows.append({"flight_id": i, "feet": feet, "co2_change_t": (kg - before.fuel_kg[i]) * F["co2_per_kg_fuel"]["value"] / 1000,
                         "ef": ef[i], "ef_before": before.ef[i], "co2_before": before.co2_t[i]})
    return pd.DataFrame(rows)
