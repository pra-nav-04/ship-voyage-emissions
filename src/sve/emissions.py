"""Fuel and CO2 of a ship from its speed, following the Fourth IMO GHG Study 2020.

All constants come from factors.yaml, which carries the citations.
"""
import numpy as np
import pandas as pd
import yaml

from sve.config import ROOT

F = yaml.safe_load((ROOT / "factors.yaml").read_text())
ME = {k: v["value"] for k, v in F["main_engine"].items()}


def _curve(coefficients, x):
    a, b, n = coefficients
    return a + b * x**n


def estimate_size(ship_type, length, beam):
    """Capacity (dwt, or TEU for container ships) whose published typical length
    and beam are closest to the ones the ship broadcasts on AIS."""
    loa = F["length_overall"]
    lpp = (length - loa["intercept"]) / loa["slope"]
    best = None
    for piece in F["dimensions"][F["ship_types"][ship_type]["dimensions"]]:
        x = np.linspace(piece["from"], piece["to"], 500)
        typical_beam = _curve(piece["beam"], x) + piece.get("beam_quadratic", 0) * x**2
        typical_beam = np.minimum(typical_beam, piece.get("beam_max", np.inf))
        error = (_curve(piece["lpp"], x) / lpp - 1) ** 2 + (typical_beam / beam - 1) ** 2
        i = int(error.argmin())
        if best is None or error[i] < best[0]:
            best = (error[i], float(x[i]), piece)
    misfit, capacity, piece = best
    return {
        "capacity": capacity,
        "dwt": capacity * _curve(piece["dwt_per_teu"], capacity) if "dwt_per_teu" in piece else capacity,
        "design_draught": min(_curve(piece["draught"], capacity), piece.get("draught_max", np.inf)),
        "size_misfit": float(np.sqrt(misfit)),
    }


def ship_spec(ship_type, length, beam, tonnage=None, built=None):
    """Size estimate plus the fleet-average engine data for that size."""
    bins = F["ship_types"][ship_type]["bins"]
    if ship_type == "Ro-pax ship":
        size = {"capacity": tonnage, "dwt": np.nan, "design_draught": np.nan, "size_misfit": 0.0}
    else:
        size = estimate_size(ship_type, length, beam)
    row = {"delta": 1.0, **next(b for b in bins if size["capacity"] < b["upto"])}
    if "dwt" in row:
        x = np.log([b["dwt"] for b in bins])
        between = lambda values: float(np.exp(np.interp(np.log(size["dwt"]), x, np.log(values))))
        row |= {"power": between([b["power"] for b in bins]), "speed": between([b["speed"] for b in bins]),
                "delta": between([b.get("delta", 1.0) for b in bins])}
    era = 2 if pd.isna(built) or built > 2000 else 1 if built >= 1984 else 0
    return {"ship_type": ship_type, "era": era, **row, **size}


def central_inputs(spec):
    """The published value of every uncertain input."""
    fuel = {k: v["value"] for k, v in F["fuels"][F["central_fuel"]["value"]].items()}
    return {
        "power": spec["power"],
        "design_speed": spec["speed"],
        "resistance": 1 / (spec["weather"] * ME["fouling_efficiency"]),
        "main_sfc": (fuel["main_sfc_ssd"][spec["era"]] + fuel["main_sfc_msd"][spec["era"]]) / 2,
        "aux_sfc": fuel["aux_sfc"][spec["era"]],
        "boiler_sfc": fuel["boiler_sfc"],
        "co2_factor": fuel["co2_factor"],
        "aux_scale": 1.0,
    }


def main_engine_load(speed, draught_ratio, delta, x):
    """Eq. 8, as a share of installed power, before the 98% cap and the 7% floor.

    load = delta * (draught/design draught)^0.66 * (speed/design speed)^3 * resistance
    """
    ratio = speed / x["design_speed"]
    ratio = np.where(ratio > ME["max_speed_ratio"], 1.0, ratio)
    return delta * draught_ratio ** ME["draught_exponent"] * ratio ** ME["speed_exponent"] * x["resistance"]


def load_correction(load):
    """Eq. 10: engines burn more fuel per kWh away from about 80% load."""
    a, b, c = ME["sfc_curve"]
    return a * load**2 + b * load + c


def voyage_fuel(speed, hours, draught_ratio, spec, x=None, min_load=ME["min_load"], limits=True):
    """Tonnes of fuel and CO2 for segments with `speed` (kn) lasting `hours`.

    This is the published method, without the correction from calibrate.py.
    min_load=0 switches off the study's low-load rule, limits=False also the 98% cap.
    """
    x = x or central_inputs(spec)
    speed, hours = np.asarray(speed, float), np.asarray(hours, float)

    load = main_engine_load(speed, draught_ratio, spec["delta"], x)
    if limits:
        load = np.where(load > 1, ME["capped_load"], load)
        load = np.where(load < min_load, 0, load)
    main_kwh = load * x["power"] * hours
    main = (main_kwh * x["main_sfc"] * load_correction(load)).sum() / 1e6

    # column 0 = at sea, column 1 = manoeuvring
    mode = np.where(speed > F["sea_mode_above_kn"]["value"], 0, 1)
    aux = (np.take(spec["aux"], mode) * hours).sum() * x["aux_scale"] * x["aux_sfc"] / 1e6
    boiler = (np.take(spec["boiler"], mode) * hours).sum() * x["aux_scale"] * x["boiler_sfc"] / 1e6

    fuel = main + aux + boiler
    return {"main_kwh": float(main_kwh.sum()), "main_t": float(main), "aux_t": float(aux), "boiler_t": float(boiler),
            "fuel_t": float(fuel), "co2_t": float(fuel * x["co2_factor"])}
