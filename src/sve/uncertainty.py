"""Likely range of a voyage, and what drives the result."""
import numpy as np

from sve.emissions import F, central_inputs, voyage_fuel

U = F["uncertainty"]
SOURCES = {"This ship differs from similar ships": "ship", "Weather on the day": "weather", "Fuel type": "fuel"}


def simulate(main_t, other_t, spec, group, only=None, weather_spread=None):
    """Random fuel and CO2 totals for one voyage.

    Each draw picks one ship and one weather for the whole voyage. Drawing per AIS
    segment would let errors cancel out and give a falsely narrow range.
    """
    n, rng = U["iterations"], np.random.default_rng(U["seed"])
    # how far real ships were from the corrected model; measured in calibrate.py
    ship = rng.choice(group["deviation"], n)
    # ponytail: weather scales main-engine fuel directly; the small shift in engine
    # efficiency with load is ignored. Rerun voyage_fuel per draw if that matters.
    if weather_spread is not None:  # measured on the voyages of this run, see weather.py
        weather = rng.choice(weather_spread, n)
    else:
        average = 1 / spec["weather"] - 1
        weather = (1 + rng.triangular(0, average, U["weather_max_factor"]["value"] * average, n)) / (1 + average)
    hfo = rng.random(n) < U["hfo_probability"]["value"]
    co2_factor = np.where(hfo, F["fuels"]["HFO"]["co2_factor"]["value"], F["fuels"]["MDO"]["co2_factor"]["value"])
    if only and only != "ship":
        ship = np.ones(n)
    if only and only != "weather":
        weather = np.ones(n)
    if only and only != "fuel":
        co2_factor = np.full(n, F["fuels"]["MDO"]["co2_factor"]["value"])
    fuel = group["factor"] * (main_t * weather + other_t) * ship
    return fuel, fuel * co2_factor


def budget(main_t, other_t, spec, group, weather_spread=None):
    """Half width of the 5-95% CO2 range, in % of the estimate, per source of uncertainty."""
    best = group["factor"] * (main_t + other_t) * F["fuels"]["MDO"]["co2_factor"]["value"]
    half = lambda only: np.diff(np.percentile(simulate(main_t, other_t, spec, group, only, weather_spread)[1], [5, 95]))[0] / 2 / best * 100
    return {label: half(only) for label, only in SOURCES.items()}


INPUTS = {"Design speed": "design_speed", "Installed engine power": "power", "Weather and hull condition": "resistance",
          "Fuel per kWh": "main_sfc", "CO2 per tonne of fuel": "co2_factor", "Auxiliary engines and boilers": "aux_scale"}


def leverage(draught_ratio, spec):
    """Change in CO2, in %, when one input is 10% higher. Needs no assumption about spreads.

    Taken at 80% of design speed, where neither the full-load cap nor the low-load rule applies.
    """
    x = central_inputs(spec)
    speed = np.array([0.8 * spec["speed"]])
    hours = 1 / speed
    base = voyage_fuel(speed, hours, draught_ratio, spec, x)["co2_t"]
    change = lambda x: (voyage_fuel(speed, hours, draught_ratio, spec, x)["co2_t"] / base - 1) * 100
    return {"Sailing speed, same distance": (voyage_fuel(speed * 1.1, hours / 1.1, draught_ratio, spec)["co2_t"] / base - 1) * 100,
            **{label: change(x | {key: x[key] * 1.1}) for label, key in INPUTS.items()}}
