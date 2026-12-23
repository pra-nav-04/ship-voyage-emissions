"""What if the ship had sailed the same route at another speed?"""
from sve.emissions import ME, main_engine_load, central_inputs, voyage_fuel

STEPS = (0.95, 0.90, 0.80)


def change_speed(speed, hours, draught_ratio, spec, pace):
    """Relative change in fuel (and CO2) and extra hours when every speed is multiplied by `pace`.

    The study's two limits, no main-engine fuel below 7% load and never more than 98%, are
    switched off: near them a small change in speed would look like a jump in fuel.
    Returns None where the average load would fall below 7%, because the method does not
    cover that.
    """
    load = main_engine_load(speed * pace, draught_ratio, spec["delta"], central_inputs(spec))
    if (load * hours).sum() / hours.sum() < ME["min_load"]:
        return None
    free = lambda k: voyage_fuel(speed * k, hours / k, draught_ratio, spec, limits=False)["fuel_t"]
    return {"pace": pace, "change": free(pace) / free(1.0) - 1, "extra_hours": float(hours.sum() * (1 / pace - 1))}


def saving(change, amount, low, high):
    """Tonnes saved with the likely range. The unknowns about the ship scale both speeds alike,
    so the saving in % is much more certain than the tonnes."""
    return tuple(-change * x for x in (amount, low, high))
