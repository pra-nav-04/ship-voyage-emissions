"""CO2 and contrail warming of real flights: `sve flights`."""
import logging

FIRST, LAST = 5, 23  # hours of weather to load, UTC


def run(day):
    from openap import nav, prop

    from sve.flights import archive, estimate, report, tracks, weather
    from sve.flights.config import check, factors

    for noisy in ("pycontrails", "gcsfs", "fsspec"):
        logging.getLogger(noisy).setLevel(logging.ERROR)
    paris = [(nav.airport(c)["lat"], nav.airport(c)["lon"]) for c in tracks.PARIS]
    types = {t for t in prop.available_aircraft() if prop.aircraft(t).get("pax")}
    archive.fetch(day, types, paris)
    sky = weather.fetch(day, FIRST, LAST)
    # contrails need weather for some hours after the last landing
    found = tracks.extract(archive.read(day), FIRST, LAST + 1 - factors()["contrail_max_hours"]["value"])
    check(len(found) >= 10, f"only {len(found)} complete flights on {day}")
    table, good, points, totals, draws, skipped, (met, rad) = estimate.estimate(found, sky)
    shifted = estimate.what_if(table, good, sky, met, rad)
    report.build(day, table, good, points, totals, draws, shifted, skipped, met)
