"""What the wind and current of the day did to each voyage.

Data: Open-Meteo (CC BY 4.0, free for non-commercial use), hourly, on a half-degree grid.
"""
import json
import logging
import time
import urllib.error
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

from sve.config import DATA
from sve.emissions import F, ME, central_inputs, load_correction, main_engine_load
from sve.registers import TLS

log = logging.getLogger(__name__)
W = {k: v["value"] for k, v in F["weather"].items()}
WIND = ("https://archive-api.open-meteo.com/v1/archive", ["wind_speed_10m", "wind_direction_10m"])
CURRENT = ("https://marine-api.open-meteo.com/v1/marine", ["ocean_current_velocity", "ocean_current_direction"])
G = 9.80665


def cell(x):
    return (np.asarray(x) * 2).round() / 2


def request(source, cells, first, last):
    url, names = source
    q = urllib.parse.urlencode({"latitude": ",".join(map(str, cells.lat)), "longitude": ",".join(map(str, cells.lon)),
                                "hourly": ",".join(names), "start_date": first, "end_date": last, "wind_speed_unit": "ms"})
    with urllib.request.urlopen(f"{url}?{q}", timeout=60, context=TLS) as r:
        answer = json.load(r)
    answer = answer if isinstance(answer, list) else [answer]
    if answer[0]["hourly_units"][names[0]] != "m/s":
        raise ValueError(f"expected m/s, got {answer[0]['hourly_units'][names[0]]}")
    return pd.concat(pd.DataFrame(a["hourly"]).assign(lat=c.lat, lon=c.lon).astype(dict.fromkeys(names, float))
                     for a, c in zip(answer, cells.itertuples()))


def load(points):
    """Hourly wind and current for every cell the ships crossed, or None if the service does not answer."""
    first, last = points.ts.min().date().isoformat(), points.ts.max().date().isoformat()
    path = DATA / f"weather-{first}-{last}.csv.gz"
    if path.exists():
        return pd.read_csv(path, parse_dates=["time"])
    cells = pd.DataFrame({"lat": cell(points.lat), "lon": cell(points.lon)}).drop_duplicates()
    parts = []
    try:
        for i in range(0, len(cells), 50):
            wind, current = (request(s, cells[i:i + 50], first, last) for s in (WIND, CURRENT))
            parts.append(wind.merge(current, on=["time", "lat", "lon"]))
            time.sleep(1)  # stay far below the limit of the free service
    except (urllib.error.URLError, TimeoutError, KeyError, ValueError) as e:
        log.warning("no weather data (%s); the assumed weather spread is used instead", e)
        return None
    w = pd.concat(parts)
    w["time"] = pd.to_datetime(w.time)
    w.to_csv(path, index=False)
    log.info("weather loaded for %s cells", len(cells))
    return w


def attach(points, w):
    """Give every position the wind and current (m/s) of its cell and hour."""
    keys = points.assign(time=points.ts.dt.round("h"), clat=cell(points.lat), clon=cell(points.lon))[["time", "clat", "clon"]]
    found = keys.merge(w.rename(columns={"lat": "clat", "lon": "clon"}), on=["time", "clat", "clon"], how="left")
    for c in ["wind_speed_10m", "wind_direction_10m", "ocean_current_velocity", "ocean_current_direction"]:
        points[c] = found[c].fillna(0).to_numpy()  # cells over land have no current
    return points


def beaufort(wind):
    """From wind speed in m/s, by the defining relation v = 0.836 * B^1.5."""
    return (np.asarray(wind, float) / 0.836) ** (2 / 3)


def speed_loss(wind, angle, speed_kn, ship_type, length, displacement):
    """Share of speed lost at the same engine power (Kwon). `angle` 0 means wind from ahead."""
    bn, fn = beaufort(wind), speed_kn * 0.514444 / np.sqrt(G * length)
    direction = np.zeros_like(bn)
    for d in reversed(W["direction"]):
        direction = np.where(angle <= d["upto_deg"], (d["a"] - d["b"] * (bn - d["c"]) ** 2) / 2, direction)
    a, b, c = W["speed_reduction"][W["block_coefficient"][ship_type]]
    p, q = W["form"].get(ship_type, W["form"]["other"])
    loss = direction * (a + b * fn + c * fn**2) * (p * bn + bn**6.5 / (q * displacement ** (2 / 3))) / 100
    return np.clip(loss, 0, W["max_speed_loss"])


def bearing(lat, lon):
    """Direction of travel between consecutive points, degrees from north."""
    lat, lon = np.radians(lat), np.radians(lon)
    dx = np.diff(lon) * np.cos((lat[1:] + lat[:-1]) / 2)
    return np.degrees(np.arctan2(dx, np.diff(lat))) % 360


def between(a, b):
    return np.abs((a - b + 180) % 360 - 180)


def effect(points, speed, hours, draught_ratio, draught, v, spec):
    """Main-engine fuel with the wind and current of the day, relative to the study's average weather."""
    course = bearing(points.lat.to_numpy(), points.lon.to_numpy())
    p = points.iloc[1:]
    current = p.ocean_current_velocity * np.cos(np.radians(p.ocean_current_direction - course)) / 0.514444
    water = np.clip(speed - current.to_numpy(), 0, None)
    displacement = v.length * v.beam * draught * W["block_coefficient"][v.ship_type]
    loss = speed_loss(p.wind_speed_10m.to_numpy(), between(p.wind_direction_10m.to_numpy(), course), water, v.ship_type, v.length, displacement)

    x = central_inputs(spec)
    calm = x | {"resistance": 1 / ME["fouling_efficiency"]}

    def fuel(load):
        load = np.where(load > 1, ME["capped_load"], load)
        return (load * hours * load_correction(load)).sum()

    average = fuel(main_engine_load(speed, draught_ratio, spec["delta"], x))
    # holding `water` knots in this weather takes the power of water / (1 - loss) knots in calm sea
    actual = fuel(main_engine_load(water / (1 - loss), draught_ratio, spec["delta"], calm))
    return actual / average if average else np.nan
