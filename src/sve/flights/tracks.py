"""Turn raw aircraft traces into complete flights, one point per minute."""
import logging

import numpy as np
import pandas as pd
from openap import nav

from sve.flights.archive import distance_km, height_ft
from sve.flights.weather import REGION

log = logging.getLogger(__name__)
PARIS = ("LFPG", "LFPO")
LOW_FT = 5000  # a complete flight starts and ends below this height
MAX_GAP_MIN = 10  # a longer hole in the track makes the flight unusable
AIRPORT_KM = 15


def points(aircraft):
    """The trace as a table. Heights are pressure altitudes, which is what aircraft fly by."""
    rows, callsign = [], ""
    for p in aircraft["trace"]:
        extra = p[8] if len(p) > 8 and isinstance(p[8], dict) else {}
        callsign = str(extra.get("flight", callsign)).strip()
        if p[3] is not None and p[4] is not None and p[5] is not None:
            rows.append((aircraft["timestamp"] + p[0], p[1], p[2], height_ft(p[3]), p[4], p[5], callsign, p[3] == "ground"))
    t = pd.DataFrame(rows, columns=["unix", "lat", "lon", "alt_ft", "gs_kn", "track", "callsign", "ground"])
    return t.drop_duplicates("unix").sort_values("unix").reset_index(drop=True)


def legs(t):
    """Cut at every stay on the ground and at every hole in the track that begins and ends low."""
    hole = t.unix.diff() > MAX_GAP_MIN * 60
    low = (t.alt_ft < LOW_FT) & (t.alt_ft.shift() < LOW_FT)
    cut = (t.ground != t.ground.shift()) | (hole & low)
    return [g.reset_index(drop=True) for _, g in t.groupby(cut.cumsum()) if not g.ground.iloc[0] and len(g) > 30]


def nearest_airport(lat, lon, table):
    d = distance_km(table.lat.to_numpy(), table.lon.to_numpy(), lat, lon)
    return table.icao.iloc[int(d.argmin())] if d.min() < AIRPORT_KM else None


def airports():
    return pd.read_csv(nav.db_airport).dropna(subset=["icao"]).reset_index(drop=True)


def resample(leg):
    """One point per minute, straight lines in between."""
    minutes = np.arange(np.ceil(leg.unix.iloc[0] / 60) * 60, leg.unix.iloc[-1], 60)
    out = pd.DataFrame({"unix": minutes})
    for c in ["lat", "lon", "alt_ft", "gs_kn"]:
        out[c] = np.interp(minutes, leg.unix, leg[c])
    rad = np.radians(leg.track)  # directions are averaged as arrows, so 359 and 1 give 0
    out["track"] = np.degrees(np.arctan2(np.interp(minutes, leg.unix, np.sin(rad)), np.interp(minutes, leg.unix, np.cos(rad)))) % 360
    out["time"] = pd.to_datetime(out.unix, unit="s")
    return out


def complete(leg):
    inside = leg.lat.between(REGION["south"] + 1, REGION["north"] - 1) & leg.lon.between(REGION["west"] + 1, REGION["east"] - 1)
    return (leg.alt_ft.iloc[0] < LOW_FT and leg.alt_ft.iloc[-1] < LOW_FT and leg.unix.diff().max() <= MAX_GAP_MIN * 60
            and leg.unix.iloc[-1] - leg.unix.iloc[0] > 25 * 60 and inside.all())


def extract(day_aircraft, first_hour, last_landing_hour):
    """Complete flights that left Paris inside the weather window."""
    table, flights = airports(), []
    for a in day_aircraft:
        t = points(a)
        if len(t) < 100:
            continue
        for leg in legs(t):
            start = nearest_airport(leg.lat.iloc[0], leg.lon.iloc[0], table[table.icao.isin(PARIS)])
            if start is None or not complete(leg):
                continue
            begin, end = (pd.to_datetime(u, unit="s") for u in (leg.unix.iloc[0], leg.unix.iloc[-1]))
            if begin.hour < first_hour or end.hour >= last_landing_hour or begin.date() != end.date():
                continue
            calls = leg.callsign[leg.callsign != ""]
            track = resample(leg)
            flights.append({"flight_id": f"{a['icao']}-{begin:%H%M}", "callsign": calls.mode().iloc[0] if len(calls) else a["icao"],
                            "type": a["t"], "from": start, "to": nearest_airport(leg.lat.iloc[-1], leg.lon.iloc[-1], table),
                            "start": begin, "end": end, "track": track,
                            "distance_km": float(distance_km(track.lat[:-1].to_numpy(), track.lon[:-1].to_numpy(),
                                                             track.lat[1:].to_numpy(), track.lon[1:].to_numpy()).sum())})
    log.info("%s complete flights from Paris", len(flights))
    return flights
