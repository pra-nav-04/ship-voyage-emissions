"""Split positions into voyages (in PostGIS) and estimate each one."""
import logging

import numpy as np
import pandas as pd
import psycopg

from sve.calibrate import calibrate, correction, learned_factors
from sve.config import ROOT, check
from sve.emissions import ME, ship_spec, voyage_fuel
from sve import weather
from sve.uncertainty import simulate

log = logging.getLogger(__name__)
SPLIT = {
    "stop_kn": 0.5,  # GPS noise makes a moored ship look like it drifts slower than this
    "stop_minutes": 30,  # longer than waiting for a lock or pilot, shorter than a port call
    "gap_minutes": 60,  # ships here are heard every few seconds, so an hour of silence means out of coverage
    "bridge_hours": 6,  # a ship that clearly kept sailing may be silent for this long
    "min_distance_nm": 20,  # leaves out shifting between berths
    "ferry_stop_minutes": 5,  # some Puttgarden calls take less than ten minutes
    "ferry_min_distance_nm": 2,  # Helsingor to Helsingborg is about 2.5 nm
}
MAX_SIZE_MISFIT = 0.25  # length and beam together are more than 25% off any typical ship


def split_voyages(con, **changes):
    sql = (ROOT / "sql" / "03_split_voyages.sql").read_text()
    psycopg.ClientCursor(con).execute(sql, SPLIT | changes)


def segments(points):
    """Speed and duration between consecutive reports of one voyage."""
    sog = points.sog.to_numpy(float)
    hours = points.ts.diff().dt.total_seconds().to_numpy()[1:] / 3600
    return (sog[1:] + sog[:-1]) / 2, hours


def fetch(con, sql):
    cur = con.execute(sql)
    return pd.DataFrame(cur.fetchall(), columns=[c.name for c in cur.description])


def usable_ships(con):
    """Ships whose class average can describe them, with size and typical draught."""
    s = fetch(con, """
        SELECT s.*, d.draught AS usual_draught, d.usual_speed, d.top_speed
        FROM ships s JOIN (
            SELECT mmsi, percentile_cont(0.5) WITHIN GROUP (ORDER BY draught) AS draught,
                   avg(sog) AS usual_speed,
                   percentile_cont(0.95) WITHIN GROUP (ORDER BY sog) AS top_speed
            FROM positions WHERE sog > 5 GROUP BY mmsi) d USING (mmsi)""")
    specs = pd.DataFrame([ship_spec(r.ship_type, r.length, r.beam, r.tonnage, r.built) for r in s.itertuples()])
    s = s.join(specs[["capacity", "dwt", "design_draught", "size_misfit", "power", "speed"]]).rename(columns={"speed": "design_speed"})
    s["draught_ratio"] = (s.usual_draught / s.design_draught).fillna(1.0)
    odd_size = s.size_misfit > MAX_SIZE_MISFIT
    # The study's own limit for believable speeds. High-speed catamarans fail it: a
    # normal ferry's engine says nothing about them.
    too_fast = s.top_speed > ME["max_speed_ratio"] * s.design_speed
    log.info("left out: %s ships of unusual size, %s much faster than their class (%s)", odd_size.sum(), too_fast.sum(),
             ", ".join(sorted(s[too_fast].name.astype(str))))
    return s[~odd_size & ~too_fast].reset_index(drop=True)


def draught_ratio(v):
    """Actual / design draught. Unknown counts as fully loaded."""
    return v.draught / v.design_draught if pd.notna(v.draught) and pd.notna(v.design_draught) else 1.0


def weather_effect(v, points):
    """Main-engine fuel in the weather of the day / in average weather."""
    speed, hours = segments(points)
    # ferries send no usable design draught; a fifth of the beam is only used for the hull volume
    draught = v.draught if pd.notna(v.draught) else v.design_draught if pd.notna(v.design_draught) else v.beam / 5
    return weather.effect(points, speed, hours, draught_ratio(v), draught, v, ship_spec(v.ship_type, v.length, v.beam, v.tonnage, v.built))


def estimate(v, points, calibration, weather_spread=None):
    """Fuel and CO2 of one voyage: published method, corrected value and likely range."""
    spec = ship_spec(v.ship_type, v.length, v.beam, v.tonnage, v.built)
    speed, hours = segments(points)
    known = pd.notna(v.draught) and pd.notna(v.design_draught)
    ratio = draught_ratio(v)
    published = voyage_fuel(speed, hours, ratio, spec)
    group = correction(v, calibration)
    fuel, co2 = simulate(published["main_t"], published["aux_t"] + published["boiler_t"], spec, group,
                         weather_spread=weather_spread)
    # share of CO2 inside 12 nm: run the same model on only those segments
    inside = points.national.to_numpy(bool)[1:]
    national = voyage_fuel(speed[inside], hours[inside], ratio, spec)["co2_t"]
    total = published["co2_t"]
    return {
        **{f"published_{k}": x for k, x in published.items()}, "factor": group["factor"], "method": group["method"],
        "draught_known": known, "voyage_draught_ratio": ratio, "hours": hours.sum(),
        "mean_speed": (speed * hours).sum() / hours.sum(), "log_nm": (speed * hours).sum(),
        "fuel_t": published["fuel_t"] * group["factor"], "co2_t": total * group["factor"],
        **dict(zip(["fuel_low", "fuel_high"], np.percentile(fuel, [5, 95]))),
        **dict(zip(["co2_low", "co2_high"], np.percentile(co2, [5, 95]))),
        "national_share": national / total if total else np.nan,
        # the study counts no main-engine fuel below 7% load; how much does that leave out?
        "no_floor_co2_t": voyage_fuel(speed, hours, ratio, spec, min_load=0)["co2_t"] * group["factor"],
    }


def estimate_all(con, register):
    split_voyages(con)
    ships = usable_ships(con)
    calibration, held_out = calibrate(ships, register)
    ships["learned_factor"] = learned_factors(ships, register, calibration)
    voyages = fetch(con, """SELECT voyage_id, mmsi, kind, started, ended, reports, start_reason, end_reason,
                                   draught, distance_nm, bridged_nm FROM voyages ORDER BY voyage_id""")
    voyages = voyages.merge(ships, on="mmsi").sort_values("voyage_id").reset_index(drop=True)
    points = fetch(con, """
        SELECT voyage_id, p.ts, p.sog, p.national,
               ST_X(p.geog::geometry) AS lon, ST_Y(p.geog::geometry) AS lat
        FROM voyages v JOIN voyage_points USING (mmsi, voyage_no) JOIN positions p USING (mmsi, ts)
        ORDER BY voyage_id, p.ts""")
    sky = weather.load(points)
    if sky is not None:
        points = weather.attach(points, sky)
    tracks = {i: g for i, g in points.groupby("voyage_id")}
    spread = {}
    voyages["weather_effect"] = np.nan
    if sky is not None:
        voyages["weather_effect"] = [weather_effect(v, tracks[v.voyage_id]) for v in voyages.itertuples()]
        e = voyages.weather_effect.dropna()
        for t, g in e.groupby(voyages.ship_type):  # short ferry trips feel the wind differently from long hauls
            spread[t] = np.quantile(g / g.mean(), np.linspace(0, 1, 400)).tolist()
        log.info("weather of the day / average weather, main-engine fuel: mean %.2f, 5-95%% %.2f to %.2f", e.mean(), *e.quantile([.05, .95]))
    calibration["weather_spread"] = spread
    rows = [estimate(v, tracks[v.voyage_id], calibration, spread.get(v.ship_type)) for v in voyages.itertuples()]
    voyages = voyages.join(pd.DataFrame(rows))
    check_results(voyages)
    save(con, voyages)
    log.info("%s voyages of %s ships: %s", len(voyages), voyages.mmsi.nunique(), voyages.kind.value_counts().to_dict())
    return voyages, tracks, calibration, held_out


def save(con, v):
    """Results table for the API and dashboard."""
    con.execute((ROOT / "sql" / "04_results.sql").read_text())
    columns = [c.name for c in con.execute("SELECT * FROM results LIMIT 0").description]
    with con.cursor().copy(f"COPY results ({', '.join(columns)}) FROM STDIN") as cp:
        for row in v[columns].itertuples(index=False):
            cp.write_row([None if pd.isna(x) else x for x in row])


def check_results(v):
    """Refuse to publish numbers that cannot be right."""
    check(len(v) > 0, "no voyages found; load more days")
    bad = v[["fuel_t", "co2_t", "co2_low", "co2_high", "distance_nm"]].isna().any(axis=1)
    check(not bad.any(), f"{bad.sum()} voyages have missing results")
    check((v.co2_low <= v.co2_high).all() and (v.co2_t >= 0).all(), "a likely range is upside down or negative")
    agreement = (v.log_nm / v.distance_nm).median()
    check(0.95 < agreement < 1.05, f"speed x time gives {agreement:.2f} of the distance on the map; they should agree")
