"""Fill PostGIS from the filtered day files. Everything is rebuilt each time, inside the
caller's transaction, so a failed run leaves the previous data in place."""
import json
import logging
import urllib.request

import pandas as pd

from sve.ais import day_file
from sve.config import DATA, ROOT, check
from sve.registers import TLS

log = logging.getLogger(__name__)
COUNTRIES = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/v5.1.2/geojson/ne_10m_admin_0_countries.geojson"
SHIP_COLUMNS = ["mmsi", "imo", "name", "length", "beam", "ship_type", "tonnage", "built", "reported_kg_per_nm", "reported_speed"]


def countries_file():
    path = DATA / "raw" / "ne_10m_admin_0_countries_v5.1.2.geojson"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(COUNTRIES, timeout=120, context=TLS) as response:
            content = response.read()
        json.loads(content)  # do not keep a broken file
        path.write_bytes(content)
    return path


def read_days(days):
    parts = [pd.read_csv(day_file(d), parse_dates=["ts"]) for d in days]
    sizes = pd.Series([len(p) for p in parts], index=days)
    odd = sizes[(sizes < sizes.median() * 0.5) | (sizes > sizes.median() * 2)]
    check(odd.empty, f"unusual number of positions: {odd.to_dict()}, median {sizes.median():.0f}. Delete these files in "
                     f"{day_file(days[0]).parent} to fetch them again, or leave the days out")
    return pd.concat(parts)


def ship_table(ais, register):
    # static data is repeated in many reports; the most common value beats typos
    mode = lambda s: s.mode().iloc[0] if s.notna().any() else None
    ships = ais.groupby("mmsi")[["imo", "name", "length", "beam"]].agg(mode).reset_index()
    ships = ships.merge(register, on="imo").dropna(subset=["length", "beam"])
    ships = ships[(ships.length > 50) & (ships.beam > 5)]
    # two transponders claiming one IMO number: keep the one with more reports
    ships["n"] = ships.mmsi.map(ais.mmsi.value_counts())
    return ships.sort_values("n", ascending=False).drop_duplicates("imo")[SHIP_COLUMNS]


def none(v):
    return None if pd.isna(v) else v


def load(con, days, register):
    ais = read_days(days)
    ships = ship_table(ais, register)
    check(len(ships) > 0, "no ship of the register was seen on these days")
    ais = ais[ais.mmsi.isin(ships.mmsi)]
    ais["draught"] = ais.draught.where(ais.draught.between(1, 25))

    con.execute((ROOT / "sql" / "01_schema.sql").read_text())
    with con.cursor().copy(f"COPY ships ({', '.join(SHIP_COLUMNS)}) FROM STDIN") as cp:
        for r in ships.itertuples(index=False):
            r = r._asdict() | {"built": None if pd.isna(r.built) else int(r.built)}
            cp.write_row([none(v) for v in r.values()])
    with con.cursor().copy("COPY positions (mmsi, ts, sog, draught, geog) FROM STDIN") as cp:
        for mmsi, ts, sog, draught, lat, lon in ais[["mmsi", "ts", "sog", "draught", "lat", "lon"]].itertuples(index=False):
            cp.write_row([mmsi, ts, sog, none(draught), f"SRID=4326;POINT({lon} {lat})"])
    for f in json.loads(countries_file().read_text())["features"]:
        con.execute("INSERT INTO countries VALUES (%s, ST_Multi(ST_MakeValid(ST_GeomFromGeoJSON(%s))))",
                    (f["properties"]["ADMIN"], json.dumps(f["geometry"])))
    con.execute((ROOT / "sql" / "02_territorial_waters.sql").read_text())
    log.info("%s ships, %s positions loaded", len(ships), f"{len(ais):,}")
