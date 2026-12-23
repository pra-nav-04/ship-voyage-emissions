"""Build reference/ships.csv from the EU MRV register and Wikidata.

The first run builds the file. After that it stays fixed, so results can be repeated, until
you refresh it with:  uv run sve registers

It is not in git: both sources are free to use, but I found no clear permission to
republish the EU data.
"""
import csv
import io
import json
import logging
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date

import certifi
import pandas as pd

from sve.config import SHIPS, DataError, check
from sve.emissions import F

log = logging.getLogger(__name__)
MRV = "https://mrv.emsa.europa.eu/api/public-emission-report"
MRV_YEAR = 2025
WIKIDATA = "https://query.wikidata.org/sparql"
# P458 IMO number, P1093 gross tonnage, P571 inception, P729 service entry
QUERY = """SELECT ?imo (MAX(?g) AS ?tonnage) (MIN(YEAR(?d)) AS ?built) WHERE {
  ?ship wdt:P458 ?imo . OPTIONAL { ?ship wdt:P1093 ?g } OPTIONAL { ?ship wdt:P571|wdt:P729 ?d } } GROUP BY ?imo"""
# certifi, because the system certificate file can lack the root that EMSA uses
TLS = ssl.create_default_context(cafile=certifi.where())


WAITS = (70, 140, 300)  # Wikidata sometimes allows one request a minute


def get(url):
    request = urllib.request.Request(url, headers={"User-Agent": "ship-voyage-emissions/1.0", "Accept": "text/csv, */*"})
    for wait in (*WAITS, None):
        try:
            with urllib.request.urlopen(request, timeout=180, context=TLS) as response:
                return response.read()
        except urllib.error.URLError as e:  # also covers HTTP errors such as 429, too many requests
            if wait is not None:
                log.warning("%s did not answer (%s); next try in %s s", url.split("?")[0], e, wait)
                time.sleep(wait)
                continue
            raise DataError(f"{url.split('?')[0]} did not answer ({e}). Try again later; an existing "
                            "reference/ships.csv is unchanged") from e


def read_mrv(content):
    m = pd.read_excel(io.BytesIO(content), header=2)
    columns = {"IMO Number": "imo", "Ship type": "ship_type", "Total fuel consumption [m tonnes]": "fuel",
               "Total CO₂ emissions [m tonnes]": "co2",
               "CO₂ emissions which occurred within ports under a MS jurisdiction [m tonnes]": "port",
               "Time spent at sea [hours]": "hours", "Fuel consumption per distance [kg / n mile]": "kg_per_nm"}
    check(set(columns) <= set(m.columns), "EMSA changed the MRV column names; update registers.read_mrv")
    m = m[list(columns)].rename(columns=columns)
    for c in m.columns.drop("ship_type"):
        m[c] = pd.to_numeric(m[c], errors="coerce")
    m = m[m.ship_type.isin(F["ship_types"])].dropna(subset=["imo"]).drop_duplicates("imo", keep=False)
    # Reported CO2 / fuel shows the fuel. Below 3.08 the ship burns a lot of LNG, methanol
    # or biofuel, which this model does not cover.
    m = m[(m.co2 / m.fuel).between(3.08, 3.25)]
    m = m[~m.imo.isin(F["excluded_ships"])]
    # what the calibration needs: fuel per mile at sea, and the average speed behind it
    m["reported_kg_per_nm"] = m.kg_per_nm * (1 - (m.port / m.co2).fillna(0))
    m["reported_speed"] = m.fuel * 1000 / m.kg_per_nm / m.hours
    return m[["imo", "ship_type", "reported_kg_per_nm", "reported_speed"]].astype({"imo": int})


def refresh():
    files = json.loads(get(f"{MRV}/downloadable-files"))["results"]
    version = next(f["version"] for f in files if f["reportingPeriod"] == MRV_YEAR)
    log.info("MRV %s version %s", MRV_YEAR, version)
    mrv = get(f"{MRV}/reporting-period-document/binary/{MRV_YEAR}/{version}")
    wiki = get(WIKIDATA + "?" + urllib.parse.urlencode({"query": QUERY}))
    combine(mrv, wiki, version)


def combine(mrv, wiki, version):
    wiki = pd.read_csv(io.BytesIO(wiki))
    for c in ["imo", "tonnage", "built"]:  # some entries hold text or "unknown value" links
        wiki[c] = pd.to_numeric(wiki[c], errors="coerce")
    wiki = wiki.dropna(subset=["imo"]).drop_duplicates("imo", keep=False)[["imo", "tonnage", "built"]]
    ships = read_mrv(mrv).merge(wiki, on="imo", how="left").sort_values("imo")
    ships["built"] = ships.built.where(ships.built.between(1950, date.today().year))
    check(len(ships) > 5000, f"only {len(ships)} ships in the register, expected over 5000")
    save(ships, {"mrv": f"EU MRV {MRV_YEAR}, version {version}", "wikidata": "gross tonnage and build year, CC0",
                 "fetched": date.today().isoformat(), "ships": len(ships)})


def save(ships, sources):
    SHIPS.parent.mkdir(exist_ok=True)
    ships.round({"tonnage": 0, "reported_kg_per_nm": 3, "reported_speed": 3}).astype({"tonnage": "Int64", "built": "Int64"}).to_csv(SHIPS, index=False, quoting=csv.QUOTE_MINIMAL)
    (SHIPS.parent / "sources.json").write_text(json.dumps(sources, indent=2) + "\n")
    log.info("%s ships written to %s", len(ships), SHIPS)


def read():
    if not SHIPS.exists():
        log.info("first run: building the ship register")
        refresh()
    ships = pd.read_csv(SHIPS)
    # a ferry's size class is in gross tonnage, so it cannot be modelled without it
    return ships[(ships.ship_type != "Ro-pax ship") | ships.tonnage.notna()]
