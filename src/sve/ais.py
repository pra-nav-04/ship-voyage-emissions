"""Download one day of AIS data and keep only what the model needs.

A raw day is about 600 MB zipped. The filtered file is a few MB and stays in data/days.
"""
import logging
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from itertools import repeat

import numpy as np
import pandas as pd

from sve.config import DATA, DataError, check

log = logging.getLogger(__name__)
URL = "http://aisdata.ais.dk.s3.eu-central-1.amazonaws.com/aisdk-{day}.zip"
COLUMNS = {"# Timestamp": "ts", "Type of mobile": "mobile", "MMSI": "mmsi", "Latitude": "lat", "Longitude": "lon",
           "SOG": "sog", "IMO": "imo", "Name": "name", "Width": "beam", "Length": "length", "Draught": "draught"}
MAX_JUMP_KN = 50  # no ship in this model moves this fast, so the position is wrong


def day_file(day):
    return DATA / "days" / f"{day}.csv.gz"


def download(day):
    """Fetch the raw zip unless it is there already."""
    target = DATA / "raw" / f"aisdk-{day}.zip"
    if target.exists():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(".part")
    log.info("%s: downloading", day)
    try:
        with urllib.request.urlopen(URL.format(day=day), timeout=60) as response, open(part, "wb") as out:
            expected = int(response.headers["Content-Length"])
            while block := response.read(1 << 20):
                out.write(block)
    except urllib.error.HTTPError as e:
        raise DataError(f"{day}: no AIS file ({e.code}). See http://aisdata.ais.dk for the days on offer") from e
    check(part.stat().st_size == expected, f"{day}: download is incomplete, run again")
    part.rename(target)  # a broken download never looks finished
    return target


def filter_day(day, zip_path, target, imos):
    """Class A reports of the wanted ships, one per ship and minute."""
    parts = []
    try:
        chunks = pd.read_csv(zip_path, usecols=list(COLUMNS), chunksize=1_000_000, dtype={"IMO": str}, compression="zip")
        for chunk in chunks:
            chunk = chunk.rename(columns=COLUMNS)
            chunk["imo"] = pd.to_numeric(chunk.imo, errors="coerce")
            parts.append(chunk[chunk.mobile.eq("Class A") & chunk.imo.isin(imos)])
    except (zipfile.BadZipFile, ValueError) as e:
        raise DataError(f"{zip_path.name} cannot be read ({e}). Delete it and run again") from e
    p = clean(pd.concat(parts))
    check(p.ts.dt.hour.nunique() == 24, f"{day}: AIS file has reports in only {p.ts.dt.hour.nunique()} of 24 hours")
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(".part")
    p.to_csv(part, index=False, compression="gzip")
    part.rename(target)
    return len(p)


def clean(p):
    p = p.drop(columns="mobile", errors="ignore")
    p["ts"] = pd.to_datetime(p["ts"], format="%d/%m/%Y %H:%M:%S")
    p = p[p.lat.between(-90, 90) & p.lon.between(-180, 180) & p.sog.between(0, 60)]
    p = p.astype({"imo": int}).sort_values(["mmsi", "ts"])
    p = p[~p.assign(minute=p.ts.dt.floor("min")).duplicated(["mmsi", "minute"])]  # also removes duplicate timestamps
    keep = [ok for _, ship in p.groupby("mmsi", sort=False) for ok in plausible(ship)]
    return p[np.array(keep, bool)]


def haversine_nm(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371.0088 / 1.852 * np.arcsin(np.sqrt(h))


def plausible(ship):
    """False for positions that need more than MAX_JUMP_KN from the last good one."""
    keep, last = [], None
    for lat, lon, t in zip(ship.lat, ship.lon, ship.ts):
        ok = last is None or haversine_nm(*last[:2], lat, lon) <= MAX_JUMP_KN * (t - last[2]).total_seconds() / 3600
        keep.append(ok)
        if ok:
            last = (lat, lon, t)
    return keep


def prepare(days, imos, keep_raw=False):
    """Make sure the filtered file of every day exists. Finished days are skipped."""
    missing = [d for d in days if not day_file(d).exists()]
    if not missing:
        return
    with ThreadPoolExecutor(4) as pool:
        zips = list(pool.map(download, missing))
    with ProcessPoolExecutor(4) as pool:
        for day, path, n in zip(missing, zips, pool.map(filter_day, missing, zips, map(day_file, missing), repeat(set(imos)))):
            log.info("%s: %s positions kept", day, f"{n:,}")
            if not keep_raw:
                path.unlink()
