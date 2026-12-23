"""Pick flights near one airport out of a day of aircraft positions.

The adsb.lol archive holds every aircraft it heard on a day, about 3.5 GB. It is read as a
stream: only the matching aircraft are kept, the rest is never written to disk.
Data: adsb.lol, Open Database License (ODbL) 1.0.
"""
import gzip
import io
import json
import logging
import ssl
import tarfile
import urllib.error
import urllib.request

import certifi
import numpy as np

from sve.flights.config import DATA, DataError

log = logging.getLogger(__name__)
RELEASE = "https://api.github.com/repos/adsblol/globe_history_{year}/releases/tags/v{day}-planes-readsb-prod-0"
TLS = ssl.create_default_context(cafile=certifi.where())
MIN_AIRCRAFT = 20_000  # a normal day has far more
NEAR_KM, LOW_FT = 12, 4000  # a take-off or landing passes the airport this close and this low


def open_url(url):
    request = urllib.request.Request(url, headers={"User-Agent": "ship-voyage-emissions/1.0"})
    try:
        return urllib.request.urlopen(request, timeout=120, context=TLS)
    except urllib.error.URLError as e:
        raise DataError(f"{url} did not answer ({e}); try again later") from e


class Joined(io.RawIOBase):
    """Reads the parts of a split file as one stream."""

    def __init__(self, urls):
        self.urls, self.part = list(urls), None

    def readable(self):
        return True

    def readinto(self, buffer):
        while True:
            if self.part is None:
                if not self.urls:
                    return 0
                self.part = open_url(self.urls.pop(0))
            block = self.part.read(len(buffer))
            if block:
                buffer[:len(block)] = block
                return len(block)
            self.part = None


def distance_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371.0088 * np.arcsin(np.sqrt(h))


def height_ft(value):
    return 0 if value == "ground" else value


def touches(trace, airports):
    """Did this aircraft fly low near one of the airports?"""
    low = [(p[1], p[2]) for p in trace if p[3] is not None and height_ft(p[3]) < LOW_FT]
    if not low:
        return False
    lat, lon = np.array(low, float).T
    return any((distance_km(lat, lon, *a) < NEAR_KM).any() for a in airports)


def day_file(day):
    return DATA / f"aircraft-{day}.jsonl.gz"


def fetch(day, types, airports):
    target = day_file(day)
    if target.exists():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    with open_url(RELEASE.format(year=day[:4], day=day.replace("-", "."))) as r:
        parts = sorted((a["name"], a["browser_download_url"]) for a in json.load(r)["assets"])
    stream = io.BufferedReader(Joined(url for _, url in parts), 1 << 20)
    part, seen, kept = target.with_suffix(".part"), 0, 0
    with tarfile.open(fileobj=stream, mode="r|") as tar, gzip.open(part, "wt") as out:
        for member in tar:
            if "/trace_full_" not in member.name:
                continue
            content = tar.extractfile(member).read()
            aircraft = json.loads(gzip.decompress(content) if content[:2] == b"\x1f\x8b" else content)
            seen += 1
            if seen % 10000 == 0:
                log.info("%s aircraft read, %s kept", seen, kept)
            if str(aircraft.get("t", "")).lower() in types and touches(aircraft["trace"], airports):
                out.write(json.dumps(aircraft) + "\n")
                kept += 1
    if seen < MIN_AIRCRAFT:
        raise DataError(f"only {seen} aircraft in the archive of {day}; the download was probably cut off, run again")
    part.rename(target)
    log.info("%s: kept %s of %s aircraft", day, kept, seen)
    return target


def read(day):
    with gzip.open(day_file(day), "rt") as f:
        return [json.loads(line) for line in f]
