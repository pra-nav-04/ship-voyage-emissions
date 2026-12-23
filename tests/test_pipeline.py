"""The whole pipeline on one invented day: raw zip in, report out. Needs PostGIS.

Uses its own database and temporary folders, so real data and results stay as they are.
"""
import json
import zipfile
from datetime import date

import numpy as np
import pandas as pd
import psycopg
import pytest

from sve import ais, calibrate, cli, config, load, registers, report, weather
from sve.config import DB, DataError
from sve.emissions import F

DAY = "2026-01-05"
SIZES = {"Bulk carrier": (190, 32), "Container ship": (134, 22), "Oil tanker": (244, 42), "Chemical tanker": (144, 23),
         "Ro-pax ship": (170, 27)}


def invented_register():
    """1000 ships whose fuel follows a simple rule with 10% scatter."""
    rng, rows = np.random.default_rng(3), []
    tonnage = {"Bulk carrier": 28_000, "Container ship": 9_000, "Oil tanker": 60_000, "Chemical tanker": 11_500, "Ro-pax ship": 24_000}
    for t, size in tonnage.items():
        gt, speed = size * rng.lognormal(0, 0.4, 200), rng.uniform(9, 15, 200)
        fuel = 80 * (gt / 28_000) ** 0.6 * (speed / 12) ** 1.8 * rng.lognormal(0, 0.1, 200)
        rows.append(pd.DataFrame({"ship_type": t, "reported_kg_per_nm": fuel, "reported_speed": speed,
                                  "tonnage": gt.round(), "built": rng.integers(1995, 2024, 200)}))
    ships = pd.concat(rows, ignore_index=True)
    return ships.assign(imo=9_000_000 + ships.index)


def raw_day(register):
    """30 ships of each type: four hours in port, ten hours at 12 knots, then in port again."""
    ships = register.groupby("ship_type").head(30).reset_index(drop=True)
    minutes = np.arange(0, 1440, 5)
    sog = np.where((minutes >= 240) & (minutes < 840), 12.0, 0.0)
    lat = 55 + np.concatenate([[0], np.cumsum((sog[1:] + sog[:-1]) / 2 * 5 / 60 / 60)])
    stamps = (pd.Timestamp(DAY) + pd.to_timedelta(minutes, "min")).strftime("%d/%m/%Y %H:%M:%S")
    return pd.concat(pd.DataFrame({
        "# Timestamp": stamps, "Type of mobile": "Class A", "MMSI": 200_000_000 + i, "Latitude": lat, "Longitude": 11.0,
        "SOG": sog, "IMO": r.imo, "Name": f"SHIP {i}", "Width": SIZES[r.ship_type][1], "Length": SIZES[r.ship_type][0],
        "Draught": 7.0}) for i, r in enumerate(ships.itertuples()))


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    try:
        admin = psycopg.connect(DB, connect_timeout=3, autocommit=True)
    except psycopg.OperationalError:
        pytest.skip("PostGIS is not running")
    admin.execute("DROP DATABASE IF EXISTS sve_test")
    admin.execute("CREATE DATABASE sve_test")
    for module in (ais, load):
        monkeypatch.setattr(module, "DATA", tmp_path)
    monkeypatch.setattr(calibrate, "CALIBRATION", tmp_path / "calibration.json")
    monkeypatch.setattr(report, "OUT", tmp_path / "report")
    monkeypatch.setattr(report, "ROOT", tmp_path)
    monkeypatch.setattr(weather, "load", lambda points: None)  # no internet in tests
    monkeypatch.setattr(cli, "DB", DB.rsplit("/", 1)[0] + "/sve_test")
    monkeypatch.setattr(config, "DB", DB.rsplit("/", 1)[0] + "/sve_test")
    monkeypatch.setattr(registers, "SHIPS", tmp_path / "ships.csv")
    invented_register().to_csv(tmp_path / "ships.csv", index=False)
    for name in ("README.md", "INTERVIEW_NOTES.md"):
        (tmp_path / name).write_text("<!-- results --><!-- end results -->")
    land = {"type": "Polygon", "coordinates": [[[9, 54], [10.9, 54], [10.9, 58], [9, 58], [9, 54]]]}
    countries = tmp_path / "countries.json"
    countries.write_text(json.dumps({"features": [{"properties": {"ADMIN": "Testland"}, "geometry": land}]}))
    monkeypatch.setattr(load, "countries_file", lambda: countries)
    (tmp_path / "raw").mkdir()
    yield tmp_path
    admin.execute("DROP DATABASE sve_test WITH (FORCE)")
    admin.close()


def test_raw_day_to_report(sandbox):
    raw = sandbox / "raw" / f"aisdk-{DAY}.zip"
    with zipfile.ZipFile(raw, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(f"aisdk-{DAY}.csv", raw_day(invented_register()).to_csv(index=False))
    for _ in range(2):  # the second run must reuse the day file and give the same answer
        cli.run(date.fromisoformat(DAY), 1)
        v = pd.read_csv(sandbox / "report" / "voyages.csv")
        assert len(v) == 150 and (v.kind == "complete").all()
        assert v.distance_nm.between(119, 122).all()  # ten hours at 12 knots, small ellipsoid difference
        assert (v.co2_low < v.co2_t).all() and (v.co2_t < v.co2_high).all()
        assert v.national_share.between(0.99, 1).all()  # the track runs 0.1 degrees off Testland
    assert not raw.exists()  # raw files are removed once filtered
    page = (sandbox / "report" / "report.html").read_text()
    assert page.count("<section class=voyage") == 10 and "nan" not in page.split("</script>", 1)[1].split("<script")[0]
    assert "What if it had sailed 10% slower?" in page
    assert "complete voyages" in (sandbox / "README.md").read_text()
    methods = json.loads((sandbox / "calibration.json").read_text())["methods"]
    assert {m["method"] for m in methods.values()} <= {"learned", "group"}
    check_api()


def check_api():
    testclient = pytest.importorskip("fastapi.testclient")
    from sve.app import app
    api = testclient.TestClient(app)
    assert api.get("/health").json() == {"status": "ok", "voyages": 150}
    found = api.get("/api/voyages", params={"ship_type": "Oil tanker", "limit": 5}).json()
    assert found["total"] == 30 and len(found["voyages"]) == 5
    assert api.get("/api/voyages", params={"name": "ship 7"}).json()["total"] == 11  # SHIP 7 and 70 to 79
    first = found["voyages"][0]["voyage_id"]
    v = api.get(f"/api/voyages/{first}").json()
    assert v["co2_low"] < v["co2_t"] < v["co2_high"] and len(v["track"]) > 50
    slow = api.get("/api/what-if", params={"voyage_id": first, "pace": 90}).json()
    assert slow["co2_saved_t"] > 0 and slow["extra_hours"] == pytest.approx(v["hours"] / 9)
    fast = api.get("/api/what-if", params={"voyage_id": first, "pace": 110}).json()
    assert fast["co2_saved_t"] < 0 and fast["extra_hours"] < 0
    assert api.get("/").status_code == api.get("/plotly.js").status_code == api.get("/api/land").status_code == 200
    # bad input gets a clear refusal, never a crash
    assert api.get("/api/voyages/999999").status_code == 404
    for path, bad in [("/api/voyages", {"ship_type": "Submarine"}), ("/api/voyages", {"limit": 0}), ("/api/voyages", {"name": "x" * 41}),
                      ("/api/what-if", {"voyage_id": first, "pace": 5}), ("/api/what-if", {"voyage_id": "1; DROP TABLE results"})]:
        assert api.get(path, params=bad).status_code == 422
    assert api.get("/api/voyages", params={"name": "'; DROP TABLE results; --"}).json()["total"] == 0


def test_broken_zip_gives_a_clear_message(sandbox):
    (sandbox / "raw" / f"aisdk-{DAY}.zip").write_text("not a zip")
    with pytest.raises(DataError, match="cannot be read"):
        ais.prepare([DAY], [1])


def test_half_a_day_is_refused(sandbox):
    raw = raw_day(invented_register())
    raw = raw[raw["# Timestamp"].str[11:13].astype(int) < 12]
    with zipfile.ZipFile(sandbox / "raw" / f"aisdk-{DAY}.zip", "w") as z:
        z.writestr("day.csv", raw.to_csv(index=False))
    with pytest.raises(DataError, match="12 of 24 hours"):
        ais.prepare([DAY], set(raw.IMO))


def test_every_constant_has_a_source_or_is_marked():
    def leaves(node):
        if isinstance(node, dict):
            if "value" in node:
                yield node
            for child in node.values():
                yield from leaves(child)
    constants = list(leaves(F))
    assert all({"source", "assumption", "note"} & set(c) for c in constants)
    assert sum("assumption" in c for c in constants) == 4  # listed in the README
