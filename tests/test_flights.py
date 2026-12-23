"""Hand-worked cases and common sense, on invented flights and invented weather."""
import gzip
import io
import json
import tarfile
from datetime import date

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pycontrails")
xr = pytest.importorskip("xarray")

from sve import cli  # noqa: E402
from sve.flights import archive, contrails, estimate, fuel, report, tracks, weather  # noqa: E402
from sve.flights.config import DataError  # noqa: E402

DAY = "2026-12-15"


def sky(temperature=215.0, ice_saturation=0.3, east_wind=0.0):
    """The same air everywhere: temperature (K), relative humidity over ice, wind (m/s)."""
    level = np.array([150, 200, 250, 300, 350, 400, 500, 600, 700, 850, 1000], float)
    axes = {"time": np.arange(f"{DAY}T05", "2026-12-16T00", dtype="datetime64[h]").astype("datetime64[ns]"), "level": level,
            "latitude": np.arange(34, 63.1, 1.0), "longitude": np.arange(-14, 32.1, 1.0)}
    shape = [len(a) for a in axes.values()]
    full = lambda v: xr.DataArray(np.broadcast_to(v, shape).astype("float32").copy(), coords=axes, dims=list(axes))
    e_ice = 611.2 * np.exp(22.46 * (temperature - 273.15) / (temperature - 0.55))  # Magnus formula over ice, Pa
    q = 0.622 * e_ice * ice_saturation / (level * 100)
    out = {"temperature": full(temperature), "specific_humidity": full(q[None, :, None, None]), "u_component_of_wind": full(east_wind),
           "v_component_of_wind": full(0), "vertical_velocity": full(0), "specific_cloud_ice_water_content": full(0)}
    flat = lambda v: xr.DataArray(np.full([shape[0], *shape[2:]], v, "float32"), coords={k: axes[k] for k in ("time", "latitude", "longitude")},
                                  dims=["time", "latitude", "longitude"])
    return out | {"top_net_solar_radiation": flat(0), "top_net_thermal_radiation": flat(-230 * 3600)}  # night


def aircraft(number=0, hour=8, kind="A320"):
    """Paris to the east: 15 minutes up, 45 minutes at 35,000 ft, 15 minutes down, then on the ground."""
    seconds = np.arange(0, 75 * 60 + 1, 10)
    height = np.interp(seconds / 60, [0, 15, 60, 75], [400, 35000, 35000, 400])
    speed = np.interp(seconds / 60, [0, 15, 60, 75], [160, 450, 450, 160])
    km = np.concatenate([[0], np.cumsum((speed[1:] + speed[:-1]) / 2 * 1.852 * 10 / 3600)])
    trace = [[float(s), 49.0, 2.55 + k / (111.195 * np.cos(np.radians(49))), int(h), float(v), 90.0, 0, 0, {"flight": f"TEST{number} "}]
             for s, k, h, v in zip(seconds, km, height, speed)]
    trace += [[seconds[-1] + 10.0 * i, 49.0, trace[-1][2], "ground", 10.0, 90.0, 0, 0, None] for i in range(1, 5)]
    return {"icao": f"abc{number:03d}", "t": kind, "timestamp": pd.Timestamp(f"{DAY}T{hour:02d}").timestamp(), "trace": trace}


@pytest.fixture
def flight():
    return tracks.extract([aircraft()], 5, 18)[0]


def test_co2_equivalent_by_hand():
    # 1e14 J x 0.42 = 4.2e13 J of effective forcing
    # 1 kg CO2 over 100 years: 0.0895e-12 W/m2 yr x 5.101e14 m2 x 31557600 s = 1.440748e9 J
    # 4.2e13 / 1.440748e9 = 29151.5 kg
    assert contrails.co2_equivalent(1e14, 100) == pytest.approx(29_151.5, rel=1e-4)
    assert contrails.co2_equivalent(1e14, 20) / contrails.co2_equivalent(1e14, 100) == pytest.approx(0.0895 / 0.0243)


def test_standard_atmosphere():
    # published values: 0 ft 1013.25, 18000 ft 506.0, 35000 ft 238.4, 39000 ft 196.8 hPa
    assert fuel.pressure_hpa([0, 18_000, 35_000, 39_000]) == pytest.approx([1013.25, 506.0, 238.4, 196.8], rel=2e-3)


def test_complete_flight_is_found(flight):
    assert (flight["from"], flight["callsign"], len(flight["track"])) == ("LFPG", "TEST0", 75)
    assert flight["distance_km"] == pytest.approx(450 * 1.852 * 0.75 + 2 * 305 * 1.852 * 0.25, rel=0.01)


def test_incomplete_or_other_flights_are_left_out():
    cut = aircraft()
    cut["trace"] = cut["trace"][:200]  # ends in the air
    hole = aircraft()
    hole["trace"] = hole["trace"][:150] + hole["trace"][250:]  # 17 silent minutes
    elsewhere = aircraft()
    for p in elsewhere["trace"]:
        p[1] -= 5
    assert tracks.extract([cut, hole, elsewhere], 5, 18) == []
    assert tracks.extract([aircraft(hour=22)], 5, 18) == []  # no weather for its contrails


def test_tail_wind_lowers_airspeed(flight):
    # flying east at 450 kn over the ground with 50 m/s (97.2 kn) from behind: 352.8 kn through the air
    air = fuel.add_air(flight["track"], sky(east_wind=50.0))
    assert air.tas_kn[30] == pytest.approx(352.8, abs=0.5)


def test_fuel_is_plausible_and_grows_with_weight(flight):
    t = fuel.add_air(flight["track"], sky())
    light, heavy = (fuel.burn(t, "A320", m) for m in (58_000, 72_000))
    assert heavy[2] > light[2]
    assert 0.5 < light[0][30] < 1.0  # an A320 cruises at roughly 2 to 3 tonnes per hour, 0.55 to 0.85 kg/s
    assert light[1][-1] == pytest.approx(58_000 - light[2], abs=60)  # weight lost = fuel burned


def test_contrails_need_cold_and_moist_air(flight):
    def warming(temperature, moisture):
        air = sky(temperature, moisture)
        good, _ = estimate.fuel_estimates([flight], air)
        return contrails.run([good[0]["flight"]], *contrails.met_datasets(air), correction=1.0)[0].iloc[0]
    assert warming(215, 1.3) > 0     # cold and ice-supersaturated, at night: warms
    assert warming(215, 0.3) == 0    # cold but dry: no lasting contrail
    assert warming(240, 1.3) == 0    # moist but too warm


def test_only_the_cruise_is_moved(flight):
    before, after = flight["track"].alt_ft, estimate.shift_height(flight["track"], -2000).alt_ft
    assert after[30] == before[30] - 2000 and after[0] == before[0]


def test_archive_keeps_only_matching_aircraft(tmp_path, monkeypatch):
    far = aircraft(1)
    for p in far["trace"]:
        p[1] -= 5
    planes = [aircraft(0), far, aircraft(2, kind="C172")]
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for i, p in enumerate(planes):
            data = gzip.compress(json.dumps(p).encode())
            info = tarfile.TarInfo(f"./traces/00/trace_full_{i:06d}.json")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    raw, half = buffer.getvalue(), len(buffer.getvalue()) // 2
    assets = json.dumps({"assets": [{"name": "b.tar.ab", "browser_download_url": "2"}, {"name": "b.tar.aa", "browser_download_url": "1"}]}).encode()
    monkeypatch.setattr(archive, "open_url", lambda url: io.BytesIO({"1": raw[:half], "2": raw[half:]}.get(url, assets)))
    monkeypatch.setattr(archive, "DATA", tmp_path)
    monkeypatch.setattr(archive, "MIN_AIRCRAFT", 3)
    archive.fetch(DAY, {"a320"}, [(48.99566, 2.55216)])
    kept = [a["icao"] for a in archive.read(DAY)]
    assert kept == ["abc000"]


def test_cut_off_archive_is_refused(tmp_path, monkeypatch):
    buffer = io.BytesIO()
    tarfile.open(fileobj=buffer, mode="w").close()
    assets = json.dumps({"assets": [{"name": "a", "browser_download_url": "1"}]}).encode()
    monkeypatch.setattr(archive, "open_url", lambda url: io.BytesIO(buffer.getvalue() if url == "1" else assets))
    monkeypatch.setattr(archive, "DATA", tmp_path)
    with pytest.raises(DataError, match="cut off"):
        archive.fetch(DAY, {"a320"}, [(49.0, 2.55)])
    assert not archive.day_file(DAY).exists()


def test_whole_pipeline(tmp_path, monkeypatch):
    planes = [aircraft(i, hour=6 + i % 9) for i in range(12)]
    monkeypatch.setattr(archive, "fetch", lambda *a: None)
    monkeypatch.setattr(archive, "read", lambda day: planes)
    monkeypatch.setattr(weather, "fetch", lambda *a: sky(215, 1.2))
    monkeypatch.setattr(report, "OUT", tmp_path)
    monkeypatch.setattr(report, "ROOT", tmp_path)
    monkeypatch.setitem(estimate.F, "iterations", 4)
    (tmp_path / "README.md").write_text("<!-- results -->ships<!-- end results --><!-- flight results --><!-- end flight results -->")
    cli.fly(date.fromisoformat(DAY))
    t = pd.read_csv(tmp_path / "flights.csv")
    assert len(t) == 12 and (t.co2_low < t.co2_t).all() and (t.co2_t < t.co2_high).all()
    assert (t.ef > 0).all() and (t.contrail_km > 100).all()
    readme = (tmp_path / "README.md").read_text()
    assert "12 flights left lasting contrails" in readme and "<!-- results -->ships<!-- end results -->" in readme
    assert "nan" not in (tmp_path / "flights.html").read_text().split("</script>", 1)[1].split("<script")[0]


def test_dashboard_serves_both_reports(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from sve import app, config
    monkeypatch.setattr(config, "OUT", tmp_path)
    client = TestClient(app.app)
    for name in ("report.html", "flights.html"):
        assert client.get(f"/{name}").status_code == 404
        (tmp_path / name).write_text(name)
        assert client.get(f"/{name}").text == name
