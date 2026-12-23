"""Voyage splitting on a synthetic track. Needs PostGIS: docker compose up -d --wait

Everything runs in a temporary schema, so the loaded data is not touched.
"""
import psycopg
import pytest

from sve.config import DB
from sve.voyages import fetch, split_voyages


@pytest.fixture
def con():
    try:
        connection = psycopg.connect(DB, connect_timeout=3)
    except psycopg.OperationalError:
        pytest.skip("PostGIS is not running")
    connection.execute("CREATE SCHEMA test_sve; SET search_path = test_sve, public")
    connection.execute("CREATE TABLE positions (mmsi bigint, ts timestamp, sog real, draught real, geog geography)")
    connection.execute("CREATE TABLE ships (mmsi bigint, ship_type text)")
    connection.execute("INSERT INTO ships VALUES (1, 'Oil tanker')")
    yield connection
    connection.rollback()  # removes the schema again
    connection.close()


def sail(con, start_minute, minutes, sog, lat):
    """One report per minute heading north; returns the latitude reached."""
    for i in range(minutes):
        con.execute("INSERT INTO positions VALUES (1, timestamp '2026-01-01' + make_interval(mins => %s), %s, 6, "
                    "ST_MakePoint(11, %s)::geography)", (start_minute + i, sog, lat))
        lat += sog / 60 / 60  # sog/60 nm per minute, 60 nm per degree
    return lat


def test_split_at_known_stop(con):
    lat = sail(con, 0, 120, 12, 55.0)
    lat = sail(con, 120, 60, 0, lat)      # one hour in port
    sail(con, 180, 120, 12, lat)
    split_voyages(con, min_distance_nm=5)
    v = fetch(con, "SELECT * FROM voyages ORDER BY voyage_id")
    assert v.reports.tolist() == [120, 120]
    assert v.start_reason.tolist() == ["data edge", "stop"]
    assert v.end_reason.tolist() == ["stop", "data edge"]
    assert v.kind.tolist() == ["partial", "partial"]
    assert v.distance_nm.tolist() == pytest.approx([23.8, 23.8], rel=0.01)  # 119 minutes at 12 kn


def test_short_slowdown_does_not_split(con):
    lat = sail(con, 0, 60, 12, 55.0)
    lat = sail(con, 60, 10, 0, lat)       # ten minutes waiting
    sail(con, 70, 60, 12, lat)
    split_voyages(con, min_distance_nm=5)
    assert len(fetch(con, "SELECT * FROM voyages")) == 1


def test_ferry_gets_shorter_stops_and_complete_voyages(con):
    con.execute("UPDATE ships SET ship_type = 'Ro-pax ship'")
    lat = 55.0
    for start in range(0, 180, 60):       # 53 minutes sailing, 7 minutes in port, three times
        lat = sail(con, start, 53, 12, lat)
        lat = sail(con, start + 53, 7, 0, lat)
    split_voyages(con)
    v = fetch(con, "SELECT * FROM voyages ORDER BY voyage_id")
    assert v.kind.tolist() == ["partial", "complete", "complete"]


def test_split_at_gap(con):
    lat = sail(con, 0, 60, 12, 55.0)
    sail(con, 240, 60, 12, lat + 0.1)     # three silent hours, but only 6 nm further: it did something else
    split_voyages(con, min_distance_nm=5)
    v = fetch(con, "SELECT * FROM voyages ORDER BY voyage_id")
    assert v.end_reason.tolist() == ["gap", "data edge"]


def test_silent_ship_that_kept_sailing_is_one_voyage(con):
    lat = sail(con, 0, 60, 12, 55.0)
    sail(con, 240, 60, 12, lat + 0.6)     # 36 nm in three hours is exactly 12 knots
    split_voyages(con)
    v = fetch(con, "SELECT * FROM voyages")
    assert len(v) == 1 and v.bridged_nm[0] == pytest.approx(36.2, abs=0.3)


def test_silent_ship_in_port_is_a_stop(con):
    lat = sail(con, 0, 120, 12, 55.0)
    lat = sail(con, 120, 5, 0, lat)       # moors, switches the radio off for four hours
    lat = sail(con, 365, 5, 0, lat)
    sail(con, 370, 120, 12, lat)
    split_voyages(con)
    v = fetch(con, "SELECT * FROM voyages ORDER BY voyage_id")
    assert v.start_reason.tolist() == ["data edge", "stop"] and v.end_reason.tolist() == ["stop", "data edge"]


def test_ship_first_heard_later_is_a_transit(con):
    con.execute("INSERT INTO ships VALUES (2, 'Oil tanker')")
    con.execute("INSERT INTO positions SELECT 2, timestamp '2026-01-01' + make_interval(mins => m), 0, 6, "
                "ST_MakePoint(12, 55)::geography FROM generate_series(0, 1440, 5) m")
    sail(con, 400, 200, 12, 55.0)         # enters and leaves coverage while the data runs on
    split_voyages(con)
    assert fetch(con, "SELECT kind FROM voyages").kind.tolist() == ["transit"]


def test_distance_against_reference(con):
    # one degree of latitude from 55N to 56N on the WGS84 ellipsoid is 111.33 km = 60.11 nm
    con.execute("INSERT INTO positions VALUES (1, '2026-01-01 00:00', 60, 6, ST_MakePoint(11, 55)::geography),"
                "(1, '2026-01-01 00:59', 60, 6, ST_MakePoint(11, 56)::geography)")
    split_voyages(con)
    assert fetch(con, "SELECT distance_nm FROM voyages").distance_nm[0] == pytest.approx(60.11, abs=0.02)


def test_single_report_is_no_voyage(con):
    con.execute("INSERT INTO positions VALUES (1, '2026-01-01', 12, 6, ST_MakePoint(11, 55)::geography)")
    split_voyages(con, min_distance_nm=0)
    assert fetch(con, "SELECT * FROM voyages").empty
