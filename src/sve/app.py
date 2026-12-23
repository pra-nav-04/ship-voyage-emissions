"""Local dashboard and API over the results of the last `sve run`.

    uv run --extra app sve serve      then open http://127.0.0.1:8000  (API docs at /docs)
"""
from pathlib import Path
from typing import Annotated, Literal

import pandas as pd
import psycopg
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, Response
from plotly.offline import get_plotlyjs
from psycopg.rows import dict_row

from sve import config
from sve.emissions import F, ship_spec
from sve.voyages import segments
from sve.whatif import change_speed, saving

app = FastAPI(title="Ship Voyage Emissions", version="1.0.0",
              description="Fuel and CO2 of ship voyages in Danish waters, estimated from public position data.")
ShipType = Literal[tuple(F["ship_types"])]
Kind = Literal["complete", "partial", "transit"]
Pace = Annotated[int, Query(ge=60, le=110, description="speed in % of the real speed")]


def query(sql, parameters=()):
    try:
        with psycopg.connect(config.DB, connect_timeout=5, row_factory=dict_row, options="-c default_transaction_read_only=on") as con:
            return con.execute(sql, parameters).fetchall()
    except psycopg.OperationalError as e:
        raise HTTPException(503, "The database is not running. Start it with: docker compose up -d --wait") from e
    except psycopg.errors.UndefinedTable as e:
        raise HTTPException(503, "There are no results yet. Create them with: uv run sve run") from e


def one_voyage(voyage_id):
    rows = query("SELECT * FROM results WHERE voyage_id = %s", (voyage_id,))
    if not rows:
        raise HTTPException(404, f"There is no voyage {voyage_id}")
    points = query("""SELECT p.ts, p.sog, ST_X(p.geog::geometry) AS lon, ST_Y(p.geog::geometry) AS lat
                      FROM voyages v JOIN voyage_points USING (mmsi, voyage_no) JOIN positions p USING (mmsi, ts)
                      WHERE voyage_id = %s ORDER BY p.ts""", (voyage_id,))
    return rows[0], pd.DataFrame(points)


@app.get("/health")
def health():
    """Is the database up, and how many voyages does it hold?"""
    return {"status": "ok", "voyages": query("SELECT count(*) AS n FROM results")[0]["n"]}


@app.get("/api/voyages")
def voyages(ship_type: ShipType | None = None, kind: Kind | None = "complete", name: Annotated[str | None, Query(max_length=40)] = None,
            limit: Annotated[int, Query(ge=1, le=5000)] = 200, offset: Annotated[int, Query(ge=0)] = 0):
    """Voyages, largest CO2 first."""
    where = """(%(ship_type)s::text IS NULL OR ship_type = %(ship_type)s) AND (%(kind)s::text IS NULL OR kind = %(kind)s)
               AND (%(name)s::text IS NULL OR position(upper(%(name)s) IN upper(name)) > 0)"""
    p = {"ship_type": ship_type, "kind": kind, "name": name, "limit": limit, "offset": offset}
    total = query(f"SELECT count(*) AS n, sum(co2_t) AS co2_t FROM results WHERE {where}", p)[0]
    rows = query(f"SELECT * FROM results WHERE {where} ORDER BY co2_t DESC, voyage_id LIMIT %(limit)s OFFSET %(offset)s", p)
    return {"total": total["n"], "total_co2_t": total["co2_t"] or 0, "voyages": rows}


@app.get("/api/voyages/{voyage_id}")
def voyage(voyage_id: int):
    """One voyage with its track, thinned to at most 500 points."""
    v, points = one_voyage(voyage_id)
    step = max(1, len(points) // 500)
    thin = pd.concat([points.iloc[::step], points.iloc[[-1]]]).drop_duplicates("ts")
    return v | {"track": thin.to_dict("records")}


@app.get("/api/what-if")
def what_if(voyage_id: int, pace: Pace = 90):
    """The same voyage at another speed: CO2 and arrival time."""
    v, points = one_voyage(voyage_id)
    spec = ship_spec(v["ship_type"], v["length"], v["beam"], v["tonnage"], v["built"])
    r = change_speed(*segments(points), v["voyage_draught_ratio"], spec, pace / 100)
    if r is None:
        raise HTTPException(422, "At this speed the engine would run below 7% load, which the method does not cover")
    saved, low, high = saving(r["change"], v["co2_t"], v["co2_low"], v["co2_high"])
    return {"voyage_id": voyage_id, "pace_percent": pace, "co2_change_percent": r["change"] * 100, "co2_saved_t": saved,
            "co2_saved_low_t": low, "co2_saved_high_t": high, "fuel_saved_t": -r["change"] * v["fuel_t"], "extra_hours": r["extra_hours"]}


@app.get("/api/land", include_in_schema=False)
def land():
    """Coastlines for the map."""
    rows = query("""SELECT ST_AsGeoJSON((ST_Dump(ST_Simplify(ST_Intersection(geom, b), 0.01))).geom, 2)::json AS g
                    FROM countries, ST_MakeEnvelope(-2, 50, 25, 63, 4326) b WHERE geom && b""")
    return [r["g"]["coordinates"][0] for r in rows if r["g"]["type"] == "Polygon"]


@app.get("/flights.html", include_in_schema=False)
def flight_report():
    path = config.OUT / "flights.html"
    if not path.exists():
        raise HTTPException(404, "There is no flight report yet. Create it with: uv run --extra flights sve flights")
    return FileResponse(path)


@app.get("/report.html", include_in_schema=False)
def ship_report():
    path = config.OUT / "report.html"
    if not path.exists():
        raise HTTPException(404, "There is no ship report yet. Create it with: uv run sve run")
    return FileResponse(path)


@app.get("/plotly.js", include_in_schema=False)
def plotly():
    return Response(get_plotlyjs(), media_type="text/javascript", headers={"Cache-Control": "max-age=86400"})


@app.get("/", include_in_schema=False)
def page():
    return FileResponse(Path(__file__).with_name("dashboard.html"))
