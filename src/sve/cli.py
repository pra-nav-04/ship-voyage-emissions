"""Command line.

    uv run sve run                                 download, load, estimate and report the default 14 days
    uv run sve run --start 2026-12-01 --days 20    another period
    uv run sve registers                           refresh the ship register from the EU and Wikidata
    uv run --extra flights sve flights             CO2 and contrails of Paris departures on 2026-12-15
    uv run --extra app sve serve                   dashboard and API on http://127.0.0.1:8000
"""
import argparse
import logging
import sys
from datetime import date, timedelta

import psycopg

from sve import ais, load, registers, report, voyages
from sve.config import DB, DataError, check


def run(start, days, keep_raw=False):
    check(days >= 1, "--days must be at least 1")
    names = [(start + timedelta(days=i)).isoformat() for i in range(days)]
    try:
        con = psycopg.connect(DB, connect_timeout=5)
    except psycopg.OperationalError as e:
        raise DataError("cannot reach PostGIS; start it with: docker compose up -d --wait") from e
    register = registers.read()
    ais.prepare(names, register.imo, keep_raw)
    with con:  # one transaction: all or nothing
        load.load(con, names, register)
        report.build(*voyages.estimate_all(con, register), con)


def fly(day):
    try:
        import openap, pycontrails, xarray  # noqa: E401, F401
    except ImportError as e:
        raise DataError("the flight part needs extra packages; start it with: uv run --extra flights sve flights") from e
    from sve import flights
    flights.run(day.isoformat())


def serve(port):
    try:
        import uvicorn
        from sve.app import app
    except ImportError as e:
        raise DataError("the dashboard needs extra packages; start it with: uv run --extra app sve serve") from e
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")  # this computer only


def main(argv=None):
    parser = argparse.ArgumentParser(prog="sve", description="Climate impact of ship voyages and flights from public position data")
    commands = parser.add_subparsers(dest="command", required=True)
    r = commands.add_parser("run", help="run the whole pipeline; finished downloads are reused")
    r.add_argument("--start", type=date.fromisoformat, default=date(2026, 12, 7), help="first day, YYYY-MM-DD")
    r.add_argument("--days", type=int, default=14)
    r.add_argument("--keep-raw", action="store_true", help="keep the raw files, about 600 MB a day")
    commands.add_parser("registers", help="refresh reference/ships.csv")
    f = commands.add_parser("flights", help="CO2 and contrail warming of flights from Paris")
    f.add_argument("--day", type=date.fromisoformat, default=date(2026, 12, 15), help="YYYY-MM-DD; weather appears about a week later")
    s = commands.add_parser("serve", help="dashboard and API on this computer")
    s.add_argument("--port", type=int, default=8000)
    a = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    try:
        if a.command == "run":
            run(a.start, a.days, a.keep_raw)
        elif a.command == "registers":
            registers.refresh()
        elif a.command == "flights":
            fly(a.day)
        else:
            serve(a.port)
    except DataError as e:
        logging.error("%s", e)
        return 1


if __name__ == "__main__":
    sys.exit(main())
