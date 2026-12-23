"""Fuel of a flight from its track, with two independent aircraft models.

OpenAP (Sun et al. 2020) is the main model. The Poll-Schumann model in pycontrails is the
check, and also feeds the contrail model. Nobody outside the airline knows the weight of an
aircraft, so it is estimated from passengers, fuel and reserves, and varied for the range.
"""
import numpy as np
import pandas as pd
import xarray as xr
from openap import FuelFlow, prop
from pycontrails import Flight
from pycontrails.models.ps_model import PSFlight
from pycontrails.physics import jet

from sve.flights.config import factors

F = factors()
KT, FT = 0.514444, 0.3048


def pressure_hpa(alt_ft):
    """Standard atmosphere: the scale that aircraft altimeters use."""
    h = np.asarray(alt_ft, float) * FT
    low = 1013.25 * (1 - 2.25577e-5 * np.minimum(h, 11000)) ** 5.25588
    return np.where(h > 11000, 226.321 * np.exp(-(h - 11000) / 6341.62), low)


def along(field, t):
    """Weather value at every track point, linear in time, height and place."""
    at = {"time": t.time.to_numpy(), "latitude": t.lat, "longitude": t.lon,
          "level": np.clip(pressure_hpa(t.alt_ft), float(field.level.min()), float(field.level.max()))}
    return field.interp({k: xr.DataArray(np.asarray(v), dims="p") for k, v in at.items()}).to_numpy()


def add_air(t, weather):
    """Airspeed from ground speed and wind, and how much warmer than standard the air is."""
    t = t.copy()
    course = np.radians(t.track)
    east = t.gs_kn * KT * np.sin(course) - along(weather["u_component_of_wind"], t)
    north = t.gs_kn * KT * np.cos(course) - along(weather["v_component_of_wind"], t)
    t["tas_kn"] = np.hypot(east, north) / KT
    t["temperature"] = along(weather["temperature"], t)
    standard = np.maximum(288.15 - 0.0065 * t.alt_ft * FT, 216.65)
    t["dT"] = t.temperature - standard
    t["climb_fpm"] = np.gradient(t.alt_ft, t.unix / 60)
    return t


def burn(t, ac_type, takeoff_mass):
    """Fuel flow (kg/s) per minute; the aircraft gets lighter as it burns fuel."""
    model = FuelFlow(ac_type.lower())
    dt = np.diff(t.unix, append=t.unix.iloc[-1])
    mass = np.full(len(t), float(takeoff_mass))
    for _ in range(4):  # fuel depends on mass and mass on fuel; settles after a few rounds
        flow = np.asarray(model.enroute(mass=mass, tas=t.tas_kn.to_numpy(), alt=t.alt_ft.to_numpy(), vs=t.climb_fpm.to_numpy(),
                                        dT=t.dT.to_numpy()), float)
        mass = takeoff_mass - np.concatenate([[0], np.cumsum(flow * dt)[:-1]])
    return flow, mass, float((flow * dt).sum())


def seats(ac_type):
    pax = prop.aircraft(ac_type.lower()).get("pax") or {}
    return pax.get("high") or pax.get("max")


def takeoff_mass(t, ac_type, load_factor):
    """Empty aircraft + passengers + reserve + trip fuel, found by repeating until it fits."""
    a = prop.aircraft(ac_type.lower())
    payload = seats(ac_type) * load_factor * F["kg_per_passenger"]["value"]
    mass, dt = a["oew"] + payload + 0.1 * a["mtow"], np.diff(t.unix, append=t.unix.iloc[-1])
    for _ in range(4):
        flow, _, trip = burn(t, ac_type, mass)
        reserve = jet.reserve_fuel_requirements(t.climb_fpm.to_numpy(), t.alt_ft.to_numpy(), flow, flow * dt)
        mass = min(a["oew"] + payload + reserve + trip, a["mtow"])
    return mass


def load_factor(airport, when):
    """Average share of seats sold in this region and month (IATA figures shipped with pycontrails)."""
    return float(jet.passenger_load_factor(airport, pd.Timestamp(when)))


def poll_schumann(t, ac_type, mass, flight_id="x"):
    """Same flight, same take-off mass, other model."""
    fl = Flight(longitude=t.lon.to_numpy(), latitude=t.lat.to_numpy(), altitude_ft=t.alt_ft.to_numpy(), time=t.time.to_numpy(),
                attrs={"aircraft_type": ac_type.upper(), "flight_id": flight_id, "takeoff_mass": mass})
    fl["air_temperature"], fl["true_airspeed"] = t.temperature.to_numpy(), t.tas_kn.to_numpy() * KT
    return PSFlight().eval(fl)
