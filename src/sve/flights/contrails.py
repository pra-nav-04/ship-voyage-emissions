"""Where a flight leaves lasting contrails, and how much they warm.

Uses CoCiP (Schumann 2012) from pycontrails (Apache-2.0). Contrails last only in air that is
cold enough and more than saturated with ice. They trap heat day and night and reflect
sunlight only by day, so the same contrail can warm or cool.
"""
import warnings

import numpy as np
import xarray as xr
from pycontrails import Fleet, MetDataset
from pycontrails.models.cocip import Cocip, CocipUncertaintyParams
from pycontrails.models.humidity_scaling import ConstantHumidityScaling, HistogramMatching
from pycontrails.models.issr import ISSR
from pycontrails.models.ps_model import PSFlight

from sve.flights.config import factors

F = factors()
NAMES = {"temperature": "air_temperature", "specific_humidity": "specific_humidity", "u_component_of_wind": "eastward_wind",
         "v_component_of_wind": "northward_wind", "vertical_velocity": "lagrangian_tendency_of_air_pressure",
         "specific_cloud_ice_water_content": "specific_cloud_ice_water_content"}
ORIGIN = {"provider": "ECMWF", "dataset": "ERA5", "product": "reanalysis"}


def met_datasets(weather):
    """The downloaded fields in the form pycontrails expects."""
    levels = xr.Dataset({new: weather[old].sel(level=slice(150, 600)) for old, new in NAMES.items()})
    top = xr.Dataset({v: weather[v].expand_dims(level=[-1]) for v in ("top_net_solar_radiation", "top_net_thermal_radiation")})
    for v in top:
        top[v].attrs["units"] = "J m**-2"  # ERA5 stores the sum over the past hour
    order = ("longitude", "latitude", "level", "time")
    return (MetDataset(levels.transpose(*order), attrs=ORIGIN), MetDataset(top.transpose(*order), attrs=ORIGIN))


def humidity(correction):
    return HistogramMatching(level_type="pressure") if correction == "histogram" else ConstantHumidityScaling(rhi_adj=float(correction))


def run(flights, met, rad, correction=None, seed=None):
    """Energy forcing (J) of each flight and the contrail length (km). With a seed, uncertain model inputs are drawn at random."""
    correction = correction or F["central_humidity"]["value"]
    settings = {"humidity_scaling": humidity(correction), "aircraft_performance": PSFlight(),
                "max_age": np.timedelta64(F["contrail_max_hours"]["value"], "h"), "dt_integration": np.timedelta64(10, "m")}
    if seed is not None:
        drawn = CocipUncertaintyParams(seed=seed)
        settings |= {k: getattr(drawn, k) for k in drawn.uncertainty_params}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = Cocip(met=met, rad=rad, **settings).eval(source=Fleet.from_seq([f.copy() for f in flights]))
    data = out.dataframe
    length = data["segment_length"].where(data["ef"] != 0, 0) / 1000
    return data.groupby("flight_id")["ef"].sum(), length.groupby(data["flight_id"]).sum(), data


def moist_enough(flight, met):
    """1 where the air is ice-supersaturated, so a contrail would last."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ISSR(met, humidity_scaling=humidity(F["central_humidity"]["value"])).eval(flight.copy())["issr"]


def co2_equivalent(energy_forcing, years):
    """kg of CO2 that would trap as much heat over `years` as this contrail did.

    energy forcing (J) x efficacy / (earth's surface x seconds per year x AGWP of CO2)
    """
    agwp = F["agwp_co2"]["value"][years]
    return energy_forcing * F["contrail_efficacy"]["value"] / (F["earth_surface_m2"]["value"] * F["seconds_per_year"]["value"] * agwp)
