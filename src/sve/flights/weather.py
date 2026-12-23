"""Weather along the flights from ERA5, through Google's public copy (no account needed).

One hour of one variable is a single global block of about 75 MB, so only the needed hours
are read, cut to Europe and stored. Contains modified Copernicus Climate Change Service
information. Recent days are preliminary (ERA5T).
"""
import logging
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import xarray as xr

from sve.flights.config import DATA, check

log = logging.getLogger(__name__)
STORE = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
REGION = {"west": -14.0, "east": 32.0, "south": 34.0, "north": 63.0}
LEVELS = ["temperature", "specific_humidity", "u_component_of_wind", "v_component_of_wind",
          "vertical_velocity", "specific_cloud_ice_water_content"]
RADIATION = ["top_net_solar_radiation", "top_net_thermal_radiation"]


def crop(field):
    """Cut to the region. ERA5 longitudes run from 0 to 360 and latitudes from north to south."""
    field = field.sel(latitude=slice(REGION["north"], REGION["south"]))
    east = field.sel(longitude=slice(0, REGION["east"]))
    west = field.sel(longitude=slice(360 + REGION["west"], 360))
    west = west.assign_coords(longitude=west.longitude - 360)
    return xr.concat([west, east], "longitude").sortby("latitude")


def fetch(day, first_hour, last_hour):
    """Hourly weather for one day. Finished hours are kept, so a stopped download continues."""
    hours = [np.datetime64(f"{day}T{h:02d}") for h in range(first_hour, last_hour + 1)]
    folder = DATA / "weather"
    folder.mkdir(parents=True, exist_ok=True)
    jobs = [(v, t, folder / f"{v}-{str(t).replace(':', '')}.npz") for v in LEVELS + RADIATION for t in hours]
    missing = [j for j in jobs if not j[2].exists()]
    if missing:
        source = xr.open_zarr(STORE, chunks=None, storage_options={"token": "anon"}, consolidated=True)

        def one(job):
            variable, time, path = job
            field = crop(source[variable].sel(time=time)).load().astype("float32")
            check(bool(np.isfinite(field).all()), f"{variable} at {time} is not available yet; choose an earlier day")
            part = path.with_suffix(".part.npz")
            np.savez_compressed(part, data=field.values, **{k: field[k].values for k in field.dims})
            part.rename(path)
            log.info("%s %s", variable, time)

        with ThreadPoolExecutor(6) as pool:
            list(pool.map(one, missing))
    return {v: assemble([p for name, _, p in jobs if name == v], hours) for v in LEVELS + RADIATION}


def assemble(paths, hours):
    parts = [np.load(p) for p in paths]
    dims = [d for d in ("level", "latitude", "longitude") if d in parts[0]]
    return xr.DataArray(np.stack([p["data"] for p in parts]), dims=["time", *dims],
                        coords={"time": np.array(hours, "datetime64[ns]"), **{d: parts[0][d] for d in dims}})
