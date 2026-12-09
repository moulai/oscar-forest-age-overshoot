"""Write compressed model diagnostics."""

from __future__ import annotations

def netcdf(ds, path):
    ds.to_netcdf(path, engine="netcdf4", encoding={
        v: {"zlib": True, "complevel": 2} for v in ds.data_vars})
