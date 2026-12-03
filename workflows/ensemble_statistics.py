"""Read ensemble trajectories and summarize paired effects."""

from __future__ import annotations

import numpy as np

import xarray as xr

YEARS = np.arange(2022, 2100)

def plain(value):
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [plain(v) for v in value]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return ("+Infinity" if value > 0 else "-Infinity") if np.isinf(value) else None if np.isnan(value) else float(value)
    return value

def describe(values):
    a = np.asarray(values, float)
    a = a[np.isfinite(a)]
    if not len(a):
        return dict(n=0)
    q = np.quantile(a, [.05, .5, .95])
    return dict(n=len(a), mean=a.mean(), q05=q[0], median=q[1], q95=q[2],
                negative_count=(a < 0).sum(), zero_count=(a == 0).sum(), positive_count=(a > 0).sum())

def global_config(value):
    return value.sum([d for d in value.dims if d not in ("year", "config")], min_count=1).transpose("year", "config").values

def read_arm(path, ids, anchor_t, anchor_co2, offset):
    with xr.open_dataset(path / "annual_summary.nc") as source:
        if source.source_config.values.tolist() != ids:
            raise RuntimeError("Member identity/order differs: " + str(path))
        used = source.sel(year=slice(2023, 2099))
        if not np.array_equal(used.year.values, YEARS[1:]):
            raise RuntimeError("Incomplete native future support")
        t = np.vstack([anchor_t, used.D_Tg.transpose("year", "config").values]) - offset[None]
        co2 = np.vstack([anchor_co2, used.D_CO2.transpose("year", "config").values])
        net = global_config(used.D_Fland - used.D_Eluc)
        npp = global_config(used.rf_NPP)
        run_identity = source.attrs.get("run_identity")
    return dict(T=t, CO2=co2, net=net, NPP=npp, run_identity=run_identity)
