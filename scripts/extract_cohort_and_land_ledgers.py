"""Extract cohort and climate statistics from completed model outputs."""
from __future__ import annotations

import argparse
import pathlib
import numpy as np
import pandas as pd
import xarray as xr

ZONE_MAP = {
    "LATIN_AM": "Tropical/Subtropical",
    "AFRICA": "Tropical/Subtropical",
    "INDIA+": "Tropical/Subtropical",
    "REST_ASIA": "Tropical/Subtropical",
    "ROWO": "Tropical/Subtropical",
    "MIDDLE_EAST": "Tropical/Subtropical",
    "NORTH_AM": "Temperate",
    "EUROPE": "Temperate",
    "CHINA+": "Temperate",
    "PAC_OECD": "Temperate",
    "REF_ECON": "Boreal",
}

AGED_8 = ["0_to_5", "5_to_10", "10_to_20", "20_to_30", "30_to_40", "40_to_60", "60_to_100", "100_plus"]
PEAK_YEARS = {"VL": 2047, "LN": 2060}


def qstats(arr: np.ndarray) -> tuple[float, float, float]:
    a = np.asarray(arr, dtype=float)
    a = a[np.isfinite(a)]
    return float(np.median(a)), float(np.quantile(a, 0.05)), float(np.quantile(a, 0.95))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    out = pathlib.Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    base = pathlib.Path("outputs/age_module")

    # 1. age_year_direct_npp.csv
    rows_mat = []
    for sc in ("VL", "LN"):
        with xr.open_dataset(base / f"future_emissions/{sc}/H1/detailed_age_annual.nc") as da:
            dn = da["age_direct_NPP_PgC_yr"].sel(detailed_age_group=AGED_8)
            sdims = [d for d in dn.dims if d not in ("year", "config", "detailed_age_group")]
            g = dn.sum(sdims).transpose("detailed_age_group", "year", "config").values
            yrs = dn["year"].values.astype(int)
            for ai, ag in enumerate(AGED_8):
                for yi, yr in enumerate(yrs):
                    med, q05, q95 = qstats(g[ai, yi])
                    rows_mat.append({"scenario": sc, "age_group": ag, "year": int(yr), "median": med, "q05": q05, "q95": q95})
    pd.DataFrame(rows_mat).to_csv(out / "age_year_direct_npp.csv", index=False)

    # 2. regional_overshoot_carbon.csv
    rows_reg = []
    for sc in ("VL", "LN"):
        pk_yr = PEAK_YEARS[sc]
        with xr.open_dataset(base / f"future_emissions/{sc}/H0/annual_summary.nc") as d0, \
             xr.open_dataset(base / f"future_emissions/{sc}/H1/annual_summary.nc") as d1:
            du = ((d1["D_Fland"] - d1["D_Eluc"]) - (d0["D_Fland"] - d0["D_Eluc"])).sel(year=slice(2023, 2099))
            tot = du.sum("year")
            pre = du.sel(year=slice(2023, pk_yr)).sum("year")
            post = du.sel(year=slice(pk_yr + 1, 2099)).sum("year")
            for reg in du["reg_land"].values.astype(str):
                t_med, t_q05, t_q95 = qstats(tot.sel(reg_land=reg).values)
                pre_med, _, _ = qstats(pre.sel(reg_land=reg).values)
                post_med, _, _ = qstats(post.sel(reg_land=reg).values)
                rows_reg.append({
                    "scenario": sc, "region": reg, "zone": ZONE_MAP[reg],
                    "total_med": t_med, "total_q05": t_q05, "total_q95": t_q95,
                    "prepeak_med": pre_med, "postpeak_med": post_med,
                })
    pd.DataFrame(rows_reg).to_csv(out / "regional_overshoot_carbon.csv", index=False)

    # 3 & 4. fig5_p1_harvest_and_pools.csv & fig5_p1_cum_carbon_traj.csv
    rows_p1_hp = []
    rows_p1_tr = []
    for sc in ("VL", "LN"):
        pk_yr = PEAK_YEARS[sc]
        with xr.open_dataset(base / f"future_emissions/{sc}/H1/annual_summary.nc") as db, \
             xr.open_dataset(base / f"p1_source_age_redistribution/{sc}/annual_summary.nc") as dp:
            for kind, var in [("harvest_area_Mha", "rf_harvest_area_by_age"), ("removed_W_PgC", "rf_event_removed_W_by_age")]:
                diff = (dp[var] - db[var]).sel(year=slice(2023, 2099))
                sdims = [d for d in diff.dims if d not in ("config", "age_support")]
                tot = diff.sum(sdims)
                for ag in tot["age_support"].values.astype(str):
                    med, q05, q95 = qstats(tot.sel(age_support=ag).values)
                    rows_p1_hp.append({"scenario": sc, "kind": kind, "key": ag, "median": med, "q05": q05, "q95": q95})

            for kind, yr in [("pool_peak_PgC", pk_yr), ("pool_2099_PgC", 2099)]:
                net_arr = None
                for k in ("Cveg", "Ccwd", "Csoil", "Chwp"):
                    da_d = (dp[k] - db[k]).sel(year=yr)
                    sdims = [d for d in da_d.dims if d != "config"]
                    arr = da_d.sum(sdims).transpose("config").values
                    net_arr = arr.copy() if net_arr is None else (net_arr + arr)
                    med, q05, q95 = qstats(arr)
                    rows_p1_hp.append({"scenario": sc, "kind": kind, "key": k, "median": med, "q05": q05, "q95": q95})
                med, q05, q95 = qstats(net_arr)
                rows_p1_hp.append({"scenario": sc, "kind": kind, "key": "Net_C", "median": med, "q05": q05, "q95": q95})

            du_p1 = ((dp["D_Fland"] - dp["D_Eluc"]) - (db["D_Fland"] - db["D_Eluc"])).sel(year=slice(2023, 2099)).sum("reg_land")
            cum_p1 = du_p1.cumsum("year").transpose("year", "config").values
            yrs_p1 = du_p1["year"].values.astype(int)
            for yi, yr in enumerate(yrs_p1):
                med, q05, q95 = qstats(cum_p1[yi])
                rows_p1_tr.append({"scenario": sc, "year": int(yr), "median": med, "q05": q05, "q95": q95})

    pd.DataFrame(rows_p1_hp).to_csv(out / "fig5_p1_harvest_and_pools.csv", index=False)
    pd.DataFrame(rows_p1_tr).to_csv(out / "fig5_p1_cum_carbon_traj.csv", index=False)

    # 5. land_ledger_timeseries.csv
    rows_ll = []
    with xr.open_dataset(base / "land_supply_limited_young_retention/analysis/source_annual_retention_all500.nc") as ds:
        yrs_f = ds["future_year"].values.astype(int)
        for sc in ("VL", "LN"):
            for cut in (10, 20, 30, 40):
                s = ds.sel(cell=f"{sc}_protect_under_{cut}")
                cc = s["cancelled_secondary_conversion_Mha"].cumsum("future_year").transpose("future_year", "config").values
                cs = s["cancelled_standing_footprint_Mha"].cumsum("future_year").transpose("future_year", "config").values
                up = s["nonforest_to_forest_unmet_Mha"].cumsum("future_year").transpose("future_year", "config").values
                sf = (s["forest_area_Mha"] - s["baseline_forest_area_Mha"]).transpose("future_year", "config").values
                for yi, yr in enumerate(yrs_f):
                    s_med, s_q05, s_q95 = qstats(sf[yi])
                    rows_ll.append({
                        "scenario": sc,
                        "cutoff_years": cut,
                        "year": int(yr),
                        "cum_cancelled_conv_Mha": float(np.median(cc[yi])),
                        "cum_cancelled_stand_Mha": float(np.median(cs[yi])),
                        "cum_unmet_plant_Mha": float(np.median(up[yi])),
                        "saved_forest_Mha": s_med,
                        "saved_forest_q05": s_q05,
                        "saved_forest_q95": s_q95,
                    })
    pd.DataFrame(rows_ll).to_csv(out / "land_ledger_timeseries.csv", index=False)
    print("Wrote five tables of cohort and land-use ledgers.")


if __name__ == "__main__":
    main()
