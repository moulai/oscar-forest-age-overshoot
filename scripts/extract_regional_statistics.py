"""Extract cohort and climate statistics from completed model outputs."""
from __future__ import annotations

import argparse
import pathlib
import numpy as np
import pandas as pd
import xarray as xr

ALL_AGED = [
    "0_to_5", "5_to_10", "10_to_20", "20_to_30",
    "30_to_40", "40_to_60", "60_to_100", "100_plus",
]


def align_temp(dfut: xr.Dataset, dhist: xr.Dataset, anc: xr.DataArray) -> xr.DataArray:
    t22 = dhist["D_Tg"].sel(year=2022) - anc + 1.15
    tf = dfut["D_Tg"].sel(year=slice(2023, 2099)) - anc + 1.15
    return xr.concat([t22.expand_dims(year=[2022]), tf], dim="year")


def peak_and_t99(T: xr.DataArray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    yrs = T["year"].values
    tv = T.transpose("config", "year").values
    pk = tv.max(axis=1)
    pk_yr = np.array([yrs[np.where(tv[i] == pk[i])[0][-1]] for i in range(tv.shape[0])])
    t99 = tv[:, -1]
    return pk, pk_yr, t99


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    out = pathlib.Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    base = pathlib.Path("outputs/age_module")

    # 1. birth_source_members.csv
    bs_cols = [
        "scenario", "source_config",
        "E0_T_at_p00_K", "N0_T_at_p00_K", "total_T_at_p00_K",
        "E0_T2099_K", "N0_T2099_K", "total_T2099_K",
    ]
    bs_df = pd.read_csv(base / "birth_source_age_response/analysis/member_source_contrasts_all500.csv")[bs_cols]
    bs_df.to_csv(out / "birth_source_members.csv", index=False)

    # 2. wood_load_members.csv
    h0_hist = xr.open_dataset(base / "historical_emissions/H0/annual_summary.nc")
    h1_hist = xr.open_dataset(base / "historical_emissions/H1/annual_summary.nc")
    anc0 = h0_hist["D_Tg"].sel(year=slice(2013, 2022)).mean("year")
    hist_cache = {
        "H0": h0_hist,
        "H1": h1_hist,
    }
    rows_ms = []
    for sc in ["VL", "LN"]:
        f0 = xr.open_dataset(base / f"future_emissions/{sc}/H0/annual_summary.nc")
        T0 = align_temp(f0, h0_hist, anc0)
        pk0, _, t99_0 = peak_and_t99(T0)
        configs = f0["config"].values
        f0.close()
        for m_val, hkey, fpath in [
            (0.00, "H1_m000", base / f"wood_maintenance_sensitivity/{sc}/m000/annual_summary.nc"),
            (0.15, "H1_m015", base / f"wood_maintenance_sensitivity/{sc}/m015/annual_summary.nc"),
            (0.32, "H1", base / f"future_emissions/{sc}/H1/annual_summary.nc"),
            (0.50, "H1_m050", base / f"wood_maintenance_sensitivity/{sc}/m050/annual_summary.nc"),
        ]:
            hh = hist_cache.get(hkey)
            if hh is None:
                hh = xr.open_dataset(base / f"historical_emissions/{hkey}/annual_summary.nc")
                hist_cache[hkey] = hh
            anc_m = hh["D_Tg"].sel(year=slice(2013, 2022)).mean("year")
            ff = xr.open_dataset(fpath)
            T1 = align_temp(ff, hh, anc_m)
            pk1, _, t99_1 = peak_and_t99(T1)
            ff.close()
            for ci, sid in enumerate(configs):
                rows_ms.append({
                    "scenario": sc,
                    "m": m_val,
                    "source_config": int(sid),
                    "dT_peak_K": float(pk1[ci] - pk0[ci]),
                    "dT_2099_K": float(t99_1[ci] - t99_0[ci]),
                })
    pd.DataFrame(rows_ms).to_csv(out / "wood_load_members.csv", index=False)

    # 3. retention_members.csv
    mr_cols = [
        "cell", "scenario", "cutoff_years", "production", "source_config",
        "policy_T2099_K", "baseline_T2099_K", "policy_state", "baseline_state",
        "effect_window_max_K", "effect_N77_years", "effect_return_year",
        "effect_cumulative_net_uptake_PgC", "effect_Q_achieved_PgC",
        "policy_Q_requested_PgC", "effect_forest_saved_area_2099_Mha",
        "effect_age_resolved_atleast40_area_2099_Mha",
        "policy_nonforest_to_forest_unmet_Mha",
    ]
    mr_df = pd.read_csv(base / "land_supply_limited_young_retention/analysis/member_retention_outcomes_all500.csv")[mr_cols]
    mr_df.to_csv(out / "retention_members.csv", index=False)

    # 4. fig4_cohort_wave_40yr.csv
    rows_wave = []
    with xr.open_dataset(base / "land_supply_limited_young_retention/analysis/source_annual_retention_all500.nc") as ds_ret:
        yrs_ret = ds_ret["future_year"].values
        for sc in ["VL", "LN"]:
            sub = ds_ret.sel(cell=f"{sc}_protect_under_40", detailed_age_group=ALL_AGED)
            diff_m = (sub["age_area_Mha"] - sub["baseline_age_area_Mha"]).mean("config").transpose("detailed_age_group", "future_year").values
            for ai, ag in enumerate(ALL_AGED):
                for yi, yr in enumerate(yrs_ret):
                    rows_wave.append({
                        "scenario": sc,
                        "age_group": ag,
                        "year": int(yr),
                        "area_diff_Mha": float(diff_m[ai, yi]),
                    })
    pd.DataFrame(rows_wave).to_csv(out / "fig4_cohort_wave_40yr.csv", index=False)

    # 5. redistribution_members.csv
    anc1 = h1_hist["D_Tg"].sel(year=slice(2013, 2022)).mean("year")
    rows_p1 = []
    for sc in ["VL", "LN"]:
        f_base = xr.open_dataset(base / f"future_emissions/{sc}/H1/annual_summary.nc")
        f_p1 = xr.open_dataset(base / f"p1_source_age_redistribution/{sc}/annual_summary.nc")
        Tb = align_temp(f_base, h1_hist, anc1)
        Tp = align_temp(f_p1, h1_hist, anc1)
        pkb, pk_yr_b, t99b = peak_and_t99(Tb)
        pkp, _, t99p = peak_and_t99(Tp)
        ub = (f_base["D_Fland"] - f_base["D_Eluc"]).sum("reg_land").sel(year=slice(2023, 2099)).transpose("config", "year").values
        up = (f_p1["D_Fland"] - f_p1["D_Eluc"]).sum("reg_land").sel(year=slice(2023, 2099)).transpose("config", "year").values
        du = up - ub
        configs = f_base["config"].values
        for ci, sid in enumerate(configs):
            pre_idx = max(0, int(pk_yr_b[ci]) - 2022)
            rows_p1.append({
                "scenario": sc,
                "source_config": int(sid),
                "dT_peak_K": float(pkp[ci] - pkb[ci]),
                "dT_2099_K": float(t99p[ci] - t99b[ci]),
                "dC_prepeak_PgC": float(du[ci, :pre_idx].sum()),
                "dC_tot_PgC": float(du[ci].sum()),
            })
        f_base.close()
        f_p1.close()
    pd.DataFrame(rows_p1).to_csv(out / "redistribution_members.csv", index=False)

    # 6. Historical regional datasets (1750-2022 area stackplot, 1751-2022 phase path, 2022 pools & CO2/T)
    yrs_full = h1_hist["year"].values
    area_cat_order = ["primary_unaged", "over_100", "5_to_100", "0_to_5"]
    aa_mean = (h1_hist["rf_age_area_mean"].sel(age_support=area_cat_order).sum("reg_land").mean("config") / 1000.0).transpose("year", "age_support").values
    df_area = pd.DataFrame({"year": yrs_full.astype(int)})
    for i, cat in enumerate(area_cat_order):
        df_area[cat] = aa_mean[:, i]
    df_area.to_csv(out / "historical_forest_area.csv", index=False)

    yrs_path = np.arange(1751, 2023)
    u0_h = (h0_hist["D_Fland"] - h0_hist["D_Eluc"]).sum("reg_land").sel(year=yrs_path).transpose("config", "year")
    u1_h = (h1_hist["D_Fland"] - h1_hist["D_Eluc"]).sum("reg_land").sel(year=yrs_path).transpose("config", "year")
    du_h = u1_h - u0_h
    cum_du_h = du_h.cumsum("year")
    df_path = pd.DataFrame({
        "year": yrs_path.astype(int),
        "cumulative_delta_median_PgC": cum_du_h.median("config").values,
        "annual_delta_median_PgC_yr": du_h.median("config").values,
    })
    df_path.to_csv(out / "ed3_historical_path_1751_2022.csv", index=False)

    # 2022 carbon pool differences (H1 - H0) & CO2 / temperature differences
    end0 = h0_hist.sel(year=2022)
    end1 = h1_hist.sel(year=2022)
    cveg_d = (end1["Cveg"] - end0["Cveg"]).sum(["reg_land", "bio_land"]).values
    ccwd_d = (end1["Ccwd"] - end0["Ccwd"]).sum(["reg_land", "bio_land"]).values
    csoil_d = (end1["Csoil"] - end0["Csoil"]).sum(["reg_land", "bio_land"]).values
    chwp_d = (end1["Chwp"] - end0["Chwp"]).sum(["reg_land", "bio_land"]).values
    ctot_d = cveg_d + ccwd_d + csoil_d + chwp_d
    co2_d = (end1["D_CO2"] - end0["D_CO2"]).values
    pi0 = h0_hist["D_Tg"].sel(year=slice(1850, 1900)).mean("year")
    pi1 = h1_hist["D_Tg"].sel(year=slice(1850, 1900)).mean("year")
    dt_raw_d = ((end1["D_Tg"] - pi1) - (end0["D_Tg"] - pi0)).values
    dt_native_d = (end1["D_Tg"] - end0["D_Tg"]).values

    df_2022 = pd.DataFrame({
        "source_config": h1_hist["config"].values.astype(int),
        "live_carbon_PgC": cveg_d,
        "cwd_carbon_PgC": ccwd_d,
        "soil_carbon_PgC": csoil_d,
        "product_carbon_PgC": chwp_d,
        "land_carbon_PgC": ctot_d,
        "cumulative_net_delta_PgC": cum_du_h.sel(year=2022).values,
        "annual_net_delta_PgC_yr": du_h.sel(year=2022).values,
        "CO2_delta_ppm": co2_d,
        "temperature_raw_delta_K": dt_raw_d,
        "temperature_native_delta_K": dt_native_d,
    })
    df_2022.to_csv(out / "historical_endpoints.csv", index=False)

    for hh in hist_cache.values():
        hh.close()

    print("Wrote regional datasets to", out)
    print("2022 medians: land_C=", np.median(ctot_d), "CO2=", np.median(co2_d), "dT_raw=", np.median(dt_raw_d))


if __name__ == "__main__":
    main()
