"""Extract cohort and climate statistics from completed model outputs."""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import numpy as np
import pandas as pd
import xarray as xr

ZONES = {
    "Tropical/Subtropical": ["LATIN_AM", "AFRICA", "INDIA+", "REST_ASIA", "ROWO", "MIDDLE_EAST"],
    "Temperate": ["NORTH_AM", "EUROPE", "CHINA+", "PAC_OECD"],
    "Boreal": ["REF_ECON"],
}
ALL_PATHWAYS = ["H", "HL", "M", "VL", "LN"]
YOUNG40 = ["0_to_5", "5_to_10", "10_to_20", "20_to_30", "30_to_40"]
YOUNG20 = ["0_to_5", "5_to_10", "10_to_20"]
ALL_AGED = ["0_to_5", "5_to_10", "10_to_20", "20_to_30", "30_to_40", "40_to_60", "60_to_100", "100_plus"]


def qstats(arr: np.ndarray) -> dict[str, float]:
    a = np.asarray(arr, dtype=float)
    return {
        "n": int(np.isfinite(a).sum()),
        "mean": float(np.nanmean(a)),
        "median": float(np.nanmedian(a)),
        "q05": float(np.nanpercentile(a, 5)),
        "q95": float(np.nanpercentile(a, 95)),
        "pos_n": int((a > 0).sum()),
        "neg_n": int((a < 0).sum()),
    }


def align_temp(dfut: xr.Dataset, dhist: xr.Dataset, anc: xr.DataArray) -> xr.DataArray:
    t22 = dhist["D_Tg"].sel(year=2022) - anc + 1.15
    tf = dfut["D_Tg"].sel(year=slice(2023, 2099)) - anc + 1.15
    return xr.concat([t22.expand_dims(year=[2022]), tf], dim="year")


def peak_and_return(T: xr.DataArray) -> dict[str, np.ndarray]:
    yrs = T["year"].values
    tv = T.transpose("config", "year").values
    n = tv.shape[0]
    pk = tv.max(axis=1)
    pk_yr = np.array([yrs[np.where(tv[i] == pk[i])[0][-1]] for i in range(n)])
    t99 = tv[:, -1]
    t23 = tv[:, 1:]
    n_above = (t23 > 1.5).sum(axis=1)
    b_above = np.maximum(t23 - 1.5, 0.0).sum(axis=1)
    state = np.empty(n, dtype=object)
    ret_yr = np.full(n, np.nan)
    for i in range(n):
        above = np.where(tv[i] > 1.5)[0]
        if len(above) == 0:
            state[i] = "never_above"
        elif tv[i, -1] > 1.5:
            state[i] = "not_returned"
        else:
            state[i] = "returned"
            ret_yr[i] = yrs[above[-1] + 1]
    return dict(peak=pk, peak_yr=pk_yr, t99=t99, n_above=n_above, b_above=b_above, state=state, ret_yr=ret_yr)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    out = pathlib.Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 1. Evaluation 2020 copies
    e20_dir = pathlib.Path("outputs/age_module/evaluation_2020")
    pd.read_csv(e20_dir / "age_comparison_2020.csv").to_csv(out / "eval_2020_age_bands.csv", index=False)
    reg_df = pd.read_csv(e20_dir / "regional_display_statistics.csv")
    reg_df.to_csv(out / "eval_2020_regional_stats.csv", index=False)
    pd.read_csv(e20_dir / "fra2025_reported_2020_with_coverage.csv").to_csv(out / "eval_2020_fra_coverage.csv", index=False)

    # 2020 regional live carbon (3 zones + global) from model_regional_members_all500.csv & FRA
    mem20 = pd.read_csv(e20_dir / "model_regional_members_all500.csv")
    fra_cov = pd.read_csv(e20_dir / "fra2025_reported_2020_with_coverage.csv")
    fra_c = fra_cov[fra_cov["variable"].str.contains("carbon", case=False, na=False)]
    rows_z20 = []
    for zname, rlist in list(ZONES.items()) + [("Global", reg_df[reg_df["region"] != "GLOBAL"]["region"].tolist())]:
        sub_m = mem20[mem20["region"].isin(rlist)].groupby("source_config", as_index=False)[["forest_area_Mha", "live_carbon_PgC"]].sum()
        fra_sub = reg_df[reg_df["region"].isin(rlist)]
        fra_area = float(fra_sub["fra_forest_area_Mha"].sum())
        fra_live = float(fra_sub["fra_live_carbon_available_PgC"].sum())
        rows_z20.append({
            "zone": zname,
            **{f"model_live_{k}": v for k, v in qstats(sub_m["live_carbon_PgC"].values).items()},
            "model_area_Mha": float(sub_m["forest_area_Mha"].median()),
            "fra_area_Mha": fra_area,
            "fra_live_carbon_available_PgC": fra_live,
        })
    pd.DataFrame(rows_z20).to_csv(out / "eval_2020_zone_carbon.csv", index=False)

    # 2. Idealized 1 ha curves (zone forest-area-weighted & global + individual 11 regions)
    ds_id = xr.open_dataset("outputs/age_module/stand_experiments/fluxes_all500.nc")
    regs_id = list(ds_id["reg_land"].values)
    # Use 2020 regional forest area from reg_df as spatial weights
    w_map = dict(zip(reg_df["region"], reg_df["model_forest_area_Mha_median"]))
    w_arr = np.array([w_map[r] for r in regs_id], dtype=float)

    zone_defs = {**ZONES, "Global": regs_id}
    rows_id = []
    # Precompute L2 baseline production and cumulative uptake for paired ratios/diffs
    fp_l2 = ds_id["forest_production"].sel(experiment="L2").transpose("config", "relative_year", "reg_land").values
    cu_l2 = ds_id["cumulative_net_uptake"].sel(experiment="L2").transpose("config", "relative_year", "reg_land").values
    cu_l4 = ds_id["cumulative_net_uptake"].sel(experiment="L4").transpose("config", "relative_year", "reg_land").values

    for exp in list(ds_id["experiment"].values):
        fp = ds_id["forest_production"].sel(experiment=exp).transpose("config", "relative_year", "reg_land").values
        cu = ds_id["cumulative_net_uptake"].sel(experiment=exp).transpose("config", "relative_year", "reg_land").values
        nu = ds_id["net_uptake"].sel(experiment=exp).transpose("config", "relative_year", "reg_land").values
        for group_name, rlist in zone_defs.items():
            idx = [regs_id.index(r) for r in rlist]
            wz = w_arr[idx]
            wz = wz / wz.sum()
            fp_z = (fp[:, :, idx] * wz[None, None, :]).sum(axis=2)
            fp_l2_z = (fp_l2[:, :, idx] * wz[None, None, :]).sum(axis=2)
            cu_z = (cu[:, :, idx] * wz[None, None, :]).sum(axis=2)
            cu_l2_z = (cu_l2[:, :, idx] * wz[None, None, :]).sum(axis=2)
            cu_l4_z = (cu_l4[:, :, idx] * wz[None, None, :]).sum(axis=2)
            nu_z = (nu[:, :, idx] * wz[None, None, :]).sum(axis=2)
            g_ratio_z = np.divide(fp_z, fp_l2_z, out=np.full_like(fp_z, np.nan), where=fp_l2_z > 0)
            base_cu = cu_l4_z if exp == "L3" else cu_l2_z
            d_cu_z = cu_z - base_cu
            for yi, yr in enumerate(ds_id["relative_year"].values):
                for mname, arr in [
                    ("forest_production_MgC_ha_yr", fp_z[:, yi]),
                    ("g_ratio_vs_off", g_ratio_z[:, yi]),
                    ("net_uptake_MgC_ha_yr", nu_z[:, yi]),
                    ("cumulative_net_uptake_MgC_ha", cu_z[:, yi]),
                    ("delta_cumulative_net_uptake_MgC_ha", d_cu_z[:, yi]),
                ]:
                    st = qstats(arr)
                    rows_id.append({"experiment": str(exp), "group": group_name, "relative_year": int(yr), "metric": mname, **st})
    # Also save 11 individual regions (g_ratio_vs_off for L1)
    fp_l1 = ds_id["forest_production"].sel(experiment="L1").transpose("config", "relative_year", "reg_land").values
    g_l1_reg = np.divide(fp_l1, fp_l2, out=np.full_like(fp_l1, np.nan), where=fp_l2 > 0)
    for ri, rname in enumerate(regs_id):
        for yi, yr in enumerate(ds_id["relative_year"].values):
            st = qstats(g_l1_reg[:, yi, ri])
            rows_id.append({"experiment": "L1", "group": rname, "relative_year": int(yr), "metric": "g_ratio_vs_off", **st})
    pd.DataFrame(rows_id).to_csv(out / "idealized_zone_and_global_curves.csv", index=False)

    # 3. Historical time series (1850-2022)
    h0_hist = xr.open_dataset("outputs/age_module/historical_emissions/H0/annual_summary.nc")
    h1_hist = xr.open_dataset("outputs/age_module/historical_emissions/H1/annual_summary.nc")
    anc0 = h0_hist["D_Tg"].sel(year=slice(2013, 2022)).mean("year")
    anc1 = h1_hist["D_Tg"].sel(year=slice(2013, 2022)).mean("year")
    base_pi0 = h0_hist["D_Tg"].sel(year=slice(1850, 1900)).mean("year")
    base_pi1 = h1_hist["D_Tg"].sel(year=slice(1850, 1900)).mean("year")

    yrs_h = np.arange(1850, 2023)
    u_h0 = (h0_hist["D_Fland"] - h0_hist["D_Eluc"]).sum("reg_land").sel(year=yrs_h)
    u_h1 = (h1_hist["D_Fland"] - h1_hist["D_Eluc"]).sum("reg_land").sel(year=yrs_h)
    dc_h = (u_h1 - u_h0).cumsum("year").transpose("config", "year").values
    dco2_h = (h1_hist["D_CO2"].sel(year=yrs_h) - h0_hist["D_CO2"].sel(year=yrs_h)).transpose("config", "year").values
    traw0_h = (h0_hist["D_Tg"].sel(year=yrs_h) - base_pi0).transpose("config", "year").values
    traw1_h = (h1_hist["D_Tg"].sel(year=yrs_h) - base_pi1).transpose("config", "year").values
    tali0_h = (h0_hist["D_Tg"].sel(year=yrs_h) - anc0 + 1.15).transpose("config", "year").values
    tali1_h = (h1_hist["D_Tg"].sel(year=yrs_h) - anc1 + 1.15).transpose("config", "year").values
    aa_h1 = h1_hist["rf_age_area_mean"].sum("reg_land").sel(year=yrs_h).transpose("config", "year", "age_support").values
    aa_cats = list(h1_hist["rf_age_area_mean"].coords["age_support"].values)
    for_idx = [aa_cats.index(c) for c in ["0_to_5", "5_to_100", "over_100", "primary_unaged"]]
    tot_for_h = aa_h1[:, :, for_idx].sum(axis=2)

    rows_hist = []
    for yi, yr in enumerate(yrs_h):
        rec = {"year": int(yr)}
        for lbl, arr in [
            ("dC_cum_1850_PgC", dc_h[:, yi]),
            ("dCO2_ppm", dco2_h[:, yi]),
            ("dT_raw_K", traw1_h[:, yi] - traw0_h[:, yi]),
            ("T_raw_H1_K", traw1_h[:, yi]),
            ("T_aligned_H1_K", tali1_h[:, yi]),
        ]:
            st = qstats(arr)
            rec[f"{lbl}_med"] = st["median"]
            rec[f"{lbl}_q05"] = st["q05"]
            rec[f"{lbl}_q95"] = st["q95"]
        for c in ["0_to_5", "5_to_100", "over_100", "primary_unaged"]:
            ci = aa_cats.index(c)
            rec[f"share_{c}_pct_med"] = float(np.median(100.0 * aa_h1[:, yi, ci] / tot_for_h[:, yi]))
        rows_hist.append(rec)
    pd.DataFrame(rows_hist).to_csv(out / "ed3_historical_timeseries.csv", index=False)

    # 4. Direct NPP, birth cohorts, wood maintenance and regional carbon
    rows_age_eng = []
    rows_bo = []
    for sc in ["VL", "LN"]:
        da = xr.open_dataset(f"outputs/age_module/future_emissions/{sc}/H1/detailed_age_annual.nc")
        regs = list(da["reg_land"].values)
        dnpp = da["age_direct_NPP_PgC_yr"]
        sdims = [d for d in dnpp.dims if d not in ("year", "config", "detailed_age_group", "reg_land")]
        dnpp_r = dnpp.sum(sdims)
        aarea_r = da["age_area_Mha"]
        for wname, yslice in [("prepeak_2023_2047", slice(2023, 2047)), ("century_2023_2099", slice(2023, 2099))]:
            for zname, rlist in list(ZONES.items()) + [("Global", regs)]:
                idx = [regs.index(r) for r in rlist]
                d_z = dnpp_r.sel(year=yslice).isel(reg_land=idx).sum("reg_land").mean("year")
                a_z = aarea_r.sel(year=yslice).isel(reg_land=idx).sum("reg_land").mean("year")
                for ag in ALL_AGED:
                    da_v = d_z.sel(detailed_age_group=ag).values
                    aa_v = a_z.sel(detailed_age_group=ag).values
                    unit_v = 1000.0 * da_v / np.maximum(aa_v, 1e-12)
                    st_d = qstats(da_v)
                    st_a = qstats(aa_v)
                    st_u = qstats(unit_v)
                    rows_age_eng.append({
                        "scenario": sc, "window": wname, "zone": zname, "age_group": ag,
                        "area_Mha_med": st_a["median"], "area_Mha_q05": st_a["q05"], "area_Mha_q95": st_a["q95"],
                        "direct_NPP_PgC_yr_med": st_d["median"], "direct_NPP_PgC_yr_q05": st_d["q05"], "direct_NPP_PgC_yr_q95": st_d["q95"],
                        "unit_direct_NPP_MgC_ha_yr_med": st_u["median"], "unit_direct_NPP_MgC_ha_yr_q05": st_u["q05"], "unit_direct_NPP_MgC_ha_yr_q95": st_u["q95"],
                    })
        bo = da["direct_NPP_by_birth_origin_PgC_yr"]
        bsdims = [d for d in bo.dims if d not in ("year", "config", "production_origin")]
        bo_g = bo.sum(bsdims)
        for yr in range(2023, 2100):
            ex = bo_g.sel(production_origin="existing", year=yr).values
            nw = bo_g.sel(production_origin="post2022", year=yr).values
            tot = ex + nw
            for oname, arr in [("existing", ex), ("post2022", nw), ("total", tot)]:
                st = qstats(arr)
                rows_bo.append({"scenario": sc, "year": yr, "origin": oname, **st})
    pd.DataFrame(rows_age_eng).to_csv(out / "direct_npp_by_age.csv", index=False)
    pd.DataFrame(rows_bo).to_csv(out / "birth_source_timeseries.csv", index=False)

    # Birth-origin contrast summary
    bs_sum = json.loads(pathlib.Path("outputs/age_module/birth_source_age_response/analysis/summary.json").read_text())
    rows_bs = []
    for sc in ["VL", "LN"]:
        m = bs_sum["populations"][sc]["populations"]["all_original_500"]["metrics"]
        for k, d in m.items():
            rows_bs.append({"scenario": sc, "metric": k, **{kk: d.get(kk) for kk in ["n", "mean", "median", "q05", "q95", "positive_count", "negative_count"]}})
    pd.DataFrame(rows_bs).to_csv(out / "birth_source_contrasts.csv", index=False)

    # Wood maintenance sensitivity (m vs H0)
    rows_ms = []
    hist_cache = {
        "outputs/age_module/historical_emissions/H0/annual_summary.nc": h0_hist,
        "outputs/age_module/historical_emissions/H1/annual_summary.nc": h1_hist,
    }
    for sc in ["VL", "LN"]:
        f0 = xr.open_dataset(f"outputs/age_module/future_emissions/{sc}/H0/annual_summary.nc")
        T0 = align_temp(f0, h0_hist, anc0)
        m0 = peak_and_return(T0)
        u0 = (f0["D_Fland"] - f0["D_Eluc"]).sum("reg_land").sel(year=slice(2023, 2099)).transpose("config", "year").values
        for m_val, hpath, fpath in [
            (0.00, "outputs/age_module/historical_emissions/H1_m000/annual_summary.nc", f"outputs/age_module/wood_maintenance_sensitivity/{sc}/m000/annual_summary.nc"),
            (0.15, "outputs/age_module/historical_emissions/H1_m015/annual_summary.nc", f"outputs/age_module/wood_maintenance_sensitivity/{sc}/m015/annual_summary.nc"),
            (0.32, "outputs/age_module/historical_emissions/H1/annual_summary.nc", f"outputs/age_module/future_emissions/{sc}/H1/annual_summary.nc"),
            (0.50, "outputs/age_module/historical_emissions/H1_m050/annual_summary.nc", f"outputs/age_module/wood_maintenance_sensitivity/{sc}/m050/annual_summary.nc"),
        ]:
            hh = hist_cache.get(hpath)
            if hh is None:
                hh = xr.open_dataset(hpath)
                hist_cache[hpath] = hh
            ff = xr.open_dataset(fpath)
            anc_m = hh["D_Tg"].sel(year=slice(2013, 2022)).mean("year")
            T1 = align_temp(ff, hh, anc_m)
            m1 = peak_and_return(T1)
            u1 = (ff["D_Fland"] - ff["D_Eluc"]).sum("reg_land").sel(year=slice(2023, 2099)).transpose("config", "year").values
            du = u1 - u0
            pre = np.array([du[i, :max(0, int(m0["peak_yr"][i]) - 2022)].sum() for i in range(500)])
            tot = du.sum(axis=1)
            for metric, arr in [
                ("dT_peak_K", m1["peak"] - m0["peak"]),
                ("dT_2099_K", m1["t99"] - m0["t99"]),
                ("dC_prepeak_PgC", pre),
                ("dC_total_PgC", tot),
            ]:
                rows_ms.append({"scenario": sc, "m": m_val, "metric": metric, **qstats(arr)})
    pd.DataFrame(rows_ms).to_csv(out / "wood_load_summary.csv", index=False)

    # 5. Regional carbon and temperature for all five pathways
    rows_zc = []
    rows_ed4_T = []
    rows_ed4_sum = []
    for sc in ALL_PATHWAYS:
        f0 = xr.open_dataset(f"outputs/age_module/future_emissions/{sc}/H0/annual_summary.nc")
        f1 = xr.open_dataset(f"outputs/age_module/future_emissions/{sc}/H1/annual_summary.nc")
        regs = list(f1["reg_land"].values)
        T0_al = align_temp(f0, h0_hist, anc0)
        T1_al = align_temp(f1, h1_hist, anc1)
        m0_al = peak_and_return(T0_al)
        m1_al = peak_and_return(T1_al)
        T0_raw = xr.concat([(h0_hist["D_Tg"].sel(year=2022) - base_pi0).expand_dims(year=[2022]), f0["D_Tg"].sel(year=slice(2023, 2099)) - base_pi0], dim="year")
        T1_raw = xr.concat([(h1_hist["D_Tg"].sel(year=2022) - base_pi1).expand_dims(year=[2022]), f1["D_Tg"].sel(year=slice(2023, 2099)) - base_pi1], dim="year")
        m0_raw = peak_and_return(T0_raw)
        m1_raw = peak_and_return(T1_raw)

        u0_r = (f0["D_Fland"] - f0["D_Eluc"]).sel(year=slice(2023, 2099)).transpose("config", "year", "reg_land").values
        u1_r = (f1["D_Fland"] - f1["D_Eluc"]).sel(year=slice(2023, 2099)).transpose("config", "year", "reg_land").values
        du_r = u1_r - u0_r
        tot_r = du_r.sum(axis=1)
        pre_r = np.array([du_r[i, :max(0, int(m0_al["peak_yr"][i]) - 2022), :].sum(axis=0) for i in range(500)])
        post_r = tot_r - pre_r
        for zname, rlist in list(ZONES.items()) + [("Global", regs)]:
            idx = [regs.index(r) for r in rlist]
            for period, arr in [("prepeak", pre_r[:, idx].sum(axis=1)), ("postpeak", post_r[:, idx].sum(axis=1)), ("total", tot_r[:, idx].sum(axis=1))]:
                rows_zc.append({"scenario": sc, "zone": zname, "period": period, **qstats(arr)})

        # Concentration-driven future net carbon diff
        c0 = xr.open_dataset(f"outputs/age_module/future_concentration/{sc}/H0/annual_summary.nc")
        c1 = xr.open_dataset(f"outputs/age_module/future_concentration/{sc}/H1/annual_summary.nc")
        dc_conc = ((c1["D_Fland"] - c1["D_Eluc"]).sum("reg_land") - (c0["D_Fland"] - c0["D_Eluc"]).sum("reg_land")).sel(year=slice(2023, 2099)).sum("year").values
        dc_emis = du_r.sum(axis=(1, 2))
        for metric, arr in [
            ("dT_peak_aligned_K", m1_al["peak"] - m0_al["peak"]),
            ("dT_2099_aligned_K", m1_al["t99"] - m0_al["t99"]),
            ("dT_peak_raw_K", m1_raw["peak"] - m0_raw["peak"]),
            ("dT_2099_raw_K", m1_raw["t99"] - m0_raw["t99"]),
            ("dC_2023_2099_emissions_PgC", dc_emis),
            ("dC_2023_2099_concentration_PgC", dc_conc),
        ]:
            rows_ed4_sum.append({"scenario": sc, "metric": metric, **qstats(arr)})

        for yi, yr in enumerate(range(2022, 2100)):
            rows_ed4_T.append({
                "scenario": sc, "year": yr,
                "T_H1_aligned_med": float(T1_al.sel(year=yr).median()),
                "T_H1_aligned_q05": float(T1_al.sel(year=yr).quantile(0.05)),
                "T_H1_aligned_q95": float(T1_al.sel(year=yr).quantile(0.95)),
                "T_H0_aligned_med": float(T0_al.sel(year=yr).median()),
                "T_H1_raw_med": float(T1_raw.sel(year=yr).median()),
                "T_H0_raw_med": float(T0_raw.sel(year=yr).median()),
            })
    pd.DataFrame(rows_zc).to_csv(out / "zonal_carbon_timing.csv", index=False)
    pd.DataFrame(rows_ed4_sum).to_csv(out / "pathway_summary.csv", index=False)
    pd.DataFrame(rows_ed4_T).to_csv(out / "ed4_all5_temperature_trajectories.csv", index=False)

    # Save overshoot phases from own_history_analysis/summary.json
    oh = json.loads(pathlib.Path("outputs/age_module/own_history_analysis/summary.json").read_text())
    rows_ph = []
    for sc in ["VL", "LN"]:
        for ph, pv in oh["scenarios"][sc]["phase_carbon_complete_cycles"].items():
            rows_ph.append({
                "scenario": sc, "phase": ph, "n": pv["years"]["n"],
                **{f"dC_{k}": pv["delta_net_PgC"][k] for k in ["mean", "median", "q05", "q95"]},
                **{f"dRate_{k}": pv["delta_net_PgC_yr"][k] for k in ["mean", "median", "q05", "q95"]},
            })
    pd.DataFrame(rows_ph).to_csv(out / "overshoot_phases.csv", index=False)

    # 6. Clearing age shares across five pathways
    rows_clr = []
    for sc in ALL_PATHWAYS:
        da = xr.open_dataset(f"outputs/age_module/future_emissions/{sc}/H1/detailed_age_annual.nc")
        regs = list(da["reg_land"].values)
        trop_idx = [regs.index(r) for r in ZONES["Tropical/Subtropical"]]
        cc = da["event_source_age_area_Mha"].sel(event_process="conversion_clear").median("config")
        tb = da["true_birth_area_Mha"].median("config")
        nf_est = float(tb.sel(birth_source="nonforest_establishment").sum())
        tot_aged = float(cc.sel(detailed_age_group=ALL_AGED).sum())
        y40 = float(cc.sel(detailed_age_group=YOUNG40).sum())
        y20 = float(cc.sel(detailed_age_group=YOUNG20).sum())
        y40_trop = float(cc.sel(detailed_age_group=YOUNG40).isel(reg_land=trop_idx).sum())
        rows_clr.append({
            "scenario": sc, "gross_planting_Mha": nf_est,
            "gross_clearing_aged_Mha": tot_aged,
            "clearing_under40_Mha": y40, "clearing_ge40_Mha": tot_aged - y40,
            "clearing_under40_pct": 100.0 * y40 / tot_aged,
            "clearing_under20_Mha": y20, "clearing_under20_pct": 100.0 * y20 / tot_aged,
            "clearing_under40_tropical_pct": 100.0 * y40_trop / y40,
        })
    pd.DataFrame(rows_clr).to_csv(out / "fig4_clearing_age_5pathways.csv", index=False)

    # 7. Temperature trajectories and management summary (H1 prot 10/20/30/40, H0 prot 40, P1)
    rows_ptraj = []
    rows_psum = []
    ret_df = pd.read_csv("outputs/age_module/land_supply_limited_young_retention/analysis/condition_retention_summary.csv")
    ret_trans = pd.read_csv("outputs/age_module/land_supply_limited_young_retention/analysis/return_state_transitions.csv")
    ret_trans.to_csv(out / "return_state_transitions.csv", index=False)

    for sc in ["VL", "LN"]:
        f0 = xr.open_dataset(f"outputs/age_module/future_emissions/{sc}/H0/annual_summary.nc")
        f1 = xr.open_dataset(f"outputs/age_module/future_emissions/{sc}/H1/annual_summary.nc")
        T1_base = align_temp(f1, h1_hist, anc1)
        T0_base = align_temp(f0, h0_hist, anc0)
        m1_base = peak_and_return(T1_base)
        m0_base = peak_and_return(T0_base)
        u1_base = (f1["D_Fland"] - f1["D_Eluc"]).sel(year=slice(2023, 2099)).transpose("config", "year", "reg_land").values
        u0_base = (f0["D_Fland"] - f0["D_Eluc"]).sel(year=slice(2023, 2099)).transpose("config", "year", "reg_land").values
        regs = list(f1["reg_land"].values)
        trop_idx = [regs.index(r) for r in ZONES["Tropical/Subtropical"]]

        arms = [
            ("H1_baseline", f1, T1_base, m1_base, u1_base, None),
            ("H0_baseline", f0, T0_base, m0_base, u0_base, None),
            ("P1_under_10", xr.open_dataset(f"outputs/age_module/p1_source_age_redistribution/{sc}/annual_summary.nc"), None, None, None, "H1_baseline"),
            ("protect_under_10", xr.open_dataset(f"outputs/age_module/land_supply_limited_young_retention/{sc}/protect_under_10/annual_summary.nc"), None, None, None, "H1_baseline"),
            ("protect_under_20", xr.open_dataset(f"outputs/age_module/land_supply_limited_young_retention/{sc}/protect_under_20/annual_summary.nc"), None, None, None, "H1_baseline"),
            ("protect_under_30", xr.open_dataset(f"outputs/age_module/land_supply_limited_young_retention/{sc}/protect_under_30/annual_summary.nc"), None, None, None, "H1_baseline"),
            ("protect_under_40", xr.open_dataset(f"outputs/age_module/land_supply_limited_young_retention/{sc}/protect_under_40/annual_summary.nc"), None, None, None, "H1_baseline"),
            ("H0_protect_under_40", xr.open_dataset(f"outputs/age_module/land_supply_limited_young_retention/{sc}/H0/protect_under_40/annual_summary.nc"), None, None, None, "H0_baseline"),
        ]
        for aname, ds, T_arm, m_arm, u_arm, ref_name in arms:
            is_h0 = aname.startswith("H0")
            if T_arm is None:
                T_arm = align_temp(ds, h0_hist if is_h0 else h1_hist, anc0 if is_h0 else anc1)
                m_arm = peak_and_return(T_arm)
                u_arm = (ds["D_Fland"] - ds["D_Eluc"]).sel(year=slice(2023, 2099)).transpose("config", "year", "reg_land").values
            for yr in range(2022, 2100):
                tv = T_arm.sel(year=yr).values
                rows_ptraj.append({
                    "scenario": sc, "arm": aname, "year": yr,
                    "T_med": float(np.median(tv)), "T_q05": float(np.percentile(tv, 5)), "T_q95": float(np.percentile(tv, 95)),
                })
            if ref_name is not None:
                m_ref = m0_base if ref_name == "H0_baseline" else m1_base
                u_ref = u0_base if ref_name == "H0_baseline" else u1_base
                du_r = u_arm - u_ref
                du_g = du_r.sum(axis=2)
                pre_g = np.array([du_g[i, :max(0, int(m_ref["peak_yr"][i]) - 2022)].sum() for i in range(500)])
                tot_g = du_g.sum(axis=1)
                tot_trop = du_r[:, :, trop_idx].sum(axis=(1, 2))
                both_ret = (m_ref["state"] == "returned") & (m_arm["state"] == "returned")
                ret_diff = m_arm["ret_yr"][both_ret] - m_ref["ret_yr"][both_ret]
                rec = {
                    "scenario": sc, "arm": aname, "ref": ref_name,
                    "dT_peak_med": float(np.median(m_arm["peak"] - m_ref["peak"])),
                    "dT_peak_q05": float(np.percentile(m_arm["peak"] - m_ref["peak"], 5)),
                    "dT_peak_q95": float(np.percentile(m_arm["peak"] - m_ref["peak"], 95)),
                    "dT_2099_med": float(np.median(m_arm["t99"] - m_ref["t99"])),
                    "dT_2099_q05": float(np.percentile(m_arm["t99"] - m_ref["t99"], 5)),
                    "dT_2099_q95": float(np.percentile(m_arm["t99"] - m_ref["t99"], 95)),
                    "dC_prepeak_med": float(np.median(pre_g)),
                    "dC_prepeak_q05": float(np.percentile(pre_g, 5)),
                    "dC_prepeak_q95": float(np.percentile(pre_g, 95)),
                    "dC_tot_med": float(np.median(tot_g)),
                    "dC_tot_q05": float(np.percentile(tot_g, 5)),
                    "dC_tot_q95": float(np.percentile(tot_g, 95)),
                    "dC_trop_med": float(np.median(tot_trop)),
                    "return_yr_diff_med": float(np.median(ret_diff)) if len(ret_diff) else np.nan,
                    "return_yr_diff_q05": float(np.percentile(ret_diff, 5)) if len(ret_diff) else np.nan,
                    "return_yr_diff_q95": float(np.percentile(ret_diff, 95)) if len(ret_diff) else np.nan,
                    "n_never_above": int((m_arm["state"] == "never_above").sum()),
                    "n_returned": int((m_arm["state"] == "returned").sum()),
                    "n_not_returned": int((m_arm["state"] == "not_returned").sum()),
                }
                # Merge land & wood service columns
                if aname == "P1_under_10":
                    rec.update({
                        "Q_requested_PgC": 25.7333 if sc == "VL" else 44.1976,
                        "Q_shortfall_PgC_med": 0.0,
                        "Q_change_pct_med": 0.0,
                        "unmet_planting_Mha_med": 0.0,
                        "saved_forest_2099_Mha_med": 0.0,
                        "saved_forest_ge40_2099_Mha_med": 0.0,
                    })
                else:
                    cell_name = f"{sc}_{aname}"
                    csub = ret_df[(ret_df["cell"] == cell_name) & (ret_df["population"] == "all_original_members")].set_index("metric")
                    q_req = float(csub.loc["policy_Q_requested_PgC", "median"]) if "policy_Q_requested_PgC" in csub.index else (25.7333 if sc == "VL" else 44.1976)
                    dq_ach = float(csub.loc["effect_Q_achieved_PgC", "median"])
                    rec.update({
                        "Q_requested_PgC": q_req,
                        "Q_shortfall_PgC_med": float(csub.loc["effect_Q_shortfall_PgC", "median"]),
                        "Q_change_pct_med": 100.0 * dq_ach / q_req,
                        "Q_change_pct_q05": 100.0 * float(csub.loc["effect_Q_achieved_PgC", "q05"]) / q_req,
                        "Q_change_pct_q95": 100.0 * float(csub.loc["effect_Q_achieved_PgC", "q95"]) / q_req,
                        "unmet_planting_Mha_med": float(csub.loc["policy_nonforest_to_forest_unmet_Mha", "median"]),
                        "cancelled_clearing_Mha_med": float(csub.loc["policy_cancelled_secondary_conversion_to_nonforest_Mha", "median"]),
                        "saved_forest_2099_Mha_med": float(csub.loc["effect_forest_saved_area_2099_Mha", "median"]),
                        "saved_forest_ge40_2099_Mha_med": float(csub.loc["effect_age_resolved_atleast40_area_2099_Mha", "median"]) if "effect_age_resolved_atleast40_area_2099_Mha" in csub.index else np.nan,
                    })
                    if "interaction_effect_window_max_K" in csub.index:
                        rec.update({
                            "interaction_dT_peak_med": float(csub.loc["interaction_effect_window_max_K", "median"]),
                            "interaction_dT_peak_q05": float(csub.loc["interaction_effect_window_max_K", "q05"]),
                            "interaction_dT_peak_q95": float(csub.loc["interaction_effect_window_max_K", "q95"]),
                            "interaction_dC_tot_med": float(csub.loc["interaction_effect_cumulative_net_uptake_PgC", "median"]),
                            "interaction_dC_tot_q05": float(csub.loc["interaction_effect_cumulative_net_uptake_PgC", "q05"]),
                            "interaction_dC_tot_q95": float(csub.loc["interaction_effect_cumulative_net_uptake_PgC", "q95"]),
                        })
                rows_psum.append(rec)

    pd.DataFrame(rows_ptraj).to_csv(out / "retention_temperature.csv", index=False)
    pd.DataFrame(rows_psum).to_csv(out / "policy_summary.csv", index=False)
    print("EXTRACTION COMPLETE:", sorted(p.name for p in out.glob("*.csv")))


if __name__ == "__main__":
    main()
