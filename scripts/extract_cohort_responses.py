"""Extract paired carbon, climate and cohort statistics from the model trajectories."""
from __future__ import annotations

import argparse
import io
import json
import pathlib
import sys
import tarfile
import time
import numpy as np
import pandas as pd
import xarray as xr

REGIONS_11 = (
    "ROWO", "AFRICA", "CHINA+", "EUROPE", "INDIA+", "LATIN_AM",
    "MIDDLE_EAST", "NORTH_AM", "PAC_OECD", "REF_ECON", "REST_ASIA",
)
ZONES: dict[str, list[str]] = {
    "Tropical/Subtropical": ["LATIN_AM", "AFRICA", "INDIA+", "REST_ASIA", "ROWO", "MIDDLE_EAST"],
    "Temperate": ["NORTH_AM", "EUROPE", "CHINA+", "PAC_OECD"],
    "Boreal": ["REF_ECON"],
}
ZONE_MAP: dict[str, str] = {r: z for z, rlist in ZONES.items() for r in rlist}
ALL_PATHWAYS = ["H", "HL", "M", "VL", "LN"]
AGED_8 = ["0_to_5", "5_to_10", "10_to_20", "20_to_30", "30_to_40", "40_to_60", "60_to_100", "100_plus"]
UNDER_10 = ["0_to_5", "5_to_10"]
UNDER_20 = ["0_to_5", "5_to_10", "10_to_20"]
AGE_20_40 = ["20_to_30", "30_to_40"]
UNDER_40 = ["0_to_5", "5_to_10", "10_to_20", "20_to_30", "30_to_40"]
GE_40 = ["40_to_60", "60_to_100", "100_plus"]
GE_10 = ["10_to_20", "20_to_30", "30_to_40", "40_to_60", "60_to_100", "100_plus"]

BANDS_12 = (
    "0-19", "20-39", "40-59", "60-79", "80-99",
    "100-119", "120-139", "140-159", "160-179", "180-199", "200-298", ">=299",
)
EDGES_12 = np.array([20, 40, 60, 80, 100, 120, 140, 160, 180, 200, 299], dtype=float)
BANDS_6_SPECS = [
    ("0-19", "0 <= age < 20", ["0-19"]),
    ("20-39", "20 <= age < 40", ["20-39"]),
    ("40-59", "40 <= age < 60", ["40-59"]),
    ("60-99", "60 <= age < 100", ["60-79", "80-99"]),
    ("100-139", "100 <= age < 140", ["100-119", "120-139"]),
    (">=140", "age >= 140 (incl. unaged primary in model)", ["140-159", "160-179", "180-199", "200-298", ">=299"]),
]


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def check_member_order(source_configs: np.ndarray, *datasets: xr.Dataset) -> None:
    positions = np.arange(len(source_configs))
    for dataset in datasets:
        path = str(dataset.encoding.get("source", "dataset"))
        np.testing.assert_array_equal(dataset["config"].values, positions, err_msg=path)
        np.testing.assert_array_equal(dataset["source_config"].values, source_configs, err_msg=path)


def qstats(arr: np.ndarray, *, quantile_method: str = "linear") -> dict[str, float | int]:
    a = np.asarray(arr, dtype=float)
    valid = a[np.isfinite(a)]
    if valid.size == 0:
        return {
            "n": 0, "mean": np.nan, "median": np.nan,
            "q05": np.nan, "q95": np.nan, "pos_n": 0, "neg_n": 0,
        }
    return {
        "n": int(valid.size),
        "mean": float(np.mean(valid)),
        "median": float(np.median(valid)),
        "q05": float(np.quantile(valid, 0.05, method=quantile_method)),
        "q95": float(np.quantile(valid, 0.95, method=quantile_method)),
        "pos_n": int((valid > 0.0).sum()),
        "neg_n": int((valid < 0.0).sum()),
    }


def align_temp(dfut: xr.Dataset, dhist: xr.Dataset, anc: xr.DataArray) -> xr.DataArray:
    t22 = dhist["D_Tg"].sel(year=2022) - anc + 1.15
    tf = dfut["D_Tg"].sel(year=slice(2023, 2099)) - anc + 1.15
    return xr.concat([t22.expand_dims(year=[2022]), tf], dim="year")


def raw_temp(dfut: xr.Dataset, dhist: xr.Dataset, pi_base: xr.DataArray) -> xr.DataArray:
    t22 = dhist["D_Tg"].sel(year=2022) - pi_base
    tf = dfut["D_Tg"].sel(year=slice(2023, 2099)) - pi_base
    return xr.concat([t22.expand_dims(year=[2022]), tf], dim="year")


def overshoot_metrics(T: xr.DataArray) -> dict[str, np.ndarray]:
    """Compute member-wise peak, 2099 value, 1.5 C exceedance years, state, and return year."""
    yrs = T["year"].values.astype(int)  # 2022..2099 (78 years)
    tv = T.transpose("config", "year").values
    n = tv.shape[0]
    pk = tv.max(axis=1)
    pk_yr = np.array([yrs[np.where(tv[i] == pk[i])[0][-1]] for i in range(n)], dtype=int)
    t99 = tv[:, -1]
    # 77 future years: 2023..2099
    t23 = tv[:, 1:]
    n_above = (t23 > 1.5).sum(axis=1).astype(int)
    state = np.empty(n, dtype=object)
    ret_yr = np.full(n, np.nan, dtype=float)
    for i in range(n):
        above_all = np.where(tv[i] > 1.5)[0]
        if len(above_all) == 0:
            state[i] = "never_above"
        elif tv[i, -1] > 1.5:
            state[i] = "exceeded_still_above"
        else:
            state[i] = "exceeded_returned"
            ret_yr[i] = float(yrs[above_all[-1] + 1])
    return {
        "peak": pk,
        "peak_yr": pk_yr,
        "t99": t99,
        "n_above_77": n_above,
        "state": state,
        "ret_yr": ret_yr,
    }


def extract_1_eval_2020_6bands(base: pathlib.Path) -> pd.DataFrame:
    """forest_age_2020.csv from state_2020.nc & gami_v31_realizations.csv."""
    log("[1/8] Extracting forest_age_2020.csv ...")
    ckpt_path = base / "historical_emissions/H1/checkpoints/state_2020.nc"
    gami_path = base / "evaluation_2020/gami_v31_realizations.csv"
    comp_path = base / "evaluation_2020/model_age_composition_all500.csv.gz"

    with xr.open_dataset(ckpt_path) as state:
        assert int(state["year"]) == 2020
        source_configs = state["source_config"].values.astype(int)
        regs = tuple(state["reg_land"].values.astype(str).tolist())
        assert regs == REGIONS_11
        births = state["birth_time"].values
        age = 2020.0 - births
        band_idx = np.searchsorted(EDGES_12, age, side="right")
        mature = state["rf_A_primary"].transpose("config", "reg_land").values  # (500, 11)
        areas_12 = np.zeros((len(source_configs), len(REGIONS_11), len(BANDS_12)), dtype=float)
        for start in range(0, len(source_configs), 50):
            sl = slice(start, start + 50)
            cohort_area = state["rf_A_forest"].isel(config=sl).transpose(
                "config", "reg_land", "forest_class", "birth_time"
            ).values
            assert not np.any(cohort_area[..., age < 0.0] > 0.0)
            by_birth = cohort_area.sum(axis=2)  # (batch, 11, birth_time)
            for bi in range(len(BANDS_12)):
                areas_12[sl, :, bi] = by_birth[..., band_idx == bi].sum(axis=-1)
        # Comparable distribution includes legacy unaged primary in terminal >=299 band
        areas_12[:, :, -1] += mature

    # Cross-check against evaluation_2020/model_age_composition_all500.csv.gz
    m_comp = pd.read_csv(comp_path)
    m_glob_ref = (
        m_comp[m_comp["region"] == "GLOBAL"]
        .pivot(index="source_config", columns="age_band", values="area_Mha")
        .loc[source_configs, list(BANDS_12)]
        .to_numpy()
    )
    np.testing.assert_allclose(areas_12.sum(axis=1), m_glob_ref, rtol=0.0, atol=1e-9)

    # Read GAMI v3.1 20-map realizations (12 published bands matching BANDS_12)
    gami = pd.read_csv(gami_path)
    assert set(BANDS_12).issubset(set(gami["age_band"].unique()))
    gami_members = sorted(gami["product_member"].unique())
    assert len(gami_members) == 20

    band12_to_idx = {b: i for i, b in enumerate(BANDS_12)}
    zone_order = [
        ("Global", list(REGIONS_11)),
        ("Tropical/Subtropical", ZONES["Tropical/Subtropical"]),
        ("Temperate", ZONES["Temperate"]),
        ("Boreal", ZONES["Boreal"]),
    ]

    rows = []
    for zname, rlist in zone_order:
        r_idx = [REGIONS_11.index(r) for r in rlist]
        mod_12_z = areas_12[:, r_idx, :].sum(axis=1)  # (500, 12)
        mod_tot_z = mod_12_z.sum(axis=1)  # (500,)

        if zname == "Global":
            # Use official GLOBAL row of GAMI v3.1 (includes coastal UNASSIGNED cells, matching eval_2020_age_bands.csv)
            g_sub = (
                gami[gami["region"] == "GLOBAL"]
                .pivot(index="product_member", columns="age_band", values="area_Mha")
                .loc[gami_members, list(BANDS_12)]
                .to_numpy()
            )
        else:
            g_sub = (
                gami[gami["region"].isin(rlist)]
                .groupby(["product_member", "age_band"], as_index=False)["area_Mha"]
                .sum()
                .pivot(index="product_member", columns="age_band", values="area_Mha")
                .loc[gami_members, list(BANDS_12)]
                .to_numpy()
            )
        gami_tot_z = g_sub.sum(axis=1)  # (20,)

        # Merge into 6 bands INSIDE each model member (n=500) and each GAMI map (n=20)
        mod_6_area = np.zeros((500, len(BANDS_6_SPECS)), dtype=float)
        gami_6_area = np.zeros((20, len(BANDS_6_SPECS)), dtype=float)
        for b6_i, (_, _, src_bands) in enumerate(BANDS_6_SPECS):
            s_idx = [band12_to_idx[b] for b in src_bands]
            mod_6_area[:, b6_i] = mod_12_z[:, s_idx].sum(axis=1)
            gami_6_area[:, b6_i] = g_sub[:, s_idx].sum(axis=1)

        mod_6_share = 100.0 * mod_6_area / mod_tot_z[:, None]
        gami_6_share = 100.0 * gami_6_area / gami_tot_z[:, None]

        # Strict per-member / per-map closure check before ensemble aggregation
        np.testing.assert_allclose(mod_6_share.sum(axis=1), 100.0, rtol=0.0, atol=1e-11)
        np.testing.assert_allclose(gami_6_share.sum(axis=1), 100.0, rtol=0.0, atol=1e-11)

        for b6_i, (b6_lbl, bounds_lbl, src_bands) in enumerate(BANDS_6_SPECS):
            ma = qstats(mod_6_area[:, b6_i])
            ms = qstats(mod_6_share[:, b6_i])
            ga = qstats(gami_6_area[:, b6_i])
            gs = qstats(gami_6_share[:, b6_i])
            rows.append({
                "zone": zname,
                "age_band": b6_lbl,
                "age_bounds_yr": bounds_lbl,
                "merged_from_12bands": "|".join(src_bands),
                "model_n": ma["n"],
                "model_area_Mha_mean": ma["mean"],
                "model_area_Mha_median": ma["median"],
                "model_area_Mha_p05": ma["q05"],
                "model_area_Mha_p95": ma["q95"],
                "model_share_total_forest_pct_mean": ms["mean"],
                "model_share_total_forest_pct_median": ms["median"],
                "model_share_total_forest_pct_p05": ms["q05"],
                "model_share_total_forest_pct_p95": ms["q95"],
                "gami_n": ga["n"],
                "gami_area_Mha_mean": ga["mean"],
                "gami_area_Mha_median": ga["median"],
                "gami_area_Mha_p05": ga["q05"],
                "gami_area_Mha_p95": ga["q95"],
                "gami_share_total_forest_pct_mean": gs["mean"],
                "gami_share_total_forest_pct_median": gs["median"],
                "gami_share_total_forest_pct_p05": gs["q05"],
                "gami_share_total_forest_pct_p95": gs["q95"],
                "mean_share_difference_pp": ms["mean"] - gs["mean"],
            })

    df_out = pd.DataFrame(rows)
    for zname, _ in zone_order:
        sub = df_out[df_out["zone"] == zname]
        np.testing.assert_allclose(sub["model_share_total_forest_pct_mean"].sum(), 100.0, rtol=0.0, atol=1e-10)
        np.testing.assert_allclose(sub["gami_share_total_forest_pct_mean"].sum(), 100.0, rtol=0.0, atol=1e-10)
    return df_out


def compute_regional_forest_mean_abs_lat() -> dict[str, float]:
    """Weight regional latitude by the LUH3 year-850 forest area."""
    fw_path = pathlib.Path("inputs/spatial/forest850_region_weights.nc")
    with xr.open_dataset(fw_path) as fw:
        regs = list(fw["reg_land"].values.astype(str))
        rf = fw["region_fraction"].values  # (180, 360, 11), lat_region 89.5 .. -89.5
        lat_fine_abs = np.abs(fw["lat"].values)[:, None]  # (720, 1)
        fa850 = fw["forest850_area"].values  # (720, 1440)
        fa850_1deg = fa850.reshape(180, 4, 360, 4).sum(axis=(1, 3))
        fa850_lat_1deg = (fa850 * lat_fine_abs).reshape(180, 4, 360, 4).sum(axis=(1, 3))

    lat_850: dict[str, float] = {}
    for ri, r in enumerate(regs):
        w = (fa850_1deg * rf[:, :, ri]).sum()
        lat_850[r] = float((fa850_lat_1deg * rf[:, :, ri]).sum() / max(w, 1e-30))

    return lat_850


def extract_2_idealized_pools_and_clocks(base: pathlib.Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """stand_carbon_pools.csv & updated regional_stand_clocks.csv."""
    log("[2/8] Extracting stand_carbon_pools.csv & regional_stand_clocks.csv ...")
    reg_df = pd.read_csv(base / "evaluation_2020/regional_display_statistics.csv").set_index("region")
    w_map = reg_df["model_forest_area_Mha_median"].to_dict()

    pools = [
        "forest_live_W", "forest_live_F", "nonforest_live",
        "cwd", "soil", "hwp_new_event", "hwp_shared_legacy", "total_carbon",
    ]
    comp_pools = pools[:-1]

    with xr.open_dataset(base / "stand_experiments/endpoints_all500.nc") as ds_ep, \
         xr.open_dataset(base / "stand_experiments/fluxes_all500.nc") as ds_fl:
        regs_id = list(ds_ep["reg_land"].values.astype(str))
        yrs_ep = ds_ep["relative_year"].values.astype(int)  # 0..100
        assert list(yrs_ep) == list(range(0, 101))
        w_arr = np.array([float(w_map[r]) for r in regs_id], dtype=float)

        # Verify component pools sum to total_carbon in endpoints_all500.nc
        for exp in ("L1", "L2"):
            csum = sum(ds_ep[p].sel(experiment=exp).values for p in comp_pools)
            np.testing.assert_allclose(csum, ds_ep["total_carbon"].sel(experiment=exp).values, rtol=0.0, atol=1e-8)

        zone_defs = [("Global", regs_id), *ZONES.items()]
        cu_l1 = ds_fl["cumulative_net_uptake"].sel(experiment="L1").transpose("config", "relative_year", "reg_land").values
        cu_l2 = ds_fl["cumulative_net_uptake"].sel(experiment="L2").transpose("config", "relative_year", "reg_land").values

        rows_pool = []
        for gname, rlist in zone_defs:
            idx = [regs_id.index(r) for r in rlist]
            wz = w_arr[idx] / w_arr[idx].sum()
            d_cu_flux_z = ((cu_l1[:, :, idx] - cu_l2[:, :, idx]) * wz[None, None, :]).sum(axis=2)  # (500, 100) for yr 1..100

            for pname in pools:
                v1 = ds_ep[pname].sel(experiment="L1").transpose("config", "relative_year", "reg_land").values
                v2 = ds_ep[pname].sel(experiment="L2").transpose("config", "relative_year", "reg_land").values
                z1 = (v1[:, :, idx] * wz[None, None, :]).sum(axis=2)  # (500, 101)
                z2 = (v2[:, :, idx] * wz[None, None, :]).sum(axis=2)  # (500, 101)
                dl1 = z1 - z1[:, [0]]
                dl2 = z2 - z2[:, [0]]
                ddiff = dl1 - dl2
                if pname == "total_carbon":
                    # Cross-check against fluxes_all500.nc delta_cumulative_net_uptake_MgC_ha (relative_year 1..100)
                    np.testing.assert_allclose(ddiff[:, 1:], d_cu_flux_z, rtol=0.0, atol=1e-7)
                for yi, yr in enumerate(yrs_ep):
                    s1 = qstats(dl1[:, yi])
                    s2 = qstats(dl2[:, yi])
                    sd = qstats(ddiff[:, yi])
                    rows_pool.append({
                        "group": gname,
                        "pool": pname,
                        "relative_year": int(yr),
                        "n": sd["n"],
                        "L1_mean": s1["mean"],
                        "L1_median": s1["median"],
                        "L1_q05": s1["q05"],
                        "L1_q95": s1["q95"],
                        "L2_mean": s2["mean"],
                        "L2_median": s2["median"],
                        "L2_q05": s2["q05"],
                        "L2_q95": s2["q95"],
                        "diff_mean": sd["mean"],
                        "diff_median": sd["median"],
                        "diff_q05": sd["q05"],
                        "diff_q95": sd["q95"],
                        "diff_pos_n": sd["pos_n"],
                        "diff_neg_n": sd["neg_n"],
                    })

        df_pools = pd.DataFrame(rows_pool)
        # Verify pool additivity for diff_mean, L1_mean, L2_mean
        piv_d = df_pools.pivot(index=["group", "relative_year"], columns="pool", values="diff_mean")
        np.testing.assert_allclose(piv_d[comp_pools].sum(axis=1).to_numpy(), piv_d["total_carbon"].to_numpy(), rtol=0.0, atol=1e-9)

        # Updated regional_stand_clocks.csv with forest_mean_abs_lat
        lat_850 = compute_regional_forest_mean_abs_lat()
        log("      forest_mean_abs_lat uses the LUH3 year-850 forest mask")
        yrs_fl = ds_fl["relative_year"].values.astype(int)
        fp1 = ds_fl["forest_production"].sel(experiment="L1").transpose("reg_land", "config", "relative_year")
        fp2 = ds_fl["forest_production"].sel(experiment="L2").transpose("reg_land", "config", "relative_year")
        cu1_r = ds_fl["cumulative_net_uptake"].sel(experiment="L1").transpose("reg_land", "config", "relative_year")
        cu2_r = ds_fl["cumulative_net_uptake"].sel(experiment="L2").transpose("reg_land", "config", "relative_year")

        rows_clk = []
        mask_ge5 = yrs_fl >= 5
        for reg in regs_id:
            gr = (fp1.sel(reg_land=reg) / fp2.sel(reg_land=reg)).values
            dc = (cu1_r.sel(reg_land=reg) - cu2_r.sel(reg_land=reg)).values
            n_cfg = gr.shape[0]
            pk_ages = yrs_fl[np.argmax(gr, axis=1)]
            pk_ratios = np.max(gr, axis=1)
            pb_ages = np.full(n_cfg, np.nan)
            for ci in range(n_cfg):
                hits = np.where(mask_ge5 & (dc[ci] > 0.0))[0]
                if len(hits):
                    pb_ages[ci] = float(yrs_fl[hits[0]])
            st_pk = qstats(pk_ages)
            st_pr = qstats(pk_ratios)
            st_pb = qstats(pb_ages)
            st_dc = qstats(dc[:, -1])
            rows_clk.append({
                "region": reg,
                "zone": ZONE_MAP[reg],
                "is_forested_top10": reg != "MIDDLE_EAST",
                "model_area_2020_Mha": float(reg_df.loc[reg, "model_forest_area_Mha_median"]),
                "forest_mean_abs_lat": lat_850[reg],
                "forest850_mean_abs_lat": lat_850[reg],
                "peak_age_mean": st_pk["mean"],
                "peak_age_med": st_pk["median"],
                "peak_age_q05": st_pk["q05"],
                "peak_age_q95": st_pk["q95"],
                "peak_ratio_mean": st_pr["mean"],
                "peak_ratio_med": st_pr["median"],
                "payback_n": st_pb["n"],
                "payback_age_mean": st_pb["mean"],
                "payback_age_med": st_pb["median"],
                "payback_age_q05": st_pb["q05"],
                "payback_age_q95": st_pb["q95"],
                "yr100_dC_mean": st_dc["mean"],
                "yr100_dC_med": st_dc["median"],
                "yr100_dC_q05": st_dc["q05"],
                "yr100_dC_q95": st_dc["q95"],
            })
        df_clk = pd.DataFrame(rows_clk)

    return df_pools, df_clk


def extract_4_5_8_climate_and_regional(
    base: pathlib.Path,
    source_configs: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, np.ndarray]]:
    """Extract paired historical and future climate and carbon summaries.
    - paired_pathway_timeseries.csv
    - regional_overshoot_carbon.csv
    - historical_atmosphere.csv
    - pathway_members.csv
    - wood_load_members.csv
    Also returns `peak_yr_H0_by_sc` for subsequent cohort analysis.
    """
    log("[3/8] Extracting historical and five-pathway climate and carbon tables ...")
    h0_he = xr.open_dataset(base / "historical_emissions/H0/annual_summary.nc")
    h1_he = xr.open_dataset(base / "historical_emissions/H1/annual_summary.nc")
    h0_hc = xr.open_dataset(base / "historical_concentration/H0/annual_summary.nc")
    h1_hc = xr.open_dataset(base / "historical_concentration/H1/annual_summary.nc")
    check_member_order(source_configs, h0_he, h1_he, h0_hc, h1_hc)

    anc0 = h0_he["D_Tg"].sel(year=slice(2013, 2022)).mean("year")
    anc1 = h1_he["D_Tg"].sel(year=slice(2013, 2022)).mean("year")
    pi0 = h0_he["D_Tg"].sel(year=slice(1850, 1900)).mean("year")
    pi1 = h1_he["D_Tg"].sel(year=slice(1850, 1900)).mean("year")

    # --- historical_atmosphere.csv (1750-2022) ---
    yrs_hist = np.arange(1750, 2023, dtype=int)
    rows_ed3 = []
    for mode_lbl, d0, d1 in [("emissions", h0_he, h1_he), ("concentration", h0_hc, h1_hc)]:
        pi0_m = d0["D_Tg"].sel(year=slice(1850, 1900)).mean("year")
        pi1_m = d1["D_Tg"].sel(year=slice(1850, 1900)).mean("year")
        u0 = (d0["D_Fland"] - d0["D_Eluc"]).sum("reg_land").sel(year=yrs_hist).transpose("config", "year").values
        u1 = (d1["D_Fland"] - d1["D_Eluc"]).sum("reg_land").sel(year=yrs_hist).transpose("config", "year").values
        du = u1 - u0
        dcum = np.cumsum(du, axis=1)
        dco2 = (d1["D_CO2"] - d0["D_CO2"]).sel(year=yrs_hist).transpose("config", "year").values
        dt_nat = (d1["D_Tg"] - d0["D_Tg"]).sel(year=yrs_hist).transpose("config", "year").values
        dt_raw = ((d1["D_Tg"].sel(year=yrs_hist) - pi1_m) - (d0["D_Tg"].sel(year=yrs_hist) - pi0_m)).transpose("config", "year").values

        dcveg = (d1["Cveg"] - d0["Cveg"]).sum(["reg_land", "bio_land"]).sel(year=yrs_hist).transpose("config", "year").values
        dccwd = (d1["Ccwd"] - d0["Ccwd"]).sum(["reg_land", "bio_land"]).sel(year=yrs_hist).transpose("config", "year").values
        dcsoil = (d1["Csoil"] - d0["Csoil"]).sum(["reg_land", "bio_land"]).sel(year=yrs_hist).transpose("config", "year").values
        dchwp = (d1["Chwp"] - d0["Chwp"]).sum(["reg_land", "bio_land"]).sel(year=yrs_hist).transpose("config", "year").values
        dcland = dcveg + dccwd + dcsoil + dchwp

        for yi, yr in enumerate(yrs_hist):
            rec: dict[str, float | int | str] = {"driving_mode": mode_lbl, "year": int(yr), "n": 500}
            for pfx, arr in [
                ("dNBP_PgC_yr", du[:, yi]),
                ("dC_cum_PgC", dcum[:, yi]),
                ("dCO2_ppm", dco2[:, yi]),
                ("dT_native_K", dt_nat[:, yi]),
                ("dT_raw_1850_1900_K", dt_raw[:, yi]),
                ("dCveg_PgC", dcveg[:, yi]),
                ("dCcwd_PgC", dccwd[:, yi]),
                ("dCsoil_PgC", dcsoil[:, yi]),
                ("dChwp_PgC", dchwp[:, yi]),
                ("dCland_total_PgC", dcland[:, yi]),
            ]:
                st = qstats(arr)
                rec[f"{pfx}_mean"] = st["mean"]
                rec[f"{pfx}_median"] = st["median"]
                rec[f"{pfx}_q05"] = st["q05"]
                rec[f"{pfx}_q95"] = st["q95"]
            rows_ed3.append(rec)
    df_ed3_ec = pd.DataFrame(rows_ed3)
    np.testing.assert_allclose(
        df_ed3_ec[["dCveg_PgC_mean", "dCcwd_PgC_mean", "dCsoil_PgC_mean", "dChwp_PgC_mean"]].sum(axis=1).to_numpy(),
        df_ed3_ec["dCland_total_PgC_mean"].to_numpy(),
        rtol=0.0,
        atol=1e-9,
    )

    # 2022 annual dNBP and dCO2 for joining smoothly onto 2022..2099 paired series
    dnbp_emis_2022 = ((h1_he["D_Fland"] - h1_he["D_Eluc"]).sum("reg_land") - (h0_he["D_Fland"] - h0_he["D_Eluc"]).sum("reg_land")).sel(year=2022).values
    dnbp_conc_2022 = ((h1_hc["D_Fland"] - h1_hc["D_Eluc"]).sum("reg_land") - (h0_hc["D_Fland"] - h0_hc["D_Eluc"]).sum("reg_land")).sel(year=2022).values
    dco2_emis_2022 = (h1_he["D_CO2"] - h0_he["D_CO2"]).sel(year=2022).values

    pm_ref = pd.read_csv(base / "own_history_analysis/paired_members_all500.csv")

    rows_ts = []
    rows_reg = []
    rows_ed4_mem = []
    peak_yr_H0_by_sc: dict[str, np.ndarray] = {}

    yrs_22_99 = np.arange(2022, 2100, dtype=int)
    for sc in ALL_PATHWAYS:
        with xr.open_dataset(base / f"future_emissions/{sc}/H0/annual_summary.nc") as fe0, \
             xr.open_dataset(base / f"future_emissions/{sc}/H1/annual_summary.nc") as fe1, \
             xr.open_dataset(base / f"future_concentration/{sc}/H0/annual_summary.nc") as fc0, \
             xr.open_dataset(base / f"future_concentration/{sc}/H1/annual_summary.nc") as fc1:
            check_member_order(source_configs, fe0, fe1, fc0, fc1)
            regs = list(fe1["reg_land"].values.astype(str))
            T0_al = align_temp(fe0, h0_he, anc0)
            T1_al = align_temp(fe1, h1_he, anc1)
            T0_rw = raw_temp(fe0, h0_he, pi0)
            T1_rw = raw_temp(fe1, h1_he, pi1)

            m0_al = overshoot_metrics(T0_al)
            m1_al = overshoot_metrics(T1_al)
            m0_rw = overshoot_metrics(T0_rw)
            m1_rw = overshoot_metrics(T1_rw)
            peak_yr_H0_by_sc[sc] = m0_al["peak_yr"].copy()

            t0_al_v = T0_al.transpose("config", "year").values  # (500, 78)
            t1_al_v = T1_al.transpose("config", "year").values
            t0_rw_v = T0_rw.transpose("config", "year").values
            t1_rw_v = T1_rw.transpose("config", "year").values
            dt_al_v = t1_al_v - t0_al_v
            dt_rw_v = t1_rw_v - t0_rw_v

            # Regional & global emissions-driven dNBP (2023..2099)
            du_emis_r = (
                (fe1["D_Fland"] - fe1["D_Eluc"]) - (fe0["D_Fland"] - fe0["D_Eluc"])
            ).sel(year=slice(2023, 2099)).transpose("config", "year", "reg_land").values  # (500, 77, 11)
            du_emis_g_23 = du_emis_r.sum(axis=2)  # (500, 77)
            du_emis_g = np.concatenate([dnbp_emis_2022[:, None], du_emis_g_23], axis=1)  # (500, 78)
            dcum_emis_g = np.concatenate([np.zeros((500, 1)), np.cumsum(du_emis_g_23, axis=1)], axis=1)

            # Concentration-driven dNBP (2023..2099)
            du_conc_g_23 = (
                (fc1["D_Fland"] - fc1["D_Eluc"]).sum("reg_land")
                - (fc0["D_Fland"] - fc0["D_Eluc"]).sum("reg_land")
            ).sel(year=slice(2023, 2099)).transpose("config", "year").values  # (500, 77)
            du_conc_g = np.concatenate([dnbp_conc_2022[:, None], du_conc_g_23], axis=1)
            dcum_conc_g = np.concatenate([np.zeros((500, 1)), np.cumsum(du_conc_g_23, axis=1)], axis=1)

            # Paired CO2 diff (emissions-driven, 2022..2099)
            dco2_23 = (fe1["D_CO2"] - fe0["D_CO2"]).sel(year=slice(2023, 2099)).transpose("config", "year").values
            dco2_g = np.concatenate([dco2_emis_2022[:, None], dco2_23], axis=1)

            # paired_pathway_timeseries.csv
            for yi, yr in enumerate(yrs_22_99):
                rec_t: dict[str, float | int | str] = {"scenario": sc, "year": int(yr), "n": 500}
                for pfx, arr in [
                    ("T_H1_aligned", t1_al_v[:, yi]),
                    ("T_H0_aligned", t0_al_v[:, yi]),
                    ("T_H1_raw", t1_rw_v[:, yi]),
                    ("T_H0_raw", t0_rw_v[:, yi]),
                    ("dT_aligned", dt_al_v[:, yi]),
                    ("dT_raw", dt_rw_v[:, yi]),
                    ("dNBP_emis_PgC_yr", du_emis_g[:, yi]),
                    ("dC_cum_emis_PgC", dcum_emis_g[:, yi]),
                    ("dNBP_conc_PgC_yr", du_conc_g[:, yi]),
                    ("dC_cum_conc_PgC", dcum_conc_g[:, yi]),
                    ("dCO2_emis_ppm", dco2_g[:, yi]),
                ]:
                    st = qstats(arr)
                    rec_t[f"{pfx}_mean"] = st["mean"]
                    rec_t[f"{pfx}_median"] = st["median"]
                    rec_t[f"{pfx}_q05"] = st["q05"]
                    rec_t[f"{pfx}_q95"] = st["q95"]
                rows_ts.append(rec_t)

            # regional_overshoot_carbon.csv (member-wise own H0 peak split)
            tot_r = du_emis_r.sum(axis=1)  # (500, 11)
            pre_r = np.array(
                [du_emis_r[i, : max(0, int(m0_al["peak_yr"][i]) - 2022), :].sum(axis=0) for i in range(500)],
                dtype=float,
            )
            post_r = tot_r - pre_r

            for ri, reg in enumerate(regs):
                for period, arr_r in [("prepeak", pre_r[:, ri]), ("postpeak", post_r[:, ri]), ("total", tot_r[:, ri])]:
                    st_r = qstats(arr_r)
                    rows_reg.append({
                        "scenario": sc,
                        "region": reg,
                        "zone": ZONE_MAP[reg],
                        "period": period,
                        **st_r,
                    })

            # Verify exact closure against zone-summed means
            for zname, rlist in [*ZONES.items(), ("Global", regs)]:
                z_idx = [regs.index(r) for r in rlist]
                for period, mat in [("prepeak", pre_r), ("postpeak", post_r), ("total", tot_r)]:
                    z_mean = float(mat[:, z_idx].sum(axis=1).mean())
                    reg_sum_mean = sum(
                        r["mean"] for r in rows_reg
                        if r["scenario"] == sc and r["region"] in rlist and r["period"] == period
                    )
                    np.testing.assert_allclose(reg_sum_mean, z_mean, rtol=0.0, atol=1e-10)

            # pathway_members.csv (2500 rows)
            pre_g = pre_r.sum(axis=1)
            post_g = post_r.sum(axis=1)
            tot_g = tot_r.sum(axis=1)
            tot_conc_g = du_conc_g_23.sum(axis=1)
            for i in range(500):
                rows_ed4_mem.append({
                    "scenario": sc,
                    "member_position": i,
                    "source_config": int(source_configs[i]),
                    "peak_yr_H0_aligned": int(m0_al["peak_yr"][i]),
                    "peak_yr_H1_aligned": int(m1_al["peak_yr"][i]),
                    "years_to_peak_from_2023_H0": int(m0_al["peak_yr"][i]) - 2023,
                    "years_to_peak_from_2023_H1": int(m1_al["peak_yr"][i]) - 2023,
                    "T_peak_H0_aligned": float(m0_al["peak"][i]),
                    "T_peak_H1_aligned": float(m1_al["peak"][i]),
                    "T_2099_H0_aligned": float(m0_al["t99"][i]),
                    "T_2099_H1_aligned": float(m1_al["t99"][i]),
                    "dT_peak_aligned": float(m1_al["peak"][i] - m0_al["peak"][i]),
                    "dT_2099_aligned": float(m1_al["t99"][i] - m0_al["t99"][i]),
                    "peak_yr_H0_raw": int(m0_rw["peak_yr"][i]),
                    "peak_yr_H1_raw": int(m1_rw["peak_yr"][i]),
                    "dT_peak_raw": float(m1_rw["peak"][i] - m0_rw["peak"][i]),
                    "dT_2099_raw": float(m1_rw["t99"][i] - m0_rw["t99"][i]),
                    "years_above_1p5_H0": int(m0_al["n_above_77"][i]),
                    "years_above_1p5_H1": int(m1_al["n_above_77"][i]),
                    "dN77": int(m1_al["n_above_77"][i] - m0_al["n_above_77"][i]),
                    "state_H0": str(m0_al["state"][i]),
                    "state_H1": str(m1_al["state"][i]),
                    "return_yr_H0": float(m0_al["ret_yr"][i]),
                    "return_yr_H1": float(m1_al["ret_yr"][i]),
                    "dC_prepeak_emis": float(pre_g[i]),
                    "dC_postpeak_emis": float(post_g[i]),
                    "dC_total_emis": float(tot_g[i]),
                    "dC_total_conc": float(tot_conc_g[i]),
                    "dCO2_2099_emis_ppm": float(dco2_23[i, -1]),
                })

    df_ts = pd.DataFrame(rows_ts)
    df_reg = pd.DataFrame(rows_reg)
    df_ed4_mem = pd.DataFrame(rows_ed4_mem)

    # Cross-check all 2500 rows of pathway_members against official own_history_analysis/paired_members_all500.csv
    chk = df_ed4_mem.merge(pm_ref, on=["scenario", "member_position", "source_config"], validate="one_to_one")
    assert len(chk) == 2500
    np.testing.assert_array_equal(chk["peak_yr_H0_aligned"], chk["reference_window_max_year"])
    np.testing.assert_array_equal(chk["peak_yr_H1_aligned"], chk["comparison_window_max_year"])
    np.testing.assert_allclose(chk["dT_peak_aligned"], chk["delta_window_max_K"], rtol=0.0, atol=1e-9)
    np.testing.assert_allclose(chk["dT_2099_aligned"], chk["delta_T2099_K"], rtol=0.0, atol=1e-9)
    np.testing.assert_array_equal(chk["years_above_1p5_H0"], chk["reference_exceedance_years_77"])
    np.testing.assert_array_equal(chk["years_above_1p5_H1"], chk["comparison_exceedance_years_77"])
    np.testing.assert_array_equal(chk["dN77"], chk["delta_exceedance_years_77"])
    np.testing.assert_array_equal(chk["state_H0"], chk["reference_state"])
    np.testing.assert_array_equal(chk["state_H1"], chk["comparison_state"])
    same_pk = chk["peak_yr_H0_aligned"] == chk["peak_yr_H1_aligned"]
    np.testing.assert_allclose(chk.loc[same_pk, "dC_prepeak_emis"], chk.loc[same_pk, "delta_prepeak_net_PgC"], rtol=0.0, atol=1e-8)
    np.testing.assert_allclose(chk["dC_total_emis"], chk["delta_cumulative_net_PgC"], rtol=0.0, atol=1e-8)
    np.testing.assert_allclose(chk["dC_prepeak_emis"] + chk["dC_postpeak_emis"], chk["dC_total_emis"], rtol=0.0, atol=1e-10)

    # --- Update wood_load_members.csv with dC_prepeak_PgC & dC_total_PgC ---
    hist_cache: dict[str, xr.Dataset] = {"H0": h0_he, "H1": h1_he}
    rows_ms = []
    for sc in ("VL", "LN"):
        with xr.open_dataset(base / f"future_emissions/{sc}/H0/annual_summary.nc") as f0:
            T0 = align_temp(f0, h0_he, anc0)
            m0 = overshoot_metrics(T0)
            u0 = (f0["D_Fland"] - f0["D_Eluc"]).sum("reg_land").sel(year=slice(2023, 2099)).transpose("config", "year").values
        for m_val, hkey, fpath in [
            (0.00, "H1_m000", base / f"wood_maintenance_sensitivity/{sc}/m000/annual_summary.nc"),
            (0.15, "H1_m015", base / f"wood_maintenance_sensitivity/{sc}/m015/annual_summary.nc"),
            (0.32, "H1", base / f"future_emissions/{sc}/H1/annual_summary.nc"),
            (0.50, "H1_m050", base / f"wood_maintenance_sensitivity/{sc}/m050/annual_summary.nc"),
        ]:
            hh = hist_cache.get(hkey)
            if hh is None:
                hh = xr.open_dataset(base / f"historical_emissions/{hkey}/annual_summary.nc")
                check_member_order(source_configs, hh)
                hist_cache[hkey] = hh
            anc_m = hh["D_Tg"].sel(year=slice(2013, 2022)).mean("year")
            with xr.open_dataset(fpath) as ff:
                check_member_order(source_configs, ff)
                T1 = align_temp(ff, hh, anc_m)
                m1 = overshoot_metrics(T1)
                u1 = (ff["D_Fland"] - ff["D_Eluc"]).sum("reg_land").sel(year=slice(2023, 2099)).transpose("config", "year").values
            du = u1 - u0
            pre = np.array([du[i, : max(0, int(m0["peak_yr"][i]) - 2022)].sum() for i in range(500)], dtype=float)
            tot = du.sum(axis=1)
            post = tot - pre
            for ci in range(500):
                rows_ms.append({
                    "scenario": sc,
                    "m": m_val,
                    "member_position": ci,
                    "source_config": int(source_configs[ci]),
                    "ordered_source_config": int(source_configs[ci]),
                    "dT_peak_K": float(m1["peak"][ci] - m0["peak"][ci]),
                    "dT_2099_K": float(m1["t99"][ci] - m0["t99"][ci]),
                    "dC_prepeak_PgC": float(pre[ci]),
                    "dC_postpeak_PgC": float(post[ci]),
                    "dC_total_PgC": float(tot[ci]),
                })

    for k, ds_h in hist_cache.items():
        if k not in ("H0", "H1"):
            ds_h.close()
    h0_he.close()
    h1_he.close()
    h0_hc.close()
    h1_hc.close()

    df_ms = pd.DataFrame(rows_ms)
    return df_ts, df_reg, df_ed3_ec, df_ed4_mem, df_ms, peak_yr_H0_by_sc


def extract_3_and_6_detailed_age_5pathways(
    base: pathlib.Path, peak_yr_H0_by_sc: dict[str, np.ndarray], source_configs: np.ndarray
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize stand production and clearing across five pathways.
    - direct_npp_by_age.csv (with area_Mha_mean, direct_NPP_PgC_yr_mean, mean_unit_direct_NPP, own H0 prepeak & 2023-2047)
    - clearing_by_age_and_pathway.csv (member-first 2023-2099 sum, then 500-member stats for clearing & standing harvest)
    """
    log("[4/8] Extracting direct_npp_by_age.csv & clearing_by_age_and_pathway.csv ...")
    rows_eng = []
    rows_clr = []

    for sc in ALL_PATHWAYS:
        pk_h0 = peak_yr_H0_by_sc[sc]  # (500,)
        with xr.open_dataset(base / f"future_emissions/{sc}/H1/detailed_age_annual.nc") as da:
            check_member_order(source_configs, da)
            regs = list(da["reg_land"].values.astype(str))
            trop_idx = [regs.index(r) for r in ZONES["Tropical/Subtropical"]]
            yrs = da["year"].values.astype(int)  # 2023..2099 (77 years)
            assert list(yrs) == list(range(2023, 2100))

            # --- Part A: (Age engine direct NPP & area) ---
            # Read (year: 77, config: 500, reg_land: 11, detailed_age_group: 10)
            dnpp_all = da["age_direct_NPP_PgC_yr"].sum("tissue").transpose(
                "config", "year", "reg_land", "detailed_age_group"
            ).values
            aarea_all = da["age_area_Mha"].transpose(
                "config", "year", "reg_land", "detailed_age_group"
            ).values
            dag_list = list(da["detailed_age_group"].values.astype(str))
            aged_idx = [dag_list.index(g) for g in AGED_8]
            prim_idx = dag_list.index("primary_unaged")
            for_idx = [*aged_idx, prim_idx]

            # Verify primary_unaged has zero direct age NPP
            np.testing.assert_allclose(dnpp_all[..., prim_idx], 0.0, rtol=0.0, atol=1e-12)

            # Build window-averaged arrays of shape (500, 11, 10)
            idx_2047 = int(np.where(yrs == 2047)[0][0]) + 1  # 25 years: 2023..2047
            win_arrays: list[tuple[str, np.ndarray, np.ndarray]] = [
                ("prepeak_2023_2047", dnpp_all[:, :idx_2047].mean(axis=1), aarea_all[:, :idx_2047].mean(axis=1)),
                ("century_2023_2099", dnpp_all.mean(axis=1), aarea_all.mean(axis=1)),
            ]
            # Member-wise own H0 pre-peak window (2023 .. peak_yr_H0_aligned[i])
            dnpp_own = np.zeros((500, len(regs), len(dag_list)), dtype=float)
            aarea_own = np.zeros((500, len(regs), len(dag_list)), dtype=float)
            for i in range(500):
                n_pre = max(1, int(pk_h0[i]) - 2022)
                dnpp_own[i] = dnpp_all[i, :n_pre].mean(axis=0)
                aarea_own[i] = aarea_all[i, :n_pre].mean(axis=0)
            win_arrays.insert(0, ("prepeak_own_H0", dnpp_own, aarea_own))

            for wname, dn_w, aa_w in win_arrays:
                for zname, rlist in [*ZONES.items(), ("Global", regs)]:
                    r_idx = [regs.index(r) for r in rlist]
                    dn_z = dn_w[:, r_idx, :].sum(axis=1)  # (500, 10)
                    aa_z = aa_w[:, r_idx, :].sum(axis=1)  # (500, 10)
                    tot_for_mean = float(aa_z[:, for_idx].sum(axis=1).mean())
                    prim_unaged_mean = float(aa_z[:, prim_idx].mean())
                    aged_tot_mean = float(aa_z[:, aged_idx].sum(axis=1).mean())

                    for ag in AGED_8:
                        agi = dag_list.index(ag)
                        dv = dn_z[:, agi]
                        av = aa_z[:, agi]
                        uv_mgc = 1000.0 * dv / np.maximum(av, 1e-12)
                        st_d = qstats(dv)
                        st_a = qstats(av)
                        st_u = qstats(uv_mgc)
                        a_mean = float(st_a["mean"])
                        d_mean = float(st_d["mean"])
                        mean_unit_pgc_per_mha = d_mean / a_mean if a_mean > 0.0 else 0.0
                        mean_unit_mgc_per_ha = 1000.0 * mean_unit_pgc_per_mha
                        rows_eng.append({
                            "scenario": sc,
                            "window": wname,
                            "zone": zname,
                            "age_group": ag,
                            "n": st_a["n"],
                            "area_Mha_mean": a_mean,
                            "area_Mha_med": st_a["median"],
                            "area_Mha_q05": st_a["q05"],
                            "area_Mha_q95": st_a["q95"],
                            "direct_NPP_PgC_yr_mean": d_mean,
                            "direct_NPP_PgC_yr_med": st_d["median"],
                            "direct_NPP_PgC_yr_q05": st_d["q05"],
                            "direct_NPP_PgC_yr_q95": st_d["q95"],
                            "mean_unit_direct_NPP": mean_unit_pgc_per_mha,
                            "mean_unit_direct_NPP_MgC_ha_yr": mean_unit_mgc_per_ha,
                            "unit_direct_NPP_MgC_ha_yr_med": st_u["median"],
                            "unit_direct_NPP_MgC_ha_yr_q05": st_u["q05"],
                            "unit_direct_NPP_MgC_ha_yr_q95": st_u["q95"],
                            "share_aged_forest_pct_mean": 100.0 * a_mean / aged_tot_mean if aged_tot_mean > 0 else 0.0,
                            "share_total_forest_pct_mean": 100.0 * a_mean / tot_for_mean if tot_for_mean > 0 else 0.0,
                            "primary_unaged_area_Mha_mean": prim_unaged_mean,
                            "total_forest_area_Mha_mean": tot_for_mean,
                        })

            # --- Part B: (Clearing & standing harvest 2023-2099 member-first totals) ---
            tb_nf = da["true_birth_area_Mha"].sel(birth_source="nonforest_establishment").sum(["year", "reg_land"]).values  # (500,)
            tb_ph = da["true_birth_area_Mha"].sel(birth_source="primary_harvest").sum(["year", "reg_land"]).values

            # Conversion clear area by region & age: sum over year first -> (500, 11, 10)
            cc_r = da["event_source_age_area_Mha"].sel(event_process="conversion_clear").sum("year").transpose(
                "config", "reg_land", "detailed_age_group"
            ).values
            cc_g = cc_r.sum(axis=1)  # (500, 10)
            cc_trop = cc_r[:, trop_idx, :].sum(axis=1)  # (500, 10)

            cc_w = da["event_source_age_carbon_PgC"].sel(event_process="conversion_clear", tissue="W").sum(
                ["year", "reg_land"]
            ).transpose("config", "detailed_age_group").values  # (500, 10)

            sh_r = da["event_source_age_area_Mha"].sel(event_process="standing_secondary_harvest").sum("year").transpose(
                "config", "reg_land", "detailed_age_group"
            ).values
            sh_g = sh_r.sum(axis=1)  # (500, 10)
            sh_trop = sh_r[:, trop_idx, :].sum(axis=1)
            sh_w = da["event_source_age_carbon_PgC"].sel(event_process="standing_secondary_harvest", tissue="W").sum(
                ["year", "reg_land"]
            ).transpose("config", "detailed_age_group").values  # (500, 10)

            def sel_sum(mat: np.ndarray, names: list[str]) -> np.ndarray:
                return mat[:, [dag_list.index(x) for x in names]].sum(axis=1)

            c_0_5 = sel_sum(cc_g, ["0_to_5"])
            c_5_10 = sel_sum(cc_g, ["5_to_10"])
            c_u10 = sel_sum(cc_g, UNDER_10)
            c_10_20 = sel_sum(cc_g, ["10_to_20"])
            c_u20 = sel_sum(cc_g, UNDER_20)
            c_20_30 = sel_sum(cc_g, ["20_to_30"])
            c_30_40 = sel_sum(cc_g, ["30_to_40"])
            c_20_40 = sel_sum(cc_g, AGE_20_40)
            c_u40 = sel_sum(cc_g, UNDER_40)
            c_40_60 = sel_sum(cc_g, ["40_to_60"])
            c_60_100 = sel_sum(cc_g, ["60_to_100"])
            c_100p = sel_sum(cc_g, ["100_plus"])
            c_ge40 = sel_sum(cc_g, GE_40)
            c_aged = sel_sum(cc_g, AGED_8)
            c_prim = sel_sum(cc_g, ["primary_unaged"])
            c_allf = c_aged + c_prim
            c_u40_trop = sel_sum(cc_trop, UNDER_40)

            s_0_5 = sel_sum(sh_g, ["0_to_5"])
            s_5_10 = sel_sum(sh_g, ["5_to_10"])
            s_u10 = sel_sum(sh_g, UNDER_10)
            s_10_20 = sel_sum(sh_g, ["10_to_20"])
            s_u20 = sel_sum(sh_g, UNDER_20)
            s_20_30 = sel_sum(sh_g, ["20_to_30"])
            s_30_40 = sel_sum(sh_g, ["30_to_40"])
            s_20_40 = sel_sum(sh_g, AGE_20_40)
            s_u40 = sel_sum(sh_g, UNDER_40)
            s_40_60 = sel_sum(sh_g, ["40_to_60"])
            s_60_100 = sel_sum(sh_g, ["60_to_100"])
            s_100p = sel_sum(sh_g, ["100_plus"])
            s_ge40 = sel_sum(sh_g, GE_40)
            s_aged = sel_sum(sh_g, AGED_8)
            s_u40_trop = sel_sum(sh_trop, UNDER_40)

            metric_series = [
                ("gross_planting_Mha", tb_nf),
                ("primary_harvest_new_cohort_Mha", tb_ph),
                ("clearing_0_5_Mha", c_0_5),
                ("clearing_5_10_Mha", c_5_10),
                ("clearing_under10_Mha", c_u10),
                ("clearing_10_20_Mha", c_10_20),
                ("clearing_under20_Mha", c_u20),
                ("clearing_20_30_Mha", c_20_30),
                ("clearing_30_40_Mha", c_30_40),
                ("clearing_20_40_Mha", c_20_40),
                ("clearing_under40_Mha", c_u40),
                ("clearing_40_60_Mha", c_40_60),
                ("clearing_60_100_Mha", c_60_100),
                ("clearing_100_plus_Mha", c_100p),
                ("clearing_ge40_Mha", c_ge40),
                ("clearing_aged_total_Mha", c_aged),
                ("clearing_primary_unaged_Mha", c_prim),
                ("clearing_all_forest_Mha", c_allf),
                ("clearing_under40_pct_of_aged", 100.0 * c_u40 / c_aged),
                ("clearing_under20_pct_of_aged", 100.0 * c_u20 / c_aged),
                ("clearing_under10_pct_of_aged", 100.0 * c_u10 / c_aged),
                ("clearing_under40_pct_of_all_forest", 100.0 * c_u40 / c_allf),
                ("clearing_under40_tropical_Mha", c_u40_trop),
                ("clearing_under40_tropical_pct", 100.0 * c_u40_trop / c_u40),
                ("clearing_removed_W_under10_PgC", sel_sum(cc_w, UNDER_10)),
                ("clearing_removed_W_10_20_PgC", sel_sum(cc_w, ["10_to_20"])),
                ("clearing_removed_W_20_40_PgC", sel_sum(cc_w, AGE_20_40)),
                ("clearing_removed_W_under40_PgC", sel_sum(cc_w, UNDER_40)),
                ("clearing_removed_W_ge40_PgC", sel_sum(cc_w, GE_40)),
                ("clearing_removed_W_aged_total_PgC", sel_sum(cc_w, AGED_8)),
                ("clearing_removed_W_primary_unaged_PgC", sel_sum(cc_w, ["primary_unaged"])),
                ("standing_harvest_0_5_Mha", s_0_5),
                ("standing_harvest_5_10_Mha", s_5_10),
                ("standing_harvest_under10_Mha", s_u10),
                ("standing_harvest_10_20_Mha", s_10_20),
                ("standing_harvest_under20_Mha", s_u20),
                ("standing_harvest_20_30_Mha", s_20_30),
                ("standing_harvest_30_40_Mha", s_30_40),
                ("standing_harvest_20_40_Mha", s_20_40),
                ("standing_harvest_under40_Mha", s_u40),
                ("standing_harvest_40_60_Mha", s_40_60),
                ("standing_harvest_60_100_Mha", s_60_100),
                ("standing_harvest_100_plus_Mha", s_100p),
                ("standing_harvest_ge40_Mha", s_ge40),
                ("standing_harvest_aged_total_Mha", s_aged),
                ("standing_harvest_under40_pct_of_aged", 100.0 * s_u40 / s_aged),
                ("standing_harvest_under20_pct_of_aged", 100.0 * s_u20 / s_aged),
                ("standing_harvest_under10_pct_of_aged", 100.0 * s_u10 / s_aged),
                ("standing_harvest_under40_tropical_pct", 100.0 * s_u40_trop / s_u40),
                ("standing_harvest_removed_W_0_5_PgC", sel_sum(sh_w, ["0_to_5"])),
                ("standing_harvest_removed_W_5_10_PgC", sel_sum(sh_w, ["5_to_10"])),
                ("standing_harvest_removed_W_under10_PgC", sel_sum(sh_w, UNDER_10)),
                ("standing_harvest_removed_W_10_20_PgC", sel_sum(sh_w, ["10_to_20"])),
                ("standing_harvest_removed_W_20_40_PgC", sel_sum(sh_w, AGE_20_40)),
                ("standing_harvest_removed_W_under40_PgC", sel_sum(sh_w, UNDER_40)),
                ("standing_harvest_removed_W_ge40_PgC", sel_sum(sh_w, GE_40)),
                ("standing_harvest_removed_W_aged_total_PgC", sel_sum(sh_w, AGED_8)),
            ]
            for mname, marr in metric_series:
                st_m = qstats(marr)
                rows_clr.append({"scenario": sc, "metric": mname, **st_m})

    df_eng = pd.DataFrame(rows_eng)
    df_clr = pd.DataFrame(rows_clr)

    # Verify Marimekko exact area * height = flux additivity
    for (sc, win, zn), grp in df_eng.groupby(["scenario", "window", "zone"]):
        prod_sum = float((grp["area_Mha_mean"] * grp["mean_unit_direct_NPP"]).sum())
        flux_sum = float(grp["direct_NPP_PgC_yr_mean"].sum())
        np.testing.assert_allclose(prod_sum, flux_sum, rtol=0.0, atol=1e-12)

    # Verify clearing age-band sum closure
    for sc, grp in df_clr.groupby("scenario"):
        mp = grp.set_index("metric")["mean"]
        np.testing.assert_allclose(
            mp["clearing_under10_Mha"] + mp["clearing_10_20_Mha"] + mp["clearing_20_40_Mha"] + mp["clearing_ge40_Mha"],
            mp["clearing_aged_total_Mha"],
            rtol=0.0,
            atol=1e-9,
        )
        np.testing.assert_allclose(
            mp["standing_harvest_under10_Mha"] + mp["standing_harvest_10_20_Mha"]
            + mp["standing_harvest_20_40_Mha"] + mp["standing_harvest_ge40_Mha"],
            mp["standing_harvest_aged_total_Mha"],
            rtol=0.0,
            atol=1e-9,
        )

    return df_eng, df_clr


def extract_7_p1_and_retention(
    base: pathlib.Path,
    source_configs: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Extract the paired management tables.
    - redistribution_carbon_pools.csv
    - redistribution_members.csv (with per-member Q_requested_PgC, Q_achieved_PgC, Q_shortfall_PgC, Q_change_pct)
    - retention_members.csv (with cancelled_clearing_Mha & land turnover columns)
    - paired_cooling_timeseries.csv (VL/LN <10/<20/<30/<40 yr & P1 paired cooling vs H1_baseline)
    """
    log("[5/8] Extracting redistribution, retention and paired cooling responses ...")
    with xr.open_dataset(base / "historical_emissions/H1/annual_summary.nc") as h1_he:
        anc1 = h1_he["D_Tg"].sel(year=slice(2013, 2022)).mean("year").load()
        t22_h1 = h1_he["D_Tg"].sel(year=2022).load()

    def align_h1_fast(dfut: xr.Dataset) -> xr.DataArray:
        t22 = t22_h1 - anc1 + 1.15
        tf = dfut["D_Tg"].sel(year=slice(2023, 2099)) - anc1 + 1.15
        return xr.concat([t22.expand_dims(year=[2022]), tf], dim="year")

    age_group_defs: list[tuple[str, list[str]]] = [
        ("0_to_5", ["0_to_5"]),
        ("5_to_10", ["5_to_10"]),
        ("under_10", ["0_to_5", "5_to_10"]),
        ("10_to_20", ["10_to_20"]),
        ("20_to_30", ["20_to_30"]),
        ("30_to_40", ["30_to_40"]),
        ("20_to_40", ["20_to_30", "30_to_40"]),
        ("40_to_60", ["40_to_60"]),
        ("60_to_100", ["60_to_100"]),
        ("40_to_100", ["40_to_60", "60_to_100"]),
        ("100_plus", ["100_plus"]),
        ("ge_10", ["10_to_20", "20_to_30", "30_to_40", "40_to_60", "60_to_100", "100_plus"]),
        ("aged_total", AGED_8),
        ("primary_unaged", ["primary_unaged"]),
        ("all_forest_total", [*AGED_8, "primary_unaged"]),
    ]

    rows_p1_det = []
    rows_p1_mem = []
    rows_cool = []

    yrs_22_99 = np.arange(2022, 2100, dtype=int)

    for sc in ("VL", "LN"):
        with xr.open_dataset(base / f"future_emissions/{sc}/H1/annual_summary.nc") as fb, \
             xr.open_dataset(base / f"p1_source_age_redistribution/{sc}/annual_summary.nc") as fp, \
             xr.open_dataset(base / f"p1_source_age_redistribution/{sc}/land_and_wood_services.nc") as lws, \
             xr.open_dataset(base / f"future_emissions/{sc}/H1/detailed_age_annual.nc") as db_det, \
             xr.open_dataset(base / f"p1_source_age_redistribution/{sc}/detailed_age_annual.nc") as dp_det:
            check_member_order(source_configs, fb, fp, lws, db_det, dp_det)
            Tb = align_h1_fast(fb)
            Tp = align_h1_fast(fp)
            mb = overshoot_metrics(Tb)
            mp = overshoot_metrics(Tp)
            pk_yr_h1 = mb["peak_yr"]  # (500,) each member's own H1 baseline peak year!

            # 1) Detailed 8-band differences (P1 - H1) summed over 2023-2099 & reg_land per member
            dag_list = list(dp_det["detailed_age_group"].values.astype(str))
            da_diff = (dp_det["event_source_age_area_Mha"] - db_det["event_source_age_area_Mha"]).sum(
                ["year", "reg_land"]
            ).transpose("event_process", "config", "detailed_age_group").values  # (3, 500, 10)
            dc_w_diff = (dp_det["event_source_age_carbon_PgC"] - db_det["event_source_age_carbon_PgC"]).sel(
                tissue="W"
            ).sum(["year", "reg_land"]).transpose("event_process", "config", "detailed_age_group").values  # (3, 500, 10)
            dc_wf_diff = (dp_det["event_source_age_carbon_PgC"] - db_det["event_source_age_carbon_PgC"]).sum(
                ["year", "reg_land", "tissue"]
            ).transpose("event_process", "config", "detailed_age_group").values  # (3, 500, 10)

            ep_list = list(dp_det["event_process"].values.astype(str))
            i_cc = ep_list.index("conversion_clear")
            i_sh = ep_list.index("standing_secondary_harvest")

            kind_mats = [
                ("conversion_clear_area_Mha", da_diff[i_cc]),
                ("standing_harvest_area_Mha", da_diff[i_sh]),
                ("total_event_area_Mha", da_diff.sum(axis=0)),
                ("conversion_removed_W_PgC", dc_w_diff[i_cc]),
                ("standing_removed_W_PgC", dc_w_diff[i_sh]),
                ("total_removed_W_PgC", dc_w_diff.sum(axis=0)),
                ("total_removed_live_WF_PgC", dc_wf_diff.sum(axis=0)),
            ]
            for kind_name, mat_500_10 in kind_mats:
                for key_name, g_names in age_group_defs:
                    g_idx = [dag_list.index(g) for g in g_names]
                    arr = mat_500_10[:, g_idx].sum(axis=1)
                    rows_p1_det.append({"scenario": sc, "kind": kind_name, "key": key_name, **qstats(arr)})

            # 2) Duration-weighted annual means of substep-end stocks (P1 - H1)
            # Use each member's H1 peak year and 2099, with zero difference at the common 2022 initial state.
            yrs_ann = np.arange(2022, 2100, dtype=int)
            yr_to_idx = {int(y): idx for idx, y in enumerate(yrs_ann)}
            pk_indices = np.array([yr_to_idx[int(y)] for y in pk_yr_h1], dtype=int)
            idx_2099 = yr_to_idx[2099]

            pool_pk_arrays: dict[str, np.ndarray] = {}
            pool_99_arrays: dict[str, np.ndarray] = {}
            for kpool in ("Cveg", "Ccwd", "Csoil", "Chwp"):
                d_pool_23 = (
                    fp[kpool].sel(year=slice(2023, 2099)) - fb[kpool].sel(year=slice(2023, 2099))
                ).sum(["reg_land", "bio_land"]).transpose("config", "year").values  # (500, 77)
                d_pool = np.concatenate([np.zeros((500, 1)), d_pool_23], axis=1)  # (500, 78)
                pool_pk_arrays[kpool] = d_pool[np.arange(500), pk_indices]
                pool_99_arrays[kpool] = d_pool[:, idx_2099]
            pool_pk_arrays["Net_C"] = sum(pool_pk_arrays[k] for k in ("Cveg", "Ccwd", "Csoil", "Chwp"))
            pool_99_arrays["Net_C"] = sum(pool_99_arrays[k] for k in ("Cveg", "Ccwd", "Csoil", "Chwp"))

            for kind_lbl, pdict in [
                ("pool_own_H1_peak_PgC", pool_pk_arrays),
                ("pool_2099_PgC", pool_99_arrays),
            ]:
                for kpool in ("Cveg", "Ccwd", "Csoil", "Chwp", "Net_C"):
                    rows_p1_det.append({"scenario": sc, "kind": kind_lbl, "key": kpool, **qstats(pdict[kpool])})

            # 3) Per-member P1 table (redistribution_members.csv) with real Q columns
            q_req = lws["secondary_wood_requested_PgC"].sum(["year", "reg_land"]).transpose("config").values
            q_ach_p1 = lws["secondary_wood_delivered_PgC"].sum(["year", "reg_land"]).transpose("config").values
            q_sht_p1 = lws["secondary_wood_unmet_PgC"].sum(["year", "reg_land"]).transpose("config").values
            q_ach_h1 = fb["rf_sec_agb_achieved"].sel(year=slice(2023, 2099)).sum(["year", "reg_land"]).transpose("config").values
            q_sht_h1 = fb["rf_sec_agb_shortfall"].sel(year=slice(2023, 2099)).sum(["year", "reg_land"]).transpose("config").values
            np.testing.assert_allclose(q_req - q_ach_p1, q_sht_p1, rtol=0.0, atol=1e-9)

            ub = (fb["D_Fland"] - fb["D_Eluc"]).sum("reg_land").sel(year=slice(2023, 2099)).transpose("config", "year").values
            up = (fp["D_Fland"] - fp["D_Eluc"]).sum("reg_land").sel(year=slice(2023, 2099)).transpose("config", "year").values
            du = up - ub
            for ci in range(500):
                pre_len = max(0, int(pk_yr_h1[ci]) - 2022)
                dq_ach = float(q_ach_p1[ci] - q_ach_h1[ci])
                rows_p1_mem.append({
                    "scenario": sc,
                    "member_position": ci,
                    "source_config": int(source_configs[ci]),
                    "ordered_source_config": int(source_configs[ci]),
                    "peak_yr_H1_aligned": int(pk_yr_h1[ci]),
                    "peak_yr_P1_aligned": int(mp["peak_yr"][ci]),
                    "dT_peak_K": float(mp["peak"][ci] - mb["peak"][ci]),
                    "dT_2099_K": float(mp["t99"][ci] - mb["t99"][ci]),
                    "dC_prepeak_PgC": float(du[ci, :pre_len].sum()),
                    "dC_tot_PgC": float(du[ci].sum()),
                    "dCveg_peak_PgC": float(pool_pk_arrays["Cveg"][ci]),
                    "dNetC_peak_PgC": float(pool_pk_arrays["Net_C"][ci]),
                    "dCveg_2099_PgC": float(pool_99_arrays["Cveg"][ci]),
                    "dNetC_2099_PgC": float(pool_99_arrays["Net_C"][ci]),
                    "Q_requested_PgC": float(q_req[ci]),
                    "Q_achieved_PgC": float(q_ach_p1[ci]),
                    "Q_shortfall_PgC": float(q_sht_p1[ci]),
                    "baseline_Q_achieved_PgC": float(q_ach_h1[ci]),
                    "baseline_Q_shortfall_PgC": float(q_sht_h1[ci]),
                    "effect_Q_achieved_PgC": dq_ach,
                    "effect_Q_shortfall_PgC": float(q_sht_p1[ci] - q_sht_h1[ci]),
                    "Q_change_pct": 100.0 * dq_ach / float(q_req[ci]),  # relative to the original request
                })

            # 4) Paired cooling timeseries vs H1_baseline (for P1 + protect_under_10/20/30/40)
            tb_val = Tb.transpose("config", "year").values  # (500, 78)
            arms_cool: list[tuple[str, int, xr.DataArray]] = [("P1_under_10", 10, Tp)]
            for cut in (10, 20, 30, 40):
                with xr.open_dataset(
                    base / f"land_supply_limited_young_retention/{sc}/protect_under_{cut}/annual_summary.nc"
                ) as f_ret:
                    check_member_order(source_configs, f_ret)
                    arms_cool.append((f"protect_under_{cut}", cut, align_h1_fast(f_ret).load()))
            for aname, cut, T_arm in arms_cool:
                dt_arm = T_arm.transpose("config", "year").values - tb_val  # (500, 78)
                for yi, yr in enumerate(yrs_22_99):
                    st_c = qstats(dt_arm[:, yi])
                    rows_cool.append({
                        "scenario": sc,
                        "arm": aname,
                        "cutoff_years": cut,
                        "year": int(yr),
                        **st_c,
                    })

    df_p1_det = pd.DataFrame(rows_p1_det)
    df_p1_mem = pd.DataFrame(rows_p1_mem)
    df_cool = pd.DataFrame(rows_cool)

    # Assertions on P1 age & pool closure
    for sc in ("VL", "LN"):
        for kind_chk in ("conversion_clear_area_Mha", "standing_harvest_area_Mha", "total_removed_W_PgC"):
            s_det = df_p1_det[(df_p1_det["scenario"] == sc) & (df_p1_det["kind"] == kind_chk)].set_index("key")["mean"]
            np.testing.assert_allclose(s_det["0_to_5"] + s_det["5_to_10"], s_det["under_10"], rtol=0.0, atol=1e-10)
            np.testing.assert_allclose(
                s_det["10_to_20"] + s_det["20_to_40"] + s_det["40_to_100"] + s_det["100_plus"],
                s_det["ge_10"],
                rtol=0.0,
                atol=1e-10,
            )
            np.testing.assert_allclose(s_det["under_10"] + s_det["ge_10"], s_det["aged_total"], rtol=0.0, atol=1e-10)
        for kind_pool in ("pool_own_H1_peak_PgC", "pool_2099_PgC"):
            sp = df_p1_det[(df_p1_det["scenario"] == sc) & (df_p1_det["kind"] == kind_pool)].set_index("key")["mean"]
            np.testing.assert_allclose(
                sp["Cveg"] + sp["Ccwd"] + sp["Csoil"] + sp["Chwp"], sp["Net_C"], rtol=0.0, atol=1e-10
            )

    # 5) Updated retention_members.csv with cancelled_clearing_Mha & full land-turnover columns
    mr_full = pd.read_csv(base / "land_supply_limited_young_retention/analysis/member_retention_outcomes_all500.csv")
    keep_cols = [
        # Original 18 columns preserved first for 100% backward compatibility
        "cell", "scenario", "cutoff_years", "production", "source_config",
        "policy_T2099_K", "baseline_T2099_K", "policy_state", "baseline_state",
        "effect_window_max_K", "effect_N77_years", "effect_return_year",
        "effect_cumulative_net_uptake_PgC", "effect_Q_achieved_PgC",
        "policy_Q_requested_PgC", "effect_forest_saved_area_2099_Mha",
        "effect_age_resolved_atleast40_area_2099_Mha",
        "policy_nonforest_to_forest_unmet_Mha",
        # Newly supplemented land-turnover, wood, peak/2099, and H0-interaction columns
        "member_position",
        "policy_cancelled_secondary_conversion_to_nonforest_Mha",
        "policy_secondary_conversion_original_proposal_Mha",
        "policy_secondary_conversion_actual_Mha",
        "policy_secondary_conversion_cancelled_Mha",
        "policy_standing_footprint_original_proposal_Mha",
        "policy_standing_footprint_actual_Mha",
        "policy_standing_footprint_cancelled_Mha",
        "policy_nonforest_gross_original_request_Mha",
        "policy_nonforest_gross_actual_Mha",
        "policy_nonforest_gross_unmet_Mha",
        "policy_nonforest_to_forest_original_request_Mha",
        "policy_nonforest_to_forest_actual_Mha",
        "policy_Q_achieved_PgC",
        "policy_Q_shortfall_PgC",
        "baseline_Q_achieved_PgC",
        "baseline_Q_shortfall_PgC",
        "effect_Q_shortfall_PgC",
        "policy_window_max_K",
        "baseline_window_max_K",
        "policy_window_max_year",
        "baseline_window_max_year",
        "effect_T2099_K",
        "effect_B77_Kyr",
        "interaction_effect_window_max_K",
        "interaction_effect_T2099_K",
        "interaction_effect_cumulative_net_uptake_PgC",
    ]
    df_ret = mr_full[keep_cols].copy()
    df_ret["cancelled_clearing_Mha"] = df_ret["policy_cancelled_secondary_conversion_to_nonforest_Mha"]
    df_ret["Q_change_pct"] = 100.0 * df_ret["effect_Q_achieved_PgC"] / df_ret["policy_Q_requested_PgC"]
    assert len(df_ret) == 5000
    np.testing.assert_array_equal(df_ret["source_config"], source_configs[df_ret["member_position"]])

    return df_p1_det, df_p1_mem, df_ret, df_cool


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=None, help="Directory to write CSVs (if not streaming tar)")
    ap.add_argument("--stream-tar", action="store_true", help="Stream CSVs as tar to stdout without touching disk")
    args = ap.parse_args()
    if not args.out_dir and not args.stream_tar:
        ap.error("Specify either --out-dir or --stream-tar")

    t0 = time.time()
    base = pathlib.Path("outputs/age_module")
    manifest = pathlib.Path("data/processed/forest_age/manifest.json")
    source_configs = np.array(json.loads(manifest.read_text())["source_config"], dtype=int)
    if source_configs.shape != (500,) or len(np.unique(source_configs)) != 500:
        raise ValueError(f"Expected 500 distinct original member IDs in {manifest}")

    df_fig1_6b = extract_1_eval_2020_6bands(base)
    df_fig2_pools, df_fig2_clk = extract_2_idealized_pools_and_clocks(base)
    df_ts, df_reg, df_ed3_ec, df_ed4_mem, df_ms, peak_yr_H0_by_sc = extract_4_5_8_climate_and_regional(base, source_configs)
    df_eng, df_clr = extract_3_and_6_detailed_age_5pathways(base, peak_yr_H0_by_sc, source_configs)
    df_p1_det, df_p1_mem, df_ret, df_cool = extract_7_p1_and_retention(base, source_configs)

    tables: dict[str, pd.DataFrame] = {
        "forest_age_2020.csv": df_fig1_6b,
        "stand_carbon_pools.csv": df_fig2_pools,
        "regional_stand_clocks.csv": df_fig2_clk,
        "direct_npp_by_age.csv": df_eng,
        "paired_pathway_timeseries.csv": df_ts,
        "regional_overshoot_carbon.csv": df_reg,
        "wood_load_members.csv": df_ms,
        "clearing_by_age_and_pathway.csv": df_clr,
        "retention_members.csv": df_ret,
        "paired_cooling_timeseries.csv": df_cool,
        "redistribution_carbon_pools.csv": df_p1_det,
        "redistribution_members.csv": df_p1_mem,
        "historical_atmosphere.csv": df_ed3_ec,
        "pathway_members.csv": df_ed4_mem,
    }

    log(f"[6/8] Running global integrity & NaN assertions across {len(tables)} tables ...")
    expected_censored_nan_cols = {
        "regional_stand_clocks.csv": {"payback_age_mean", "payback_age_med", "payback_age_q05", "payback_age_q95"},
        "pathway_members.csv": {"return_yr_H0", "return_yr_H1"},
        "retention_members.csv": {
            "effect_return_year",
            "interaction_effect_window_max_K",
            "interaction_effect_T2099_K",
            "interaction_effect_cumulative_net_uptake_PgC",
        },
    }
    for fname, df in tables.items():
        allowed_nan = expected_censored_nan_cols.get(fname, set())
        for col in df.columns:
            if col in allowed_nan:
                continue
            n_null = int(df[col].isna().sum())
            if n_null > 0:
                raise AssertionError(f"Unexpected NaN in {fname} column {col}: {n_null} nulls")

    # Member-table row count assertions
    assert len(df_ed4_mem) == 2500
    assert len(df_ms) == 4000
    assert len(df_p1_mem) == 1000
    assert len(df_ret) == 5000

    if args.out_dir:
        out_path = pathlib.Path(args.out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        for fname, df in tables.items():
            df.to_csv(out_path / fname, index=False)
        log(f"[7/8] Wrote {len(tables)} CSV files to {out_path}")

    if args.stream_tar:
        log("[7/8] Streaming in-memory tar archive to stdout (zero server disk writes) ...")
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tf:
            for fname, df in tables.items():
                csv_bytes = df.to_csv(index=False).encode("utf-8")
                ti = tarfile.TarInfo(name=fname)
                ti.size = len(csv_bytes)
                ti.mtime = int(time.time())
                tf.addfile(ti, io.BytesIO(csv_bytes))
        sys.stdout.buffer.write(buf.getvalue())
        sys.stdout.buffer.flush()

    log(f"Finished extracting and validating tables in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
