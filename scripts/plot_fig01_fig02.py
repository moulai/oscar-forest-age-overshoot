"""Render the forest benchmarks and the carbon and warming response to forest age.

The shared exporter writes editable .svg and .pdf, .png at dpi=300, and
LZW-compressed .tiff at dpi=600.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
from matplotlib.transforms import Bbox

from figure_style import (
    DEEP_SLATE,
    FRA_CLAY,
    GAMI_GREEN,
    INK,
    LIGHT,
    MODEL_BLUE,
    MUTED,
    PATHWAYS,
    REF_GREY,
    RUST,
    TEAL_MID,
    ZONE_COLS,
    ax_mm,
    blend,
    new_figure,
    require_arial_and_apply_style,
    save_pub_bundle,
    text_mm,
)

WIDTH_MM = 183.0
WORKSPACE = Path(__file__).resolve().parents[1]
SOURCE = Path(os.environ.get("OSCAR_FOREST_SOURCE_DATA", WORKSPACE / "source_data"))
OUTPUT = WORKSPACE / "figures"
PRINT_FONT_SIZES = {
    "font.size": 6.9,
    "axes.titlesize": 7.6,
    "axes.labelsize": 7.0,
    "xtick.labelsize": 6.9,
    "ytick.labelsize": 6.9,
    "legend.fontsize": 6.8,
}
PLOT_STYLE = {
    **PRINT_FONT_SIZES,
    "font.sans-serif": ["Arial"],
    "axes.labelpad": 2.2,
    "axes.linewidth": 0.55,
    "xtick.major.width": 0.55,
    "ytick.major.width": 0.55,
    "xtick.major.size": 2.4,
    "ytick.major.size": 2.4,
    "xtick.major.pad": 1.8,
    "ytick.major.pad": 1.8,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
}

ZONES = ("Tropical/Subtropical", "Temperate", "Boreal")
ZONE_LABELS = {
    "Global": "Global",
    "Tropical/Subtropical": "Tropical / subtropical",
    "Temperate": "Temperate",
    "Boreal": "Boreal",
}
ZONE_REGIONS = {
    "Global": ("GLOBAL",),
    "Tropical/Subtropical": ("AFRICA", "LATIN_AM", "REST_ASIA", "INDIA+", "ROWO", "MIDDLE_EAST"),
    "Temperate": ("CHINA+", "EUROPE", "NORTH_AM", "PAC_OECD"),
    "Boreal": ("REF_ECON",),
}
OVERSHOOT = ("VL", "LN")
AGE_GROUPS = ("0_to_5", "5_to_10", "10_to_20", "20_to_30", "30_to_40", "40_to_60", "60_to_100", "100_plus")
YEARS = np.arange(2023, 2100)
YEAR_TICKS = (2023, 2040, 2060, 2080, 2099)
REFERENCE_DASH = (0, (2, 2))

OBS_STYLES = {
    "dben": dict(color="#707C83", lw=0.85, ls=(0, (3, 2))),
    "fujian": dict(color=PATHWAYS["LN"], lw=0.95),
    "tang": dict(color="#866A52", lw=0.85, ls=(0, (3, 1.5, 1, 1.5))),
    "inventory": dict(color=FRA_CLAY, lw=0.9, ls=(0, (1, 1.4))),
    "luyssaert": dict(color=GAMI_GREEN, ls="none", marker="s", mfc="white", ms=3.0, mew=0.65),
    "peichl": dict(color=PATHWAYS["LN"], ls="none", marker="^", mfc="white", ms=3.2, mew=0.65),
}


def panel_header(fig: Figure, x: float, top: float, letter: str, title: str, **title_options) -> None:
    """Place the letter and heading on a common baseline at final print size."""
    baseline = top + 2.6
    text_mm(fig, x, baseline, letter, fontsize=8.8, fontweight="bold", va="baseline")
    text_mm(fig, x + 4.9, baseline, title, fontsize=PRINT_FONT_SIZES["axes.titlesize"],
            va="baseline", **title_options)


def set_multiline_spacing(fig: Figure) -> None:
    """Give stacked Arial labels room for descenders and raised unit exponents."""
    for label in fig.findobj(mpl.text.Text):
        if "\n" in label.get_text():
            label.set_linespacing(1.5)


def read_table(name: str) -> pd.DataFrame:
    return pd.read_csv(SOURCE / f"{name}.csv")


def legend_mm(
    fig: Figure, x: float, top: float, handles: list, *,
    loc: str = "upper left", ncols: int | None = None,
) -> None:
    fig.legend(
        handles=handles, ncols=ncols or len(handles), loc=loc,
        bbox_to_anchor=(x / WIDTH_MM, 1 - top / (fig.get_figheight() * 25.4)),
        handlelength=1.6, handletextpad=0.55, columnspacing=1.35,
        borderpad=0, borderaxespad=0, frameon=False,
    )


def grid(ax: Axes, axis: str) -> None:
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color=LIGHT, lw=0.4)


def signed(value: float, digits: int) -> str:
    return f"{value:+.{digits}f}".replace("-", "−")


def forest_age_distribution(fig: Figure) -> None:
    panel_header(fig, 4.2, 5.0, "a", "Global forest age structure (2020)")
    ax = ax_mm(fig, 15.5, 17.5, 72.0, 47.0)
    age_bands = ("0-19", "20-39", "40-59", "60-99", "100-139", ">=140")
    age_labels = ("0–19", "20–39", "40–59", "60–99", "100–139", "≥140")
    rows = read_table("forest_age_2020").query("zone == 'Global'").set_index("age_band")
    x = np.arange(len(age_bands))
    width = 0.34
    handles = []
    for name, prefix, offset, color in (
        ("OSCAR", "model", -0.53, MODEL_BLUE),
        ("GAMI v3.1", "gami", 0.53, GAMI_GREEN),
    ):
        base = f"{prefix}_share_total_forest_pct"
        median, lower, upper = rows.loc[list(age_bands), [
            f"{base}_median", f"{base}_p05", f"{base}_p95",
        ]].to_numpy().T
        ax.bar(x + offset * width, median, width=width, color=color, lw=0, zorder=3)
        ax.errorbar(
            x + offset * width, median, yerr=[median - lower, upper - median],
            fmt="none", color=INK, lw=0.55, capsize=1.35, capthick=0.55, zorder=4,
        )
        handles.append(Patch(facecolor=color, edgecolor="none", label=name))
    ax.set(
        xlim=(-0.55, 5.55), ylim=(0, 62), yticks=[0, 20, 40, 60],
        xticks=x, xticklabels=age_labels, xlabel="Stand age class (yr)",
        ylabel="Forest area share (%)",
    )
    grid(ax, "y")
    legend_mm(fig, 15.5, 11.5, handles)


def living_carbon_benchmark(fig: Figure) -> None:
    panel_header(fig, 92.8, 5.0, "b", "Living forest biomass carbon (2020)")
    ax = ax_mm(fig, 105.0, 17.5, 71.8, 47.0)
    zone_order = ("Global", *ZONES)
    stocks = read_table("eval_2020_zone_carbon").set_index("zone").loc[list(zone_order)]
    coverage = read_table("eval_2020_fra_coverage").query(
        "variable == 'living_carbon_PgC' and year == 2020"
    ).set_index("reg_land")
    positions = np.arange(len(zone_order))
    median, lower, upper = stocks[["model_live_median", "model_live_q05", "model_live_q95"]].to_numpy().T
    bar_color = blend(MODEL_BLUE, 0.78)
    ax.bar(positions - 0.09, median, width=0.45, color=bar_color, lw=0, zorder=3)
    ax.errorbar(
        positions - 0.09, median, yerr=[median - lower, upper - median],
        fmt="none", color=INK, lw=0.55, capsize=1.35, capthick=0.55, zorder=4,
    )
    for x, zone in zip(positions + 0.25, zone_order):
        fra = stocks.loc[zone, "fra_live_carbon_available_PgC"]
        countries = coverage.loc[list(ZONE_REGIONS[zone])]
        np.testing.assert_allclose(fra, countries["available_subtotal"].sum(), rtol=0, atol=1e-8)
        ax.plot(
            x, fra, marker="D", ls="none", ms=3.65, mec=FRA_CLAY,
            mfc="white", mew=0.75, zorder=5,
        )
    ax.set(
        xlim=(-0.55, 3.55), ylim=(0, 420), yticks=[0, 100, 200, 300, 400],
        xticks=positions, xticklabels=("Global", "Tropical/\nsubtropical", "Temperate", "Boreal"),
        ylabel="Living biomass carbon (Pg C)",
    )
    grid(ax, "y")
    legend_mm(fig, 105.0, 11.5, [
        Patch(facecolor=bar_color, edgecolor="none", label="OSCAR"),
        Line2D(
            [], [], marker="D", ls="none", ms=3.65, mec=FRA_CLAY, mew=0.75,
            mfc="white", label="FAO FRA 2025 (reported subtotal)",
        ),
    ])


def relative_to_older_stands(values: pd.Series, old: pd.Series) -> pd.Series:
    reference = values[old].mean()
    if not np.isfinite(reference) or reference <= 0:
        raise ValueError(f"Missing positive older-stand reference for {values.name}")
    return values / reference


def binned_stand_observations(
    rows: pd.DataFrame, ratios: pd.Series, bins: list[int], last_age: int,
) -> pd.DataFrame:
    visible = rows["age_yr"].le(last_age) & ratios.notna()
    ages = rows.loc[visible, "age_yr"]
    values = pd.DataFrame({"age_yr": ages, "ratio": ratios[visible]})
    return values.groupby(pd.cut(ages, bins), observed=True).median()


def fujian_benchmarks(ax: Axes, rows: pd.DataFrame, offset: int, last_age: int) -> None:
    # The 5–30-yr eucalypt rotation has no comparable older-stand reference.
    types = rows.loc[(rows["dataset"] == "li2025_fujian") & (rows["series"] != "Eucalyptus")]
    series = []
    for _, stands in types.groupby("series"):
        stands = stands.sort_values("age_yr")
        age = stands["age_yr"].to_numpy()
        ratio = relative_to_older_stands(stands["npp_tree_mgc_ha_yr"], stands["old_reference"].eq("yes"))
        shown = age <= last_age
        ax.plot(offset + age[shown], ratio[shown], color=blend(OBS_STYLES["fujian"]["color"], 0.43), lw=0.55)
        series.append((age, ratio))
    youngest = max(age.min() for age, _ in series)
    oldest = min(last_age, min(age.max() for age, _ in series))
    shared_age = np.arange(youngest, oldest + 1)
    equal_type_mean = np.mean([np.interp(shared_age, age, ratio) for age, ratio in series], axis=0)
    ax.plot(offset + shared_age, equal_type_mean, **OBS_STYLES["fujian"])


def npp_age_benchmarks(fig: Figure) -> None:
    panel_header(fig, 4.2, 77.5, "c", "Stand net primary productivity")
    ax = ax_mm(fig, 15.5, 91.5, 161.3, 44.5)
    curves = read_table("idealized_zone_and_global_curves").query(
        "experiment == 'L1' and metric == 'g_ratio_vs_off' and group in @ZONES"
    )
    dben = read_table("obs_dben")
    inventories = read_table("obs_inventory_shapes")
    luyssaert = read_table("obs_luyssaert2008")
    sites = read_table("obs_peichl2023")
    tang = read_table("obs_tang2014").set_index("biome")

    last_age = int(curves["relative_year"].max())
    ticks = np.arange(0, last_age + 1, 25)
    offsets = np.arange(len(ZONES)) * (last_age + 20)
    for zone, site, offset in zip(ZONES, ("BCI", "BIA", "FIN"), offsets):
        color = ZONE_COLS[zone]
        ax.hlines(0, offset, offset + last_age, color=INK, lw=0.55, clip_on=False)
        ax.hlines(1, offset, offset + last_age, color=REF_GREY, lw=0.55, ls=REFERENCE_DASH, zorder=0)
        shape = relative_to_older_stands(dben[f"{site}_median"], dben["age_yr"].ge(100))
        shown = dben["age_yr"].le(last_age)
        ax.plot(offset + dben.loc[shown, "age_yr"], shape[shown], **OBS_STYLES["dben"])

        if zone == ZONES[0]:
            fujian_benchmarks(ax, sites, offset, last_age)
        else:
            ages = np.arange(1, last_age + 1, dtype=float)
            k0, k1, k2 = tang.loc[zone.lower(), ["k0", "k1", "k2"]]
            fit = k0 * ages**k1 * np.exp(k2 * ages)
            age_100_npp = k0 * 100**k1 * np.exp(k2 * 100)
            ax.plot(offset + ages, fit / age_100_npp, **OBS_STYLES["tang"])
            forest = luyssaert.loc[luyssaert["biome"] == zone.lower()]
            ratio = relative_to_older_stands(forest["npp_mgc_ha_yr"], forest["age_yr"].ge(100))
            medians = binned_stand_observations(forest, ratio, [0, 15, 30, 50, 75, 100], last_age)
            ax.plot(offset + medians["age_yr"], medians["ratio"], **OBS_STYLES["luyssaert"], zorder=4)

        if zone == "Temperate":
            for _, forest in inventories.groupby("region"):
                forest = forest.sort_values("age_yr")
                ratio = relative_to_older_stands(
                    forest["reference_npp_mgc_ha_yr"], forest["age_yr"].ge(85),
                )
                shown = forest["age_yr"].le(last_age)
                ax.plot(offset + forest.loc[shown, "age_yr"], ratio[shown], **OBS_STYLES["inventory"])
        if zone == "Boreal":
            for _, forest in sites.loc[sites["dataset"] == "peichl2023"].groupby("series"):
                ratio = relative_to_older_stands(
                    forest["npp_total_mgc_ha_yr"], forest["old_reference"].eq("yes"),
                )
                medians = binned_stand_observations(forest, ratio, [0, 20, 40, 65, 100], last_age)
                ax.plot(offset + medians["age_yr"], medians["ratio"], **OBS_STYLES["peichl"], zorder=4)

        curve = curves.loc[curves["group"] == zone].sort_values("relative_year")
        years = offset + curve["relative_year"]
        ax.fill_between(years, curve["q05"], curve["q95"], color=color, alpha=0.12, lw=0, zorder=1)
        ax.plot(years, curve["median"], lw=1.23, color=color, zorder=5)
        peak = curve.loc[curve["median"].idxmax()]
        ax.plot(
            offset + peak["relative_year"], peak["median"],
            marker="o", ms=3.45, mfc=color, mec="white", mew=0.45, zorder=6,
        )
        heading = ax.get_xaxis_transform()
        ax.text(offset, 1.078, ZONE_LABELS[zone], transform=heading, va="bottom", fontsize=7.0, color=color)
        ax.text(
            offset + last_age, 1.078, f'Peak {peak["relative_year"]:.0f} yr',
            transform=heading, va="bottom", ha="right", color=MUTED,
        )

    ax.text(last_age + 10, 1, "g = 1", ha="center", va="center", color=MUTED)
    ax.set(
        xlim=(0, offsets[-1] + last_age), ylim=(0, 1.9),
        xticks=np.concatenate([offset + ticks for offset in offsets]),
        xticklabels=list(map(str, ticks)) * len(ZONES), yticks=[0, 0.5, 1.0, 1.5],
        ylabel="NPP / reference NPP", xlabel="Time since establishment or stand age (yr)",
    )
    ax.spines["bottom"].set_visible(False)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    keys = [Line2D([], [], lw=1.23, color=INK, marker="o", ms=3.1, label="OSCAR")]
    for key, label in (
        ("dben", "D-BEN ensemble"),
        ("fujian", "Fujian inventory (Li 2025)"),
        ("inventory", "US / China inventories"),
        ("tang", "Tang 2014"),
        ("luyssaert", "Luyssaert 2008"),
        ("peichl", "Peichl 2023"),
    ):
        keys.append(Line2D([], [], label=label, **OBS_STYLES[key]))
    legend_mm(fig, WIDTH_MM / 2, 148.5, keys, loc="upper center")


def figure_1() -> Figure:
    fig = new_figure(156.0, width_mm=WIDTH_MM)
    forest_age_distribution(fig)
    living_carbon_benchmark(fig)
    npp_age_benchmarks(fig)
    return fig


def plot_trajectory(ax: Axes, rows: pd.DataFrame, metric: str, color: str, alpha: float) -> None:
    ax.fill_between(
        rows.index, rows[f"{metric}_q05"], rows[f"{metric}_q95"], color=color, lw=0, alpha=alpha, zorder=1,
    )
    ax.plot(rows.index, rows[f"{metric}_median"], color=color, lw=1.2, zorder=3)


def zonal_end_bars(ax: Axes, totals: pd.DataFrame) -> None:
    centers = YEARS[-1] + np.array([3.7, 9.2])
    ax.hlines(0, YEARS[0], centers[-1] + 0.8, color=MUTED, ls=REFERENCE_DASH, lw=0.55, clip_on=False)
    for scenario, center in zip(OVERSHOOT, centers):
        zonal = totals.xs((scenario, "total"), level=("scenario", "period"))["median"]
        positive_base = negative_base = 0.0
        # Independent zonal medians are displayed with their original signs.
        for zone in ZONES:
            value = zonal[zone]
            bottom = positive_base if value >= 0 else negative_base
            ax.bar(center, value, bottom=bottom, width=1.55, color=ZONE_COLS[zone],
                   lw=0, zorder=4, clip_on=False)
            positive_base += max(0, value)
            negative_base += min(0, value)
        share = zonal[ZONES[0]] / zonal["Global"]
        ax.text(center, positive_base + 0.50, f"{share:.0%}", ha="center", va="bottom",
                color=ZONE_COLS[ZONES[0]], fontsize=6.8)
        ax.text(center, -1.08, scenario, ha="center", va="top", color=PATHWAYS[scenario], fontsize=6.8)

    ax.text(centers.mean(), 14.8, "2099", ha="center", va="center", fontsize=6.8, color=MUTED)
    labels = ("Tropical and\nsubtropical", "Temperate", "Boreal")
    handles = [
        Patch(facecolor=ZONE_COLS[zone], edgecolor="none", label=label)
        for zone, label in zip(ZONES, labels)
    ]
    ax.legend(
        handles=handles, loc="upper left", handlelength=1.35, handletextpad=0.5,
        borderaxespad=0.4,
    )


def overshoot_trajectories(
    axes: tuple[Axes, ...], times: pd.DataFrame, totals: pd.DataFrame, peaks: pd.Series,
) -> None:
    warming, carbon, temperature = axes
    for ax in axes:
        ax.patch.set_visible(False)

    # The absolute-warming panel focuses on the median trajectories and the 1.5 °C threshold.
    warming.set(ylim=(1.2, 2.1), yticks=[1.2, 1.5, 1.8, 2.1], ylabel="Global warming (°C)")
    carbon.set(ylim=(-3, 16), yticks=[0, 5, 10, 15], ylabel="Age-dependent − age-invariant (Pg C)")
    temperature.set(ylim=(-0.040, 0.006), yticks=[-0.04, -0.03, -0.02, -0.01, 0],
                    ylabel="Warming difference (°C)")
    temperature.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}".replace("-", "−")))

    threshold = 1.5
    warm_medians = times["T_H1_aligned_median"].unstack("scenario").loc[YEARS, list(OVERSHOOT)]
    warm_envelope = warm_medians.max(axis=1)
    warming.fill_between(
        YEARS, threshold, warm_envelope, where=warm_envelope.gt(threshold), interpolate=True,
        color="#F6E5D8", alpha=0.35, lw=0, zorder=0,
    )
    warming.axhline(threshold, color=REF_GREY, lw=0.55, ls=REFERENCE_DASH, zorder=2)
    temperature.axhline(0, color=MUTED, lw=0.55, ls=REFERENCE_DASH, zorder=2)

    for scenario in OVERSHOOT:
        rows = times.loc[scenario].loc[YEARS]
        color = PATHWAYS[scenario]
        plot_trajectory(warming, rows, "T_H1_aligned", color, 0.06)
        plot_trajectory(carbon, rows, "dC_cum_emis_PgC", color, 0.10)
        plot_trajectory(temperature, rows, "dT_aligned", color, 0.10)

        year = peaks[scenario]
        height = warm_medians.loc[year, scenario]
        guide = dict(lw=0.60, ls=REFERENCE_DASH, color=color, alpha=0.50, zorder=0.5)
        warming.vlines(year, warming.get_ylim()[0], height, **guide)
        for ax in (carbon, temperature):
            ax.axvline(year, **guide)
        warming.plot(year, height, marker="o", ls="none", ms=4.1,
                     mfc=color, mec="white", mew=0.60, zorder=4)
        offset = -6 if scenario == "VL" else 6
        warming.annotate(
            f"{scenario} peak · {year:g}", (year, height), xytext=(offset, 13.2 if scenario == "VL" else 5.3),
            textcoords="offset points", ha="right" if offset < 0 else "left", va="bottom",
            fontsize=6.8, color=color,
        )
        end_value = rows.loc[YEARS[-1], "dT_aligned_median"]
        temperature.annotate(
            signed(end_value, 3), (YEARS[-1], end_value), xytext=(3.8, 0), textcoords="offset points",
            ha="left", va="center", fontsize=6.8, color=color,
        )
    ln_year = peaks["LN"]
    ln_upper = times.at[("LN", ln_year), "T_H1_aligned_q95"]
    upper_limit = warming.get_ylim()[1]
    warming.annotate(
        "", (ln_year, upper_limit), xytext=(0, -8), textcoords="offset points",
        arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=0.65, shrinkA=0, shrinkB=0),
    )
    warming.annotate(
        f"LN 95th percentile in {ln_year:g} ({ln_upper:.2f} °C)", (ln_year, upper_limit),
        xytext=(3.0, 1.8), textcoords="offset points", va="bottom", fontsize=6.8, color=MUTED,
    )
    zonal_end_bars(carbon, totals)


def vl_prepeak_uptake(fig: Figure) -> None:
    contrasts = read_table("analysis/birth_source_contrasts").query("scenario == 'VL'").set_index("metric")
    text_mm(fig, 15.5, 60.0, "VL pre-peak", fontsize=6.8, fontweight="bold", color=PATHWAYS["VL"])
    for top, metric, label in (
        (60.0, "N0_net_to_p00_PgC", "Post-2022 cohorts"),
        (64.1, "E0_net_to_p00_PgC", "Earlier cohorts + inherited historical state"),
    ):
        value = contrasts.at[metric, "median"]
        text_mm(fig, 47.0, top, f"{signed(value, 2)} Pg C", ha="right", fontsize=6.8, color=PATHWAYS["VL"])
        text_mm(fig, 49.0, top, label, fontsize=6.8)


def annual_forest_establishment(ax: Axes, peaks: pd.Series) -> None:
    # The table takes member medians of global areas from H1 detailed_age_annual.nc.
    # Planting uses true_birth_area_Mha for nonforest_establishment. Clearing uses
    # conversion_clear in the eight aged forest bins of event_source_age_area_Mha.
    # Net change also subtracts conversion of unaged primary forest. Young area
    # sums the two youngest age_area_Mha bins for each member before taking the median.
    planting = read_table("annual_forest_land_use").pivot(
        index="year", columns="scenario", values="gross_planting_Mha_yr",
    ).reindex(index=YEARS, columns=list(OVERSHOOT))
    if not np.isfinite(planting.to_numpy()).all():
        raise ValueError("Missing annual forest establishment values for VL or LN")

    ax.set(ylim=(0, 40), yticks=[0, 10, 20, 30, 40], ylabel=r"Mha yr$^{-1}$")
    for scenario in OVERSHOOT:
        color = PATHWAYS[scenario]
        ax.axvline(peaks[scenario], color=color, ls=REFERENCE_DASH, lw=0.62, alpha=0.65)
        ax.plot(YEARS, planting[scenario], color=color, lw=1.2, label=scenario)
    ax.legend(loc="upper right", ncols=2, handlelength=1.6, handletextpad=0.55, columnspacing=1.35)


def direct_npp_by_age(fig: Figure, vl: Axes, ln: Axes, peaks: pd.Series) -> None:
    ln.sharey(vl)
    vl.set(ylim=(-1.5, 1.6), yticks=[-1.0, 0, 1.0])
    vl.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}".replace("-", "−")))

    matrix = read_table("age_year_direct_npp").pivot(
        index=["scenario", "year"], columns="age_group", values="median",
    )
    total_direct = (
        read_table("analysis/birth_source_timeseries")
        .query("origin == 'total'")
        .set_index(["scenario", "year"])["median"]
        .sort_index()
    )
    groups = (
        ("0–9 yr", AGE_GROUPS[:2], blend(RUST, 0.63)),
        ("10–39 yr", AGE_GROUPS[2:5], blend(TEAL_MID, 0.70)),
        ("≥40 yr", AGE_GROUPS[5:], blend(DEEP_SLATE, 0.69)),
    )
    for ax, scenario in zip((vl, ln), OVERSHOOT):
        bins = matrix.loc[scenario].loc[YEARS, list(AGE_GROUPS)]
        net_direct = total_direct.loc[scenario].loc[YEARS]
        if not np.isfinite(bins.to_numpy()).all() or not np.isfinite(net_direct.to_numpy()).all():
            raise ValueError(f"Missing annual direct NPP values for {scenario}")

        positive_base = negative_base = np.zeros(len(YEARS))
        for _, ages, color in groups:
            values = bins.loc[:, list(ages)].sum(axis=1).to_numpy()
            positive = positive_base + np.maximum(values, 0)
            negative = negative_base + np.minimum(values, 0)
            ax.fill_between(YEARS, positive_base, positive, color=color, lw=0)
            ax.fill_between(YEARS, negative_base, negative, color=color, lw=0)
            positive_base, negative_base = positive, negative

        ax.plot(YEARS, net_direct, lw=1.15, color=INK, zorder=4)
        ax.axhline(0, color=REF_GREY, lw=0.55, ls=REFERENCE_DASH, zorder=3)
        ax.axvline(
            peaks[scenario], color=PATHWAYS[scenario], lw=0.62, ls=REFERENCE_DASH, alpha=0.78, zorder=3,
        )
        ax.set_ylabel(r"Direct NPP difference (Pg C yr$^{-1}$)")

    handles = [Patch(facecolor=color, edgecolor="none", label=label) for label, _, color in groups]
    handles.append(Line2D([], [], lw=1.15, color=INK, label="Net direct NPP"))
    position = ln.get_position()
    legend_center = WIDTH_MM * (position.x0 + position.x1) / 2
    legend_mm(fig, legend_center, 62.0, handles, loc="upper center")


def figure_2() -> Figure:
    fig = new_figure(168.0, width_mm=WIDTH_MM)
    row_tops = (13.4, 69.0, 115.6)
    heading_tops = (7.3, 54.9, 109.5)
    width, height = 68.5, 38.2
    left = tuple(ax_mm(fig, 15.5, top, width, height) for top in row_tops)
    right = tuple(ax_mm(fig, 108.5, top, width, height) for top in row_tops)
    for ax in (*left[1:], *right):
        ax.sharex(left[0])
    left[0].set(xlim=(YEARS[0], YEARS[-1]), xticks=YEAR_TICKS)
    for ax in (*left[:2], *right[:2]):
        ax.tick_params(axis="x", labelbottom=False)
    for ax in (left[-1], right[-1]):
        ax.tick_params(axis="x", pad=3.8)
        ax.set_xlabel("Year")

    for top, (letter, title) in zip(heading_tops, (
        ("a", "Global overshoot warming"),
        ("b", "Cumulative net land uptake difference"),
        ("c", "Paired global temperature response"),
    )):
        panel_header(fig, 4.2, top, letter, title)
    for top, (letter, title) in zip(heading_tops, (
        ("d", "Annual forest establishment"),
        ("e", "Direct NPP by forest age (VL)"),
        ("f", "Direct NPP by forest age (LN)"),
    )):
        panel_header(fig, 97.2, top, letter, title)

    times = read_table("paired_pathway_timeseries").set_index(["scenario", "year"]).sort_index()
    totals = read_table("zonal_carbon_timing").set_index(["scenario", "zone", "period"]).sort_index()
    members = read_table("pathway_members")
    peaks = members.groupby("scenario")["peak_yr_H0_aligned"].median()
    overshoot_trajectories(left, times, totals, peaks)
    vl_prepeak_uptake(fig)
    annual_forest_establishment(right[0], peaks)
    direct_npp_by_age(fig, right[1], right[2], peaks)
    return fig


def content_bounds(fig: Figure) -> Bbox:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = [
        artist.get_window_extent(renderer) for artist in [*fig.texts, *fig.legends]
        if artist.get_visible()
    ]
    boxes.extend(ax.get_tightbbox(renderer) for ax in fig.axes if ax.get_visible())
    return Bbox.union(boxes)


def export(fig: Figure, stem: str, output: Path) -> None:
    """Center the assembled content vertically and check the fixed canvas."""
    set_multiline_spacing(fig)
    bounds = content_bounds(fig)
    shift = (fig.bbox.height - bounds.y0 - bounds.y1) / (2 * fig.bbox.height)
    for ax in fig.axes:
        ax.set_position(ax.get_position().translated(0, shift))
    for label in fig.texts:
        x, y = label.get_position()
        label.set_position((x, y + shift))
    for key in fig.legends:
        anchor = key.get_bbox_to_anchor().transformed(fig.transFigure.inverted())
        key.set_bbox_to_anchor(anchor.translated(0, shift), transform=fig.transFigure)
    bounds = content_bounds(fig)
    if not (1 <= bounds.x0 and bounds.x1 <= fig.bbox.width - 1
            and 1 <= bounds.y0 and bounds.y1 <= fig.bbox.height - 1):
        raise RuntimeError(f"{stem} content falls outside its fixed canvas: {bounds}")
    clipped = save_pub_bundle(fig, output / stem, stem)
    if clipped:
        raise RuntimeError(f"{stem} clipped artists: {clipped}")
    print(f"{stem}  clipped == {clipped}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fig2-only", action="store_true", help="Export only Fig. 2.")
    parser.add_argument("--out", type=Path, default=OUTPUT, help="Figure directory (default: %(default)s).")
    args = parser.parse_args()

    require_arial_and_apply_style()
    mpl.rcParams.update(PLOT_STYLE)
    if not args.fig2_only:
        export(figure_1(), "fig01_model_validation", args.out)
    export(figure_2(), "fig02_overshoot_carbon_warming", args.out)


if __name__ == "__main__":
    main()
