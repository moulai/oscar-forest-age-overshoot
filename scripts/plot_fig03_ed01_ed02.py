"""Render the stand experiment, historical context and regional benchmarks."""

from __future__ import annotations

import argparse
import os
from io import BytesIO
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch, Rectangle
from matplotlib.transforms import Bbox
from PIL import Image
import xarray as xr

from plot_fig01_fig02 import PRINT_FONT_SIZES, panel_header, set_multiline_spacing
from figure_style import (
    DEEP_SLATE, FRA_CLAY, GAMI_GREEN, INK, MODEL_BLUE, REF_GREY, SAGE, SAND,
    SCHEM_CLIMATE, SCHEM_EARTH, SCHEM_FOREST, STONE, ZEBRA, ZONE_COLS,
    ax_mm, blend, new_figure, pastel_box, require_arial_and_apply_style,
    route_arrow, text_mm,
)

WORKSPACE = Path(__file__).resolve().parents[1]
SOURCE = Path(os.environ.get("OSCAR_FOREST_SOURCE_DATA", WORKSPACE / "source_data"))
OUTPUT = WORKSPACE / "figures"
WIDTH_MM = 183.0
GREY = "#707C83"
PEAK_WINDOW = "#EDF1F2"
DASH = (0, (3, 2))
REFERENCE_DASH = (0, (2, 2))
ZONE_LABELS = {
    "Tropical/Subtropical": "Tropical/subtropical",
    "Temperate": "Temperate",
    "Boreal": "Boreal",
}
REGION_LABELS = {
    "AFRICA": "Africa",
    "CHINA+": "China+",
    "EUROPE": "Europe",
    "INDIA+": "India+",
    "LATIN_AM": "Latin America",
    "NORTH_AM": "North America",
    "PAC_OECD": "Pacific OECD",
    "REF_ECON": "Reforming econ.",
    "REST_ASIA": "Rest of Asia",
}


def apply_style() -> None:
    require_arial_and_apply_style()
    mpl.rcParams.update({
        **PRINT_FONT_SIZES,
        "axes.labelpad": 2.3,
        "axes.linewidth": 0.55,
        "xtick.major.pad": 1.8,
        "ytick.major.pad": 1.8,
        "xtick.major.size": 2.45,
        "ytick.major.size": 2.45,
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    })


def legend_mm(fig, x, top, handles, ncol=1, *, loc="upper left", **kwargs):
    return fig.legend(
        handles=handles, loc=loc, ncols=ncol,
        bbox_to_anchor=(x / WIDTH_MM, 1 - top / (fig.get_figheight() * 25.4)),
        borderaxespad=0, borderpad=0, handletextpad=0.5,
        columnspacing=1.1, labelspacing=0.4, **kwargs,
    )


def signed_zero(ax) -> None:
    ax.axhline(0, color=REF_GREY, lw=0.55, ls=REFERENCE_DASH, zorder=1.5)


def category_axis(ax, ylim) -> None:
    ax.set_ylim(*ylim)
    ax.tick_params(axis="y", length=0, pad=2.5)
    ax.spines["left"].set_visible(False)


def interval(ax, lo, hi, center, y, color, marker) -> None:
    ax.hlines(y, lo, hi, color=color, lw=0.72, zorder=3)
    ax.plot(center, y, marker=marker, ms=3.55, mfc=color, mec="white", mew=0.45,
            ls="none", zorder=4)


def figure_bounds(fig):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    items = [
        (artist.get_text(), artist.get_window_extent(renderer))
        for artist in fig.findobj(mpl.text.Text)
        if artist.get_visible() and artist.get_text().strip()
    ]
    items += [
        ("legend", legend.get_window_extent(renderer))
        for legend in fig.legends if legend.get_visible()
    ]
    items += [
        ("axes", ax.get_tightbbox(renderer))
        for ax in fig.axes if ax.get_visible()
    ]
    return [(label, bbox) for label, bbox in items if bbox is not None]


def export(fig, stem: str, output: Path) -> None:
    set_multiline_spacing(fig)
    bounds = Bbox.union([bbox for _, bbox in figure_bounds(fig)])
    shift_y = (fig.bbox.height - bounds.y0 - bounds.y1) / (2 * fig.bbox.height)
    for ax in fig.axes:
        ax.set_position(ax.get_position(original=True).translated(0, shift_y))
    for txt in fig.texts:
        txt.set_y(txt.get_position()[1] + shift_y)
    for legend in fig.legends:
        anchor = legend.get_bbox_to_anchor().transformed(fig.transFigure.inverted())
        legend.set_bbox_to_anchor(anchor.translated(0, shift_y), transform=fig.transFigure)

    clipped = [
        label for label, bbox in figure_bounds(fig)
        if (bbox.x0 < 1 or bbox.y0 < 1
            or bbox.x1 > fig.bbox.width - 1 or bbox.y1 > fig.bbox.height - 1)
    ]
    assert clipped == [], f"{stem} has content outside the canvas: {clipped}"

    out = output / stem
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{stem}.svg")
    fig.savefig(out / f"{stem}.pdf")
    fig.savefig(out / f"{stem}.png", dpi=300)
    with BytesIO() as bitmap:
        fig.savefig(bitmap, format="png", dpi=600)
        bitmap.seek(0)
        with Image.open(bitmap) as image:
            image.convert("RGB").save(
                out / f"{stem}.tiff", dpi=(600, 600), compression="tiff_lzw",
            )
    plt.close(fig)

    print(f"{stem}: clipped == {clipped}")


def regional_clocks() -> pd.DataFrame:
    """Select the nine forested IAMC_R10 regions in latitude order."""
    clocks = pd.read_csv(SOURCE / "regional_stand_clocks.csv").set_index("region")
    return clocks.loc[list(REGION_LABELS)].sort_values("forest_mean_abs_lat")


def idealized_curve(curves, experiment, group, metric):
    rows = curves.loc[
        curves["experiment"].eq(experiment) & curves["group"].eq(group)
        & curves["metric"].eq(metric)
    ].set_index("relative_year").sort_index()
    if not np.array_equal(rows.index.to_numpy(), np.arange(1, 101)):
        raise ValueError(f"Incomplete annual trajectory for {experiment}, {group}, {metric}")
    if not np.isfinite(rows[["median", "q05", "q95"]]).all().all():
        raise ValueError(f"Nonfinite annual trajectory for {experiment}, {group}, {metric}")
    return rows


def first_upcrossing(rows) -> tuple[float, int]:
    """Return the interpolated crossing and its first positive annual output."""
    years = rows.index.to_numpy()
    median = rows["median"].to_numpy()
    crossings = np.flatnonzero((median[:-1] <= 0) & (median[1:] > 0))
    if len(crossings) == 0:
        raise ValueError("Expected a nonpositive-to-positive crossing of the median")
    left = crossings[0]
    offset = -median[left] / (median[left + 1] - median[left])
    crossing = years[left] + offset * (years[left + 1] - years[left])
    return float(crossing), int(years[left + 1])


def uptake_panel(fig, pulse, staggered, peak_times) -> None:
    panel_header(fig, 4, 4, "a", "Uptake lag under pulse and staggered planting")
    legend_mm(fig, 14, 10.7, [
        Line2D([], [], color=ZONE_COLS[zone], lw=1.23, label=label)
        for zone, label in ZONE_LABELS.items()
    ], ncol=3, fontsize=6.8)
    legend_mm(fig, 14, 16.2, [
        Line2D([], [], color=INK, lw=1.23, marker="o", ms=3.7, mec="white", mew=0.45,
               label="Single pulse"),
        Line2D([], [], color=INK, lw=0.95, ls=DASH, marker="s", ms=3.6, mfc="white", mew=0.8,
               label="20-year staggered"),
    ], ncol=2, fontsize=6.8)

    ax = ax_mm(fig, 15, 33, 83, 103.5)
    ax.axvspan(peak_times["VL"], peak_times["LN"], fc=PEAK_WINDOW, lw=0, zorder=0)
    for (pathway, year), side in zip(peak_times.items(), (-1, 1)):
        ax.axvline(year, color=REF_GREY, lw=0.55, ls=REFERENCE_DASH, zorder=2)
        ax.annotate(
            f"{pathway} peak · {year:g} yr", (year, 1), xycoords=ax.get_xaxis_transform(),
            xytext=(2.1 * side, 3.5), textcoords="offset points",
            ha="right" if side < 0 else "left", va="bottom", fontsize=6.8, color=GREY,
        )
    signed_zero(ax)

    for zone, rows in pulse.items():
        hue = ZONE_COLS[zone]
        years = np.r_[0, rows.index]
        ax.fill_between(years, np.r_[0, rows["q05"]], np.r_[0, rows["q95"]],
                        color=hue, alpha=0.067, lw=0, zorder=1)
        ax.plot(years, np.r_[0, rows["median"]], color=hue, lw=1.23, zorder=3)
        ax.plot(years, np.r_[0, staggered[zone]["median"]], color=hue, lw=0.95, ls=DASH, zorder=3)

        start, pulse_year = first_upcrossing(rows)
        finish, staggered_year = first_upcrossing(staggered[zone])
        ax.hlines(0, start, finish, color=hue, lw=0.8, zorder=4)
        ax.plot(start, 0, ls="none", marker="o", ms=3.8, mfc=hue, mec="white", mew=0.48, zorder=5)
        ax.plot(finish, 0, ls="none", marker="s", ms=3.7, mfc="white", mec=hue, mew=0.85, zorder=5)
        ax.annotate(
            str(pulse_year), (start, 0), xytext=(-2.8, 4.3), textcoords="offset points",
            fontsize=6.9, ha="right", va="bottom", zorder=6,
        )
        ax.annotate(
            str(staggered_year), (finish, 0), xytext=(3.4, -4.5), textcoords="offset points",
            fontsize=6.9, ha="left", va="top", zorder=6,
        )
    ax.text(
        0.98, 0.045, "Below zero, cumulative uptake\ntrails the mature reference",
        transform=ax.transAxes, fontsize=6.7, color=GREY, ha="right", va="bottom",
    )
    ax.set(
        xlim=(0, 100), ylim=(-34, 26), xticks=np.arange(0, 101, 20), yticks=np.arange(-30, 21, 10),
        xlabel="Years from first stand establishment",
        ylabel=r"Cumulative uptake difference vs mature reference (Mg C ha$^{-1}$)",
    )


def year_100_summary(ax, pulse) -> None:
    ax.add_patch(Rectangle(
        (0, 1.062), 1, 0.12, transform=ax.transAxes, fc=ZEBRA, ec="none", clip_on=False,
    ))
    ax.text(0.038, 1.155, "At or below parity in year 100", transform=ax.transAxes,
            va="center", fontsize=6.9, color=GREY)
    for x, (zone, label) in zip((0.025, 0.338, 0.704), ZONE_LABELS.items()):
        endpoint = pulse[zone].loc[100]
        share = (endpoint["n"] - endpoint["pos_n"]) / endpoint["n"]
        ax.plot([x, x + 0.029], [1.101, 1.101], transform=ax.transAxes, color=ZONE_COLS[zone],
                lw=1.15, clip_on=False, solid_capstyle="butt")
        ax.text(
            x + 0.042, 1.101, f"{label.split('/')[0]} {share:.1%}", transform=ax.transAxes,
            va="center", fontsize=6.8,
        )


def latitude_panel(fig, clocks, pulse, peak_times) -> None:
    panel_header(fig, 104, 4, "b", "Years to uptake parity")
    ax = ax_mm(fig, 111.5, 33, 67.5, 103.5)
    year_100_summary(ax, pulse)
    ax.axhspan(peak_times["VL"], peak_times["LN"], fc=PEAK_WINDOW, lw=0, zorder=0)
    for pathway, year in peak_times.items():
        ax.axhline(year, color=REF_GREY, lw=0.55, ls=REFERENCE_DASH, zorder=1)
        ax.annotate(
            f"{pathway} peak · {year:g} yr", (0, year), xycoords=ax.get_yaxis_transform(),
            xytext=(4, 2.6 if pathway == "VL" else -2.6), textcoords="offset points",
            ha="left", va="bottom" if pathway == "VL" else "top", fontsize=6.8, color=GREY,
        )

    # Scatter sizes are in points squared. No marker stroke is added to their areas.
    area_scale = 0.055
    for zone, group in clocks.groupby("zone", sort=False):
        hue = ZONE_COLS[zone]
        lat = group["forest_mean_abs_lat"]
        center = group["payback_age_med"]
        ax.vlines(lat, group["payback_age_q05"], group["payback_age_q95"],
                  color=hue, lw=0.72, alpha=0.82, zorder=3)
        ax.scatter(lat, center, s=area_scale * group["model_area_2020_Mha"],
                   color=hue, linewidths=0, zorder=4)
    area_handles = [
        ax.scatter([], [], s=area_scale * size, color=REF_GREY, linewidths=0, label=f"{size}")
        for size in (200, 800)
    ]
    ax.legend(
        handles=area_handles, title="2020 model forest area (Mha)", ncols=2, alignment="left",
        loc="upper left", bbox_to_anchor=(0.04, 0.945), borderaxespad=0, borderpad=0,
        fontsize=6.8, title_fontsize=6.8, handletextpad=0.55, columnspacing=1.1,
    )

    # Offsets separate labels in the close tropical and mid-latitude groups.
    offsets = {
        "AFRICA": (5.6, 5.0, "left", "bottom"),
        "REST_ASIA": (0, -10.2, "center", "top"),
        "LATIN_AM": (7.2, 0, "left", "center"),
        "INDIA+": (-5.8, 0, "right", "center"),
        "CHINA+": (-6.5, 17.0, "right", "center"),
        "PAC_OECD": (6.0, 16.0, "left", "center"),
        "NORTH_AM": (-7.2, 3.0, "right", "center"),
        "EUROPE": (4.3, -5.3, "left", "center"),
        "REF_ECON": (-8.3, 17.0, "right", "center"),
    }
    for name, row in clocks.iterrows():
        dx, dy, ha, va = offsets[name]
        leader = None
        if name in ("CHINA+", "PAC_OECD", "REF_ECON"):
            radius = np.sqrt(area_scale * row["model_area_2020_Mha"]) / 2
            leader = dict(arrowstyle="-", color=REF_GREY, lw=0.5, shrinkA=1.9, shrinkB=radius + 0.6)
        ax.annotate(
            REGION_LABELS[name], (row["forest_mean_abs_lat"], row["payback_age_med"]),
            xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, fontsize=6.7,
            arrowprops=leader, zorder=5,
        )
    ax.set(xlim=(0, 66), ylim=(0, 84), xticks=[0, 16, 32, 48, 64], yticks=[0, 20, 40, 60, 80],
           xlabel="Forest-weighted |latitude| (°)", ylabel="Single-pulse parity time (yr)")


def stand_development(curves, clocks, output: Path) -> None:
    metric = "delta_cumulative_net_uptake_MgC_ha"
    schedules = {}
    for schedule, on, off in (("pulse", "L1", "L2"), ("staggered", "L3", "L4")):
        schedules[schedule] = {}
        for zone in ZONE_LABELS:
            # The source contains memberwise differences against each schedule's own reference.
            reference = idealized_curve(curves, off, zone, metric)
            if not (reference[["q05", "median", "q95"]] == 0).all().all():
                raise ValueError(f"Invalid {schedule} reference for {zone}")
            schedules[schedule][zone] = idealized_curve(curves, on, zone, metric)
    pulse, staggered = schedules["pulse"], schedules["staggered"]

    peaks = pd.read_csv(SOURCE / "pathway_members.csv")
    peak_times = {
        pathway: float(peaks.loc[peaks["scenario"].eq(pathway), "years_to_peak_from_2023_H0"].median())
        for pathway in ("VL", "LN")
    }
    fig = new_figure(152, width_mm=WIDTH_MM)
    uptake_panel(fig, pulse, staggered, peak_times)
    latitude_panel(fig, clocks, pulse, peak_times)
    export(fig, "fig03_stand_developmental_clock", output)


def cohort_architecture(fig) -> None:
    panel_header(fig, 4, 4, "a", "Forest cohort architecture in OSCAR")
    text_mm(fig, 8.9, 8.4, "10 IAMC_R10 regions + residual · 500-member ensemble · annual forest cohorts",
            fontsize=6.8, color=GREY)
    ax = ax_mm(fig, 5, 12.5, 173, 78)
    ax.set(xlim=(0, 173), ylim=(78, 0))
    ax.set_axis_off()
    input_fill = "#EDF1F2"
    forest_fill = "#E4F0ED"
    dead_fill = blend(SCHEM_EARTH, 0.17)
    climate_fill = blend(SCHEM_CLIMATE, 0.17)

    def card(x, y, w, h, label, fill):
        pastel_box(ax, x, y, w, h, label, fill=fill, size=7.0, radius=1.5)

    def flow(points, color=GREY, *, dashed=False, arrow=True):
        route_arrow(ax, points, color=color, width=0.66, dashed=dashed, arrow=arrow,
                    mutation_scale=5.75)

    card(0, 1, 49, 11, "LUH3 land transitions\nand wood harvest", input_fill)
    card(0, 20, 49, 22, "Unaged & aged primary forest\nSecondary forest\nPlantations", forest_fill)
    card(0, 52, 34, 16,
         "New cohorts after\nestablishment, primary\nharvest or natural renewal", forest_fill)
    card(60, 1, 50, 12, "NPP age response\nCanopy establishment and\nnatural wood density", forest_fill)
    card(60, 20, 50, 12, "Cohort NPP and\ntissue allocation", forest_fill)
    card(131, 1, 35, 11, "Atmospheric CO$_2$\nand climate", climate_fill)
    card(131, 20, 35, 12, "Environmental NPP", input_fill)
    card(131, 52, 35, 13, "Net land–atmosphere\ncarbon exchange", climate_fill)
    flow([(24.5, 12), (24.5, 20)])
    flow([(18, 52), (18, 42)], SCHEM_FOREST)
    flow([(49, 26), (54.5, 26), (54.5, 7), (60, 7)], SCHEM_FOREST, dashed=True)
    flow([(85, 13), (85, 20)], SCHEM_FOREST, dashed=True)
    flow([(148.5, 12), (148.5, 20)], SCHEM_CLIMATE, dashed=True)
    flow([(131, 26), (110, 26)], SCHEM_CLIMATE, dashed=True)
    flow([(85, 32), (85, 35)], SCHEM_FOREST, arrow=False)
    flow([(70, 35), (104, 35)], SCHEM_FOREST, arrow=False)
    for x, label in ((70, "Live wood"), (104, "Foliage and\nfine roots")):
        flow([(x, 35), (x, 38)], SCHEM_FOREST)
        ax.add_patch(Circle((x, 47.0), 9.0, fc=forest_fill, ec="none", zorder=3))
        ax.text(x, 47.0, label, ha="center", va="center", fontsize=7.0, zorder=4)

    for x, w, label in ((36, 25, "Harvested\nwood products"),
                        (66, 27, "Coarse\nwoody debris"), (98, 26, "Soil carbon")):
        card(x, 62, w, 10, label, dead_fill)
    flow([(65, 54.45), (65, 58), (48.5, 58), (48.5, 62)], SCHEM_EARTH)
    flow([(75, 54.45), (75, 62)], SCHEM_EARTH)
    flow([(104, 56), (104, 62)], SCHEM_EARTH)
    flow([(93, 67), (98, 67)], SCHEM_EARTH)
    for x in (48.5, 79.5, 111):
        flow([(x, 72), (x, 76)], SCHEM_EARTH, arrow=False)
    flow([(48.5, 76), (148.5, 76), (148.5, 65)], SCHEM_EARTH)
    flow([(110, 29), (118.5, 29), (118.5, 47), (148.5, 47), (148.5, 52)], SCHEM_FOREST)
    flow([(166, 58.5), (172, 58.5), (172, 6.5), (166, 6.5)], SCHEM_CLIMATE)
    ax.text(49, 54, "Harvest", ha="center", va="center", fontsize=6.8, color=GREY)
    ax.text(78, 58.1, "Turnover", ha="left", va="center", fontsize=6.8, color=GREY)
    ax.text(134, 44.1, "NPP uptake", ha="center", va="center", fontsize=6.8, color=GREY)
    ax.text(137, 73.7, "Respiration\nand decay", ha="center", va="bottom",
            fontsize=6.8, color=GREY)


def history_panels(fig) -> None:
    area = pd.read_csv(SOURCE / "historical_forest_area.csv").set_index("year").loc[1850:2022]
    history = pd.read_csv(SOURCE / "historical_atmosphere.csv")
    history = history.loc[history["year"].between(1850, 2022)].sort_values("year")
    endpoint = pd.read_csv(SOURCE / "historical_endpoints.csv")
    end_median = float(endpoint["land_carbon_PgC"].median())
    end_label = f"{end_median:+.2f}".replace("-", "−")

    panel_header(fig, 4, 94.5, "b", "Historical forest area")
    panel_header(fig, 63, 94.5, "c", "Historical land carbon stocks")
    panel_header(fig, 125, 94.5, "d", "Historical global warming")
    ax_area = ax_mm(fig, 13.5, 112, 42, 46.5)
    ax_stock = ax_mm(fig, 75, 112, 42, 46.5)
    ax_temp = ax_mm(fig, 136, 112, 41, 46.5)

    bands = (
        ("over_100", ">100 yr", blend(DEEP_SLATE, 0.76)),
        ("5_to_100", "5–100 yr", SAGE),
        ("0_to_5", "<5 yr", SAND),
        ("primary_unaged", "Unaged primary", STONE),
    )
    ax_area.stackplot(area.index, *[area[column] for column, _, _ in bands],
                      colors=[color for _, _, color in bands], lw=0)
    legend_mm(fig, 13.5, 101, [Patch(fc=color, label=label) for _, label, color in bands],
              ncol=2, handlelength=1.1, fontsize=6.8)
    ax_area.set(ylim=(0, 4.85), yticks=[0, 1, 2, 3, 4], ylabel="Forest area (Gha)")

    modes = (
        ("emissions", SCHEM_FOREST, "-", 1.25, "Emissions-driven"),
        ("concentration", SCHEM_CLIMATE, DASH, 0.94, "Prescribed concentration"),
    )
    text_mm(fig, 126, 100.5, "Age-dependent minus age-invariant NPP",
            ha="center", fontsize=6.9, color=GREY)
    legend_mm(fig, 126, 106, [
        Line2D([], [], color=color, lw=lw, ls=ls, label=label)
        for _, color, ls, lw, label in modes
    ], ncol=2, loc="upper center", fontsize=6.8)
    for ax, stem in ((ax_stock, "dCland_total_PgC"), (ax_temp, "dT_raw_1850_1900_K")):
        signed_zero(ax)
        for mode, color, ls, lw, _ in modes:
            df = history.loc[history["driving_mode"].eq(mode)]
            ax.fill_between(df["year"], df[f"{stem}_q05"], df[f"{stem}_q95"],
                            color=color, alpha=0.095 if mode == "emissions" else 0.07, lw=0, zorder=1)
            ax.plot(df["year"], df[f"{stem}_median"], color=color, ls=ls, lw=lw, zorder=3)
    ax_stock.set(ylim=(-18, 17), yticks=[-10, 0, 10], ylabel="Stock difference (Pg C)")
    ax_stock.plot(2022, end_median, marker="D", ms=3.8, mfc=SCHEM_FOREST, mec="white",
                  mew=0.5, ls="none", zorder=5)
    ax_stock.text(
        0.98, 0.955, f"{end_label} Pg C at end of 2022",
        transform=ax_stock.transAxes, ha="right", va="top", fontsize=6.9,
    )
    ax_temp.set(ylim=(-0.009, 0.016), yticks=[-0.005, 0, 0.005, 0.010, 0.015],
                ylabel="Warming difference (°C)")
    ax_temp.yaxis.set_major_formatter(mpl.ticker.StrMethodFormatter("{x:.3f}"))

    for ax in (ax_area, ax_stock, ax_temp):
        ax.set(xlim=(1850, 2030), xticks=[1850, 1900, 1950, 2022], xlabel="Year")
        ax.tick_params(axis="x", pad=3.8)
        ax.yaxis.label.set_fontsize(6.8)


def architecture_and_history(output: Path) -> None:
    fig = new_figure(168, width_mm=WIDTH_MM)
    cohort_architecture(fig)
    history_panels(fig)
    export(fig, "ed01_architecture_and_history", output)


def forest_area_maps(fig, regional) -> None:
    with xr.open_dataset(SOURCE / "regional_map_geometry.nc") as geometry:
        regions = geometry["region"].values.astype(str)
        field = geometry["dominant_region_index"].values
        lon, lat = geometry["lon"].values, geometry["lat"].values
    if set(regions) != set(regional.index) | {"MIDDLE_EAST"}:
        raise ValueError("Map regions do not match the regional forest data")

    cmap = LinearSegmentedColormap.from_list(
        "forest_area", [blend(GAMI_GREEN, 0.16), blend(GAMI_GREEN, 0.53), "#315B50"],
    )
    norm = Normalize(0, 1.2)
    for x, letter, title, column in (
        (4, "a", "OSCAR forest area in 2020", "model_forest_area_Mha_median"),
        (96, "b", "GAMI v3.1 forest area in 2020", "gami_forest_area_Mha_median"),
    ):
        panel_header(fig, x, 4, letter, title)
        ax = ax_mm(fig, x, 9.7, 82.5, 33.4)
        for index, region in enumerate(regions):
            color = "#EEF0F1"
            if region in regional.index:
                area_gha = regional.loc[region, column] / 1000
                if not (norm.vmin <= area_gha <= norm.vmax):
                    raise ValueError(f"Area outside map scale for {region}: {area_gha}")
                color = cmap(norm(area_gha))
            mask = field == index
            ax.contourf(lon, lat, mask, levels=[0.5, 1.5], colors=[color])
            ax.contour(lon, lat, mask, levels=[0.5], colors="white", linewidths=0.22, zorder=3)
        ax.set(xlim=(-180, 180), ylim=(-59, 85), aspect="equal")
        ax.set_axis_off()

    scale_ax = ax_mm(fig, 62.5, 45.5, 58, 1.65)
    scale = fig.colorbar(
        mpl.cm.ScalarMappable(cmap=cmap, norm=norm), cax=scale_ax, orientation="horizontal",
        ticks=[0.0, 0.3, 0.6, 0.9, 1.2], format="%.1f",
    )
    scale.solids.set_rasterized(False)
    scale.solids.set_edgecolor("face")
    scale.outline.set_linewidth(0.4)
    scale.ax.tick_params(labelsize=6.5, length=1.8, pad=1.6, width=0.45)
    scale.set_label("Regional forest area (Gha)", fontsize=6.8, labelpad=2.1)


def benchmark_panels(fig, regional) -> None:
    panel_header(fig, 4, 57.5, "c", "Forest younger than 20 years")
    panel_header(fig, 96, 57.5, "d", "Living forest carbon")
    ax_young = ax_mm(fig, 32, 68.3, 55, 42.5)
    ax_carbon = ax_mm(fig, 101, 68.3, 76, 42.5)
    ys = np.arange(len(regional))[::-1]
    stems = ("model_young_share_pct", "gami_young_share_pct", "model_live_carbon_PgC")

    def point(ax, row, stem, y, color, marker):
        interval(ax, row[f"{stem}_p05"], row[f"{stem}_p95"], row[f"{stem}_median"],
                 y, color, marker)

    for index, (y, (_, row)) in enumerate(zip(ys, regional.iterrows())):
        if index % 2 == 0:
            for ax in (ax_young, ax_carbon):
                ax.axhspan(y - 0.5, y + 0.5, color=ZEBRA, lw=0, zorder=0)
        y_model, y_benchmark = y + 0.15, y - 0.15
        model_share, gami_share, model_carbon = (row[f"{stem}_median"] for stem in stems)
        fra = row["fra_live_carbon_available_PgC"]
        complete = pd.notna(row["fra_live_carbon_complete_PgC"])

        ax_young.plot([model_share, gami_share], [y_model, y_benchmark],
                      color=REF_GREY, lw=0.57, zorder=2)
        point(ax_young, row, stems[0], y_model, MODEL_BLUE, "o")
        point(ax_young, row, stems[1], y_benchmark, GAMI_GREEN, "s")
        ax_carbon.plot([model_carbon, fra], [y_model, y_benchmark],
                       color=REF_GREY, lw=0.57, zorder=2)
        point(ax_carbon, row, stems[2], y_model, MODEL_BLUE, "o")
        ax_carbon.plot(fra, y_benchmark, ls="none", marker="D", ms=3.65, mec=FRA_CLAY,
                       mfc=FRA_CLAY if complete else "white", mew=0.72, zorder=4)
        if not complete:
            ax_carbon.annotate(
                "", xy=(fra + 7.5, y_benchmark), xytext=(fra + 2.2, y_benchmark),
                arrowprops={"arrowstyle": "->", "lw": 0.65, "color": FRA_CLAY,
                            "shrinkA": 0, "shrinkB": 0, "mutation_scale": 6},
                zorder=3,
            )
    ax_young.set_yticks(ys, labels=[REGION_LABELS[region] for region in regional.index])
    ax_carbon.set_yticks([])
    for ax in (ax_young, ax_carbon):
        category_axis(ax, (-0.5, len(regional) - 0.5))
    ax_young.set(xlim=(-2, 81), xticks=[0, 20, 40, 60, 80], xlabel="Share of forest area (%)")
    ax_carbon.set(xlim=(-3, 164), xticks=[0, 40, 80, 120, 160], xlabel="Living forest carbon (Pg C)")
    model = Line2D([], [], color=MODEL_BLUE, lw=0.75, marker="o", ms=3.6, label="OSCAR")
    legend_mm(fig, 32, 62.8, [
        model, Line2D([], [], color=GAMI_GREEN, lw=0.75, marker="s", ms=3.4, label="GAMI v3.1"),
    ], ncol=2, handlelength=1.25)
    legend_mm(fig, 101, 62.8, [
        model,
        Line2D([], [], color=FRA_CLAY, marker="D", ms=3.6, ls="none", label="FAO FRA 2025"),
        Line2D([], [], color=FRA_CLAY, marker="D", ms=3.6, mfc="white", ls="none", label="Available subtotal →"),
    ], ncol=3, handlelength=1.25)


def production_panel(fig, curves, clocks) -> None:
    panel_header(fig, 4, 121.2, "e", "Regional NPP across stand ages")
    ax = ax_mm(fig, 15.5, 128.3, 113, 32.7)
    ax.axhline(1, color=REF_GREY, lw=0.55, ls=REFERENCE_DASH, zorder=1)
    line_styles = ("-", DASH, "-", (0, (5, 2)))
    strengths = (1.0, 0.96, 0.6, 0.9)
    key_top = 121.5
    for zone in ZONE_LABELS:
        hue = ZONE_COLS[zone]
        handles = []
        members = clocks.loc[clocks["zone"].eq(zone)]
        for i, region in enumerate(members.index):
            ls = line_styles[i]
            rows = idealized_curve(curves, "L1", region, "g_ratio_vs_off")
            line, = ax.plot(rows.index, rows["median"], color=blend(hue, strengths[i]), ls=ls,
                            lw=1.16 if ls == "-" else 0.93, label=REGION_LABELS[region])
            handles.append(line)
        text_mm(fig, 135.5, key_top, ZONE_LABELS[zone], fontsize=7.0)
        legend_mm(fig, 135.5, key_top + 3.7, handles, handlelength=2.1)
        key_top += 6.2 + 3.15 * len(handles)

    ax.text(0.98, 0.085, "Age-dependent / age-invariant NPP",
            transform=ax.transAxes, ha="right", fontsize=6.9, color=GREY)
    ax.set(xlim=(0, 100), ylim=(0, 1.29), xticks=np.arange(0, 101, 20),
           yticks=[0, 0.4, 0.8, 1.2], xlabel="Stand age (yr)", ylabel="NPP ratio")


def regional_validation(curves, clocks, output: Path) -> None:
    data = pd.read_csv(SOURCE / "eval_2020_regional_stats.csv").set_index("region")
    fig = new_figure(170, width_mm=WIDTH_MM)
    # The maps use the full OSCAR mask and show the Middle East in grey.
    forest_area_maps(fig, data.drop(index=["GLOBAL", "MIDDLE_EAST"]))
    benchmark_panels(fig, data.loc[clocks.index])
    production_panel(fig, curves, clocks)
    export(fig, "ed02_regional_validation", output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT, help="Figure directory (default: %(default)s).")
    args = parser.parse_args()

    apply_style()
    curves = pd.read_csv(SOURCE / "idealized_zone_and_global_curves.csv")
    clocks = regional_clocks()
    stand_development(curves, clocks, args.out)
    architecture_and_history(args.out)
    regional_validation(curves, clocks, args.out)


if __name__ == "__main__":
    main()
