"""Plot secondary-forest management in OSCAR with age-dependent production.

The shared exporter writes editable .svg and .pdf, .png (dpi=300) and
LZW-compressed RGB .tiff (dpi=600), at the original canvas size.
"""

import argparse
import os
from pathlib import Path

import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.markers import TICKLEFT, TICKRIGHT
from matplotlib.patches import Patch, Rectangle
from matplotlib.patheffects import withStroke
from matplotlib.ticker import FuncFormatter
from matplotlib.transforms import Bbox
import numpy as np
import pandas as pd

mpl.use("Agg")

from plot_fig01_fig02 import PRINT_FONT_SIZES, panel_header, set_multiline_spacing
from figure_style import (  # noqa: E402
    DEEP_SLATE,
    INK,
    LIGHT,
    MUTED,
    PATHWAYS,
    REF_GREY,
    RUST,
    SAND,
    TERRACOTTA,
    ax_mm,
    blend,
    new_figure,
    require_arial_and_apply_style,
    save_pub_bundle,
    text_mm,
)

WORKSPACE = Path(__file__).resolve().parents[1]
SOURCE = Path(os.environ.get("OSCAR_FOREST_SOURCE_DATA", WORKSPACE / "source_data"))
EXPERIMENT = Path(os.environ.get("OSCAR_FOREST_MANAGEMENT_DATA", SOURCE / "management"))
OUTPUT = WORKSPACE / "figures"
WIDTH_MM = 183.0
FIGURE_4 = "fig04_avoided_clearing_tradeoffs"
FIGURE_5 = "fig05_clearing_displacement_collapse"

CUTS = (10, 20, 30, 40)
SCENARIOS = ("VL", "LN")
PATH_MARKERS = {"VL": "o", "LN": "D"}
CUT_MARKERS = {10: "o", 20: "^", 30: "D", 40: "s"}
RULES = {"Cancel": ("Avoided clearing", "-"), "Shift": ("Displaced clearing", (0, (3, 2)))}
KEY = ["scenario", "policy", "cutoff_years"]
QUANTILES = [0.05, 0.5, 0.95]
STATS = ["p05", "median", "p95"]

PEAK = "delta_peak_aligned_K"
UPTAKE = "delta_prepeak_net_uptake_PgC"
HARVEST = "delta_Q_delivered_pct"
CANCELLED = "policy_clearing_to_nonforest_cancelled_Mha"
EXECUTED = "delta_clearing_to_nonforest_executed_Mha"
SHORTFALL = "policy_clearing_to_nonforest_shortfall_Mha"
PEAK_YEAR = "baseline_peak_year"
END_WARMING = "delta_T2099_aligned_K"
CHECK_METRICS = (
    PEAK, UPTAKE, HARVEST, CANCELLED, EXECUTED, SHORTFALL, PEAK_YEAR, END_WARMING,
)

AGE_LABELS = ("0–9 yr", "10–19 yr", "20–39 yr", "≥40 yr")
AGE_COLORS = (TERRACOTTA, SAND, "#8AB8A8", DEEP_SLATE)
CLEARING_AREA = (
    "clearing_under10_Mha", "clearing_10_20_Mha", "clearing_20_40_Mha", "clearing_ge40_Mha",
)
HARVEST_WOOD = (
    "standing_harvest_removed_W_under10_PgC", "standing_harvest_removed_W_10_20_PgC",
    "standing_harvest_removed_W_20_40_PgC", "standing_harvest_removed_W_ge40_PgC",
)
DISPLACEMENT_AGES = (
    ("0_to_5", "5_to_10"), ("10_to_20",), ("20_to_30", "30_to_40"),
    ("40_to_60", "60_to_100", "100_plus"),
)

# Calibrated against the four thresholds' realised harvest changes.
HARVEST_TONES = LinearSegmentedColormap.from_list(
    "harvest_change", [PATHWAYS["H"], TERRACOTTA, SAND, "#F6E5D8"],
)
HARVEST_SCALE = Normalize(vmin=-30, vmax=0)
ZERO_LINE = (0, (3, 2))
COOLING_STYLES = (
    ((0, (1, 1.4)), 1.00, 0.97),
    ((0, (3, 1.7)), 0.94, 0.65),
    ((0, (3.8, 1.4, 1, 1.4)), 1.02, 0.65),
    ("-", 1.34, 1.0),
)
DENSITY_UNIT = r"Mg C ha$^{-1}$"


def configure_style():
    require_arial_and_apply_style()
    mpl.rcParams.update({
        **PRINT_FONT_SIZES,
        "axes.labelpad": 2.1,
        "axes.linewidth": 0.55,
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.major.pad": 1.8,
        "ytick.major.pad": 1.8,
        "mathtext.bfit": "Arial:italic:bold",
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    })


def source_groups():
    """Check formal arm summaries against the paired age-dependent members."""
    members = pd.read_csv(EXPERIMENT / "paired_members.csv.gz")
    summary = pd.read_csv(EXPERIMENT / "summary.csv")
    members = members.loc[members["production"].eq("H1")]
    summary = summary.loc[summary["production"].eq("H1")].set_index([*KEY, "metric"]).sort_index()
    groups = dict(list(members.groupby(KEY)))
    expected = {(path, rule, cut) for path in SCENARIOS for rule in RULES for cut in CUTS}
    if set(groups) != expected:
        raise ValueError("Expected four thresholds per pathway and management rule.")

    member_order = groups[("VL", "Cancel", 10)].sort_values("member_position")
    ids = member_order["source_config"].to_numpy()
    if len(ids) != 500 or len(np.unique(ids)) != 500:
        raise ValueError("Expected 500 distinct joint parameter sets per arm.")
    for key, group in groups.items():
        ordered = group.sort_values("member_position")
        np.testing.assert_array_equal(ordered["member_position"], np.arange(len(ids)))
        np.testing.assert_array_equal(ordered["source_config"], ids)
        formal = summary.loc[key].loc[list(CHECK_METRICS)]
        np.testing.assert_array_equal(formal["n"], len(ids))
        observed = group[list(CHECK_METRICS)].quantile(QUANTILES).T
        np.testing.assert_allclose(observed, formal[STATS], rtol=1e-10, atol=1e-9)
    return summary, groups


def land_evidence(summary):
    """Join the 2099 forest stock difference to cumulative cancellation."""
    ledger = pd.read_csv(SOURCE / "analysis" / "land_ledger_timeseries.csv")
    terminal = ledger.loc[ledger["year"].eq(2099)].set_index(["scenario", "cutoff_years"])
    land = {}
    for path in SCENARIOS:
        for cut in CUTS:
            source = terminal.loc[(path, cut)]
            cancelled = summary.loc[(path, "Cancel", cut, CANCELLED), STATS].to_numpy()
            np.testing.assert_allclose(cancelled[1], source["cum_cancelled_conv_Mha"], atol=1e-9)
            forest = source["saved_forest_Mha"]
            np.testing.assert_allclose(
                source["cum_unmet_plant_Mha"],
                summary.at[(path, "Cancel", cut, "policy_nonforest_to_forest_shortfall_Mha"), "median"],
                atol=1e-9,
            )
            if not 0 <= forest <= cancelled[1]:
                raise ValueError("Net forest gain lies outside the cancelled clearing total.")
            land[path, cut] = forest, cancelled
    return land


def displacement_evidence(groups):
    """Compute additive clearing-only wood and area changes for the <10 yr arm."""
    detail = pd.read_csv(SOURCE / "redistribution_carbon_pools.csv")
    detail = detail.set_index(["scenario", "kind", "key"]).sort_index()
    profiles, ledger = {}, {}
    bins = [age for band in DISPLACEMENT_AGES for age in band]
    for path in SCENARIOS:
        area = detail.loc[(path, "conversion_clear_area_Mha")]
        wood = detail.loc[(path, "conversion_removed_W_PgC")]
        paired = groups[path, "Shift", 10]
        columns = [f"delta_conversion_clear__removed_wood_PgC__{age}" for age in bins + ["primary_unaged"]]
        net = wood.loc["all_forest_total", ["q05", "median", "q95"]].to_numpy(float)
        np.testing.assert_allclose(paired[columns].sum(axis=1).quantile(QUANTILES), net, atol=1e-9)
        np.testing.assert_allclose(area.at["all_forest_total", "mean"], 0, atol=1e-9)

        area_change = np.array([
            area.loc[list(DISPLACEMENT_AGES[0]), "mean"].sum(),
            area.loc[list(DISPLACEMENT_AGES[1] + DISPLACEMENT_AGES[2]), "mean"].sum(),
        ])
        age_wood = np.array([wood.loc[list(band), "mean"].sum() for band in DISPLACEMENT_AGES])
        wood_change = np.array([age_wood[0], age_wood[1:3].sum()])
        np.testing.assert_allclose(age_wood.sum(), wood.at["all_forest_total", "mean"], atol=1e-9)
        if not (area_change[0] < 0 < area_change[1] and wood_change[0] < 0 < wood_change[1]):
            raise ValueError("Expected clearing to shift from <10 yr to 10–39 yr stands.")
        profiles[path] = area_change, wood_change
        ledger[path] = age_wood, net
    return profiles, ledger


def mid_and_errors(values):
    """Return the median and the two percentile distances for error bars."""
    lo, mid, hi = np.asarray(values).T
    return mid, np.array([mid - lo, hi - mid]).reshape(2, -1)


def signed(value, places):
    return f"{value:+.{places}f}".replace("-", "−")


def cutoff_label(cut):
    return f"<{cut} yr"


def placed_legend(fig, x, top, handles, *, spacing=1.0, length=1.45, align="center"):
    """Position a frameless key without adding an axes."""
    w, h = fig.get_size_inches() * 25.4
    return fig.legend(
        handles=handles, loc=f"upper {align}", bbox_to_anchor=(x / w, 1 - top / h),
        ncols=len(handles), frameon=False,
        borderaxespad=0, borderpad=0, handlelength=length, handletextpad=0.55,
        columnspacing=spacing, labelspacing=0.65,
    )


def threshold_formatter(value, _):
    return f"{value:.3f}".rstrip("0").rstrip(".").replace("-", "−")


def categorical_rows(ax):
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=2.5)


def draw_clearing_age(fig):
    panel_header(fig, 4.5, 4.5, "a", "Age mismatch between clearing and wood harvest")
    ax = ax_mm(fig, 15, 18.2, 63.5, 53)
    stats = pd.read_csv(SOURCE / "clearing_by_age_and_pathway.csv")
    stats = stats.set_index(["scenario", "metric"]).sort_index()
    rows = [
        (tuple(PATHWAYS), [0, 1, 2, 3, 4], CLEARING_AREA, "clearing_aged_total_Mha", "Mha", 0),
        (SCENARIOS, [7.2, 8.25], HARVEST_WOOD, "standing_harvest_removed_W_aged_total_PgC", "Pg C", 3),
    ]
    for paths, positions, age_fields, total_field, unit, highlight in rows:
        for path, y in zip(paths, positions):
            values = stats.loc[path, "mean"]
            total = values[total_field]
            by_age = values.loc[list(age_fields)].to_numpy()
            np.testing.assert_allclose(by_age.sum(), total, rtol=0, atol=1e-9)
            if total <= 0 or (by_age < 0).any():
                raise ValueError("Baseline age composition requires non-negative amounts and a positive total.")
            age_share = 100 * by_age / total
            left_edges = np.r_[0, np.cumsum(age_share[:-1])]
            ax.barh(
                y, age_share, left=left_edges, height=0.70, color=AGE_COLORS,
                edgecolor="white", linewidth=0.45,
            )
            if path in SCENARIOS:
                ax.text(
                    left_edges[highlight] + age_share[highlight] / 2, y,
                    f"{age_share[highlight]:.0f}%" if highlight else f"{age_share[highlight]:.1f}%",
                    ha="center", va="center", fontsize=6.8, color="white" if highlight else INK,
                )
            label = f"{total:,.0f}" if unit == "Mha" else f"{total:.1f}"
            ax.text(
                1.032, y, f"{label} {unit}", transform=ax.get_yaxis_transform(),
                ha="left", va="center", fontsize=6.8,
            )

    ax.set(
        xlim=(0, 100), xticks=[0, 25, 50, 75, 100], xticklabels=["0%", "25%", "50%", "75%", "100%"],
        ylim=(9.2, -0.55), yticks=[0, 1, 2, 3, 4, 7.2, 8.25],
        yticklabels=[*PATHWAYS, *SCENARIOS],
    )
    categorical_rows(ax)
    for label in ax.get_yticklabels():
        if label.get_text() in SCENARIOS:
            label.set(color=PATHWAYS[label.get_text()], fontweight="bold")
    ax.axhline(5.76, color=LIGHT, lw=0.55)
    text_mm(fig, 15, 12.4, "Gross clearing area", fontsize=6.9)
    text_mm(fig, 80.5, 12.4, "Total", fontsize=6.6, color=MUTED)
    clearing_means = stats["mean"].unstack().loc[list(SCENARIOS)]
    under_40 = 100 * clearing_means["clearing_under40_Mha"] / clearing_means["clearing_aged_total_Mha"]
    text_mm(
        fig, 75, 12.6, f"{under_40.min():.0f}–{under_40.max():.0f}% at <40 yr (VL, LN)",
        fontsize=6.6, color=MUTED, ha="right",
    )

    tropical = [
        stats.at[(path, "clearing_under40_tropical_pct"), "median"] for path in SCENARIOS
    ]
    text_mm(
        fig, 15, 46.6,
        f"VL and LN   {min(tropical):.0f}–{max(tropical):.0f}% of <40 yr clearing in the tropics and subtropics",
        fontsize=6.6, color=MUTED,
    )
    text_mm(fig, 15, 53.9, "Secondary standing-harvest live wood", fontsize=6.9)
    text_mm(fig, 78.5, 54.1, "≤2.3% at 0–9 yr", fontsize=6.6, color=MUTED, ha="right")
    handles = [Patch(facecolor=color, label=label) for label, color in zip(AGE_LABELS, AGE_COLORS)]
    placed_legend(fig, 46.75, 82.0, handles, spacing=1.13, length=1.25)


def draw_absolute_warming(fig, ax, years):
    medians = pd.read_csv(SOURCE / "retention_temperature.csv").pivot(
        index="year", columns=["scenario", "arm"], values="T_med",
    ).loc[years]
    ax.set(ylim=(1.24, 1.98), yticks=[1.3, 1.5, 1.7, 1.9], ylabel="Global warming (°C)")
    ax.tick_params(axis="x", labelbottom=False)
    ax.axhline(1.5, color=MUTED, lw=0.65, ls=(0, (1.2, 2.2)), zorder=1)

    handles = []
    for arm, label, ls, width in (
        ("H1_baseline", "Baseline", (0, (3.5, 2.0)), 1.0),
        ("protect_under_40", "<40 yr avoided clearing", "-", 1.2),
    ):
        for path in SCENARIOS:
            values = medians[path, arm]
            if not np.isfinite(values).all():
                raise ValueError(f"Missing annual warming for {path}, {arm}.")
            color = PATHWAYS[path]
            ax.plot(years, values, color=color, ls=ls, lw=width, zorder=2)
            end = values.iloc[-1]
            ax.plot(years[-1], end, marker="o", ms=2.7, mew=0.6, mec=color,
                    mfc="white" if arm == "H1_baseline" else color, clip_on=False, zorder=3)
            # Separate the two inner endpoint labels while keeping their markers at the data values.
            dy = -1.8 if (path, arm) == ("VL", "H1_baseline") else 0
            ax.annotate(f"{path}  {end:.3f}", (years[-1], end), xytext=(3.9, dy),
                        textcoords="offset points", va="center", fontsize=6.8, color=color)
        handles.append(Line2D([], [], color=INK, ls=ls, lw=width, marker="o", ms=2.7, mew=0.6,
                              mfc="white" if arm == "H1_baseline" else INK, label=label))
    placed_legend(fig, 109, 10.7, handles, align="left", length=1.9)
    text_mm(fig, 166.15, 10.7, f"{years[-1]}", fontsize=6.8, color=MUTED)


def draw_temperature(fig, summary):
    panel_header(fig, 95, 4.5, "b", "Global warming under avoided clearing")
    years = np.arange(2022, 2100)
    absolute = ax_mm(fig, 109, 17.5, 55.8, 30.5)
    ax = ax_mm(fig, 109, 59.8, 55.8, 31.2)
    ax.sharex(absolute)
    draw_absolute_warming(fig, absolute, years)
    trajectory = pd.read_csv(SOURCE / "analysis" / "paired_cooling_timeseries.csv")
    trajectory = trajectory.set_index(["scenario", "arm", "cutoff_years"]).sort_index()
    ax.set(
        xlim=(years[0], years[-1]), xticks=[2022, 2040, 2060, 2080, 2099],
        ylim=(-0.145, 0.018), yticks=[-0.12, -0.08, -0.04, 0],
        xlabel="Year", ylabel="Warming change (°C)",
    )
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: "0" if value == 0 else f"{value:.2f}".replace("-", "−")))
    ax.axhline(0, color=MUTED, lw=0.52, ls=ZERO_LINE, zorder=2)

    text_mm(fig, 109, 50.1, "Peak warming change from <10 to <40 yr", fontsize=6.8, color=MUTED)
    for x, path in zip((109, 143.0), SCENARIOS):
        color = PATHWAYS[path]
        peak = summary.loc[(path, "Cancel"), "median"]
        peak_year = peak.at[(40, PEAK_YEAR)]
        ax.vlines(peak_year, ax.get_ylim()[0], 0, color=blend(color, 0.50), lw=0.55, ls=ZERO_LINE, zorder=2)
        ax.text(
            peak_year, 0.0090, f"{path} {peak_year:.0f}",
            ha="center", va="center", fontsize=6.5, color=color,
        )
        text_mm(fig, x, 54.5, path, fontsize=6.9, color=color, fontweight="bold")
        text_mm(
            fig, x + 5.0, 54.5,
            f"{signed(peak.at[(10, PEAK)], 3)} → {signed(peak.at[(40, PEAK)], 3)} °C",
            fontsize=6.9, color=color,
        )

        for cut, (ls, width, alpha) in zip(CUTS, COOLING_STYLES):
            trace = trajectory.loc[(path, f"protect_under_{cut}", cut)].set_index("year").loc[years]
            np.testing.assert_allclose(
                trace.loc[2099, ["q05", "median", "q95"]],
                summary.loc[(path, "Cancel", cut, END_WARMING), STATS], atol=1e-9,
            )
            if cut == 40:
                ax.fill_between(years, trace["q05"], trace["q95"], color=color, alpha=0.056, lw=0, zorder=1)
            ax.plot(years, trace["median"], color=color, alpha=alpha, lw=width, ls=ls, zorder=3)

    ax.text(
        2098, -0.020, "5–95% bands\nextend below axis",
        ha="right", va="center", fontsize=6.8, color=MUTED,
    )
    handles = [
        Line2D([], [], color=INK, alpha=alpha, ls=ls, lw=width, label=cutoff_label(cut))
        for cut, (ls, width, alpha) in zip(CUTS, COOLING_STYLES)
    ]
    ax.legend(handles=handles, title="Cutoff", title_fontsize=6.8, alignment="left",
              loc="center left", bbox_to_anchor=(1.025, 0.5), borderpad=0, borderaxespad=0,
              labelspacing=0.85, handlelength=1.7, handletextpad=0.45, frameon=False)


def draw_harvest_tradeoff(fig, summary):
    panel_header(fig, 4.5, 101.5, "c", "Peak cooling versus harvest removal")
    ax = ax_mm(fig, 17.5, 119.5, 69.5, 41.5)
    ax.axhline(0, color=REF_GREY, lw=0.52, ls=ZERO_LINE, zorder=1)
    for path in SCENARIOS:
        color = PATHWAYS[path]
        subset = summary.loc[(path, "Cancel")]
        harvest, harvest_error = mid_and_errors(
            subset.xs(HARVEST, level="metric").loc[list(CUTS), STATS],
        )
        peak = subset.xs(PEAK, level="metric").loc[list(CUTS), "median"].to_numpy()
        uptake = subset.xs(UPTAKE, level="metric").loc[list(CUTS), "median"].to_numpy()
        ax.plot(harvest, peak, color=color, lw=1.13, zorder=3)
        ax.errorbar(harvest, peak, xerr=harvest_error, fmt="none", color=blend(color, 0.65),
                    capsize=1.4, capthick=0.55, elinewidth=0.55, zorder=2)
        for cut, x, y, gain in zip(CUTS, harvest, peak, uptake):
            ax.plot(x, y, marker=CUT_MARKERS[cut], ms=4.6, mfc=color, mec="white", mew=0.5, zorder=4)
            direction = 1 if path == "VL" else -1
            distance = 10.5 if path == "LN" and cut == 10 else 6.0
            label = f"{path} {signed(gain, 1)}" if cut == 10 else signed(gain, 1)
            ax.annotate(
                label, (x, y), xytext=(0, direction * distance), textcoords="offset points",
                ha="center", va="bottom" if direction > 0 else "top", fontsize=6.8, color=color,
            )
    ax.set(
        xlim=(0, -32), xticks=[0, -8, -16, -24, -32],
        ylim=(-0.112, 0.007), yticks=[-0.10, -0.075, -0.05, -0.025, 0],
        xlabel="Change in aboveground live carbon harvested (%)",
        ylabel="Peak warming change (°C)",
    )
    ax.yaxis.set_major_formatter(FuncFormatter(threshold_formatter))
    text_mm(fig, 17.5, 107.5, "Labels show pre-peak net land uptake gain (Pg C)", fontsize=6.8, color=MUTED)
    handles = [
        Line2D([], [], marker=CUT_MARKERS[cut], ms=4.4, color=INK, ls="none", label=cutoff_label(cut))
        for cut in CUTS
    ]
    placed_legend(fig, 17.5, 112.5, handles, align="left", spacing=1.25, length=0.9)


def draw_land_tradeoff(fig, land):
    panel_header(fig, 95, 101.5, "d", "Cancelled clearing and net forest gain")
    ax = ax_mm(fig, 110, 119.5, 67.5, 41.5)
    positions = np.arange(len(CUTS))
    for path, offset in zip(SCENARIOS, (-0.17, 0.17)):
        color = PATHWAYS[path]
        forest, cancelled = zip(*(land[path, cut] for cut in CUTS))
        forest = np.array(forest)
        total, error = mid_and_errors(cancelled)
        x = positions + offset
        ax.bar(x, forest, width=0.285, color=color, zorder=2)
        ax.bar(x, total - forest, bottom=forest, width=0.285, color=blend(color, 0.28), zorder=2)
        ax.errorbar(
            x, total, yerr=error, fmt="none", color=color,
            capsize=1.45, capthick=0.55, elinewidth=0.55, zorder=3,
        )
        ax.annotate(
            f"{total[0]:.0f}", (x[0], total[0] + error[1, 0]), xytext=(0, 3.0),
            textcoords="offset points", ha="center", va="bottom", color=color, fontsize=6.8,
        )
    ax.set(
        xlim=(-0.50, 3.50), xticks=positions, xticklabels=[cutoff_label(cut) for cut in CUTS],
        ylim=(0, 800), yticks=[0, 200, 400, 600, 800], ylabel="Area (Mha)",
    )
    ax.tick_params(axis="x", length=0, pad=2.6)
    text_mm(fig, 108, 107.5, "Total height shows cancelled gross clearing", fontsize=6.8, color=MUTED)
    path_handles = [Patch(facecolor=PATHWAYS[path], label=path) for path in SCENARIOS]
    placed_legend(fig, 177.5, 107.5, path_handles, align="right", spacing=0.95, length=1.0)
    stack_handles = [
        Patch(facecolor=MUTED, label="Net forest gain in 2099"),
        Patch(facecolor=blend(MUTED, 0.28), label="Planting shortfall and other offsets"),
    ]
    placed_legend(fig, 108, 112.5, stack_handles, align="left", spacing=0.95, length=1.18)


def fig04(summary, land):
    fig = new_figure(175, width_mm=WIDTH_MM)
    draw_clearing_age(fig)
    draw_temperature(fig, summary)
    draw_harvest_tradeoff(fig, summary)
    draw_land_tradeoff(fig, land)
    return fig


def add_displacement_inset(ax):
    inset = ax.inset_axes((0.115, 0.08, 0.365, 0.32))
    inset.set(
        xlim=(-5, 38), xticks=[0, 10, 20, 30],
        ylim=(-0.011, 0.014), yticks=[-0.01, 0, 0.01],
    )
    inset.set_title("<10 yr displaced → b, c", loc="left", pad=3.0, fontsize=6.6)
    inset.text(25, 0.0098, "<20 yr", ha="center", va="center", color=MUTED, fontsize=6.5)
    inset.yaxis.set_major_formatter(FuncFormatter(threshold_formatter))
    inset.tick_params(length=2, width=0.45, pad=1.3, labelsize=6.5, color=REF_GREY, labelcolor=MUTED)
    for spine in inset.spines.values():
        spine.set(visible=True, color=REF_GREY, linewidth=0.45)
    inset.axhspan(0, inset.get_ylim()[1], facecolor="#F6E5D8", alpha=0.24, linewidth=0, zorder=0)
    inset.axhline(0, color=MUTED, linestyle=ZERO_LINE, lw=0.48, zorder=1)

    left, right = inset.get_xlim()
    bottom, top = inset.get_ylim()
    left -= 10  # Clear the one-sided caps at 0 Mha on the main axes.
    ax.add_patch(Rectangle(
        (left, bottom), right - left, top - bottom, fill=False,
        edgecolor=REF_GREY, lw=0.45, alpha=0.80, zorder=1.5,
    ))
    return inset


def draw_displacement(fig, summary, groups):
    panel_header(fig, 4.5, 4.5, "a", "Peak warming versus net clearing reduction")
    ax = ax_mm(fig, 15, 19.5, 89, 120.5)
    ax.set(
        xlim=(-32, 790), xticks=[0, 150, 300, 450, 600, 750],
        ylim=(-0.198, 0.020), yticks=[-0.18, -0.15, -0.12, -0.09, -0.06, -0.03, 0],
        xlabel="Net reduction in secondary-forest clearing (Mha)",
        ylabel="Peak warming change (°C)",
    )
    ax.yaxis.set_major_formatter(FuncFormatter(threshold_formatter))
    ax.axhspan(0, ax.get_ylim()[1], facecolor="#F6E5D8", alpha=0.33, linewidth=0, zorder=0)
    ax.axhline(0, color=MUTED, linestyle=ZERO_LINE, lw=0.62, zorder=1)
    ax.text(768, 0.0092, "Peak warming increases", color=RUST, fontsize=6.6, ha="right", va="center")

    inset = add_displacement_inset(ax)
    limited = {}
    for path, inset_offset in zip(SCENARIOS, (-0.8, 0.8)):
        color = PATHWAYS[path]
        for rule, (_, ls) in RULES.items():
            selection = summary.loc[(path, rule)]
            executed = selection.xs(EXECUTED, level="metric").loc[list(CUTS), STATS].to_numpy()
            reduction = -executed[:, ::-1]
            # The no-shortfall arm can differ from its baseline by floating-point roundoff.
            reduction[np.abs(reduction) <= 1e-9] = 0
            x, xerr = mid_and_errors(reduction)
            y, yerr = mid_and_errors(selection.xs(PEAK, level="metric").loc[list(CUTS), STATS])
            harvest = selection.xs(HARVEST, level="metric").loc[list(CUTS), "median"].to_numpy()
            ax.plot(x, y, color=color, ls=ls, lw=1.18, zorder=3)

            for i, cut in enumerate(CUTS):
                at_origin = rule == "Shift" and cut == 10
                if at_origin:
                    arm = groups[path, rule, cut]
                    np.testing.assert_allclose(arm[EXECUTED], 0, rtol=0, atol=1e-9)
                    limits = arm[PEAK].quantile([0.05, 0.95]).to_numpy()
                    if limits[0] <= 0:
                        raise ValueError("Expected both limits of the zero-reduction arm above zero.")
                    # Opposite one-sided caps distinguish intervals at the same x coordinate.
                    cap_marker = TICKLEFT if path == "VL" else TICKRIGHT
                    ax.vlines(x[i], *limits, lw=0.62, color=blend(color, 0.78), zorder=4)
                    ax.plot([x[i], x[i]], limits, ls="none", marker=cap_marker, ms=3.0,
                            mec=color, mew=0.58, zorder=4)
                else:
                    ax.errorbar(
                        x[i], y[i], xerr=xerr[:, i:i + 1], yerr=yerr[:, i:i + 1],
                        fmt="none", color=blend(color, 0.55),
                        elinewidth=0.52, capsize=1.38, capthick=0.52, zorder=2,
                    )

                size = 4.7 if path == "VL" else 4.1
                if rule == "Shift" and cut in (30, 40):
                    shortfall = selection.at[(cut, SHORTFALL), "median"]
                    np.testing.assert_allclose(x[i], shortfall, atol=1e-9)
                    limited[path, cut] = (x[i], y[i])
                fill = HARVEST_TONES(HARVEST_SCALE(harvest[i]))
                ax.plot(
                    x[i], y[i], marker=PATH_MARKERS[path], ms=size,
                    mfc=fill, mec=color, mew=0.77,
                    zorder=6 if at_origin else 5,
                )
                if rule == "Shift" and cut in (10, 20):
                    inset_x = x[i] + inset_offset if at_origin else x[i]
                    inset.errorbar(
                        inset_x, y[i], yerr=yerr[:, i:i + 1], fmt=PATH_MARKERS[path],
                        ms=0.72 * size, mfc=fill, mec=color, mew=0.65,
                        ecolor=blend(color, 0.80), elinewidth=0.58, capsize=1.1, zorder=3,
                    )

    ax.annotate(
        "Eligible older forest limits\nclearing at <30 and <40 yr",
        limited["LN", 30], xytext=(0, -0.083), ha="left", va="top",
        fontsize=6.8, color=MUTED,
        arrowprops={
            "arrowstyle": "-", "lw": 0.48, "color": REF_GREY, "shrinkA": 4, "shrinkB": 5,
            "relpos": (0.32, 1),
        },
    )

    path_handles = [
        Line2D([], [], color=PATHWAYS[path], marker=PATH_MARKERS[path], ms=4.4, mfc="white",
               lw=1.08, label=path)
        for path in SCENARIOS
    ]
    rule_handles = [Line2D([], [], color=INK, lw=1.02, ls=ls, label=label) for label, ls in RULES.values()]
    placed_legend(fig, 15, 11.8, [*path_handles, *rule_handles], align="left", spacing=1.35, length=1.75)

    text_mm(fig, 15, 154.0, "Secondary-forest harvest removal change (%)", fontsize=6.8)
    harvest_handles = [
        Line2D([], [], ls="none", marker="o", ms=4.7, mfc=HARVEST_TONES(HARVEST_SCALE(value)),
               mec=MUTED, mew=0.5, label=str(value).replace("-", "−"))
        for value in (0, -10, -20, -30)
    ]
    placed_legend(fig, 70, 154.0, harvest_handles, align="left", spacing=0.81, length=0.82)


def draw_area_density(fig, profiles):
    panel_header(fig, 110, 4.5, "b", "Live wood removed per hectare")
    text_mm(fig, 116, 11.8, "VL, <10 yr displaced clearing", fontsize=6.8, color=PATHWAYS["VL"])
    ax = ax_mm(fig, 116, 17.0, 62, 53)
    area, wood = profiles["VL"]
    widths = np.abs(area)
    density = 1000 * wood / area  # (Pg C / Mha) × 1000 = Mg C / ha
    np.testing.assert_allclose(widths * density / 1000, np.abs(wood), atol=1e-12)
    ax.bar(
        [area[0], 0], density, width=widths, align="edge",
        color=[PATHWAYS["VL"], blend(RUST, 0.84)], linewidth=0, zorder=2,
    )
    ax.axvline(0, color=REF_GREY, lw=0.55, zorder=3)
    ax.set(
        xlim=(-280, 280), xticks=[-200, -100, 0, 100, 200],
        ylim=(0, 52), yticks=[0, 10, 20, 30, 40],
        xlabel="Shifted clearing area (Mha)", ylabel=f"Additional live wood removed ({DENSITY_UNIT})",
    )
    ax.yaxis.label.set_size(6.9)
    labels = ["<10 yr spared", "10–39 yr cleared"]
    ratio = density[1] / density[0]
    for i, (x, height) in enumerate(zip(area / 2, density)):
        density_label = f"{height:.1f} {DENSITY_UNIT}"
        if i == 1:
            density_label += f" ({ratio:.1f}×)"
        ax.text(
            x, height + 1.65, f"{labels[i]}\n{density_label}",
            ha="center", va="bottom", fontsize=6.7,
        )
        ax.text(
            x, height / 2, f"{signed(area[i], 1)} Mha\n{signed(wood[i], 1)} Pg C",
            ha="center", va="center", fontsize=6.8, color=("white", INK)[i],
        )

    ln_area, ln_wood = profiles["LN"]
    ln_density = 1000 * ln_wood / ln_area
    text_mm(
        fig, 116, 82.0,
        f"LN   {signed(ln_area[0], 0)} / {signed(ln_area[1], 0)} Mha"
        f"  ·  {ln_density[0]:.1f} / {ln_density[1]:.1f} {DENSITY_UNIT}"
        f" ({ln_density[1] / ln_density[0]:.1f}×)",
        color=MUTED, fontsize=6.6,
    )


def draw_wood_ledger(fig, ledger):
    panel_header(fig, 110, 90.0, "c", "Net live-wood removal ledger (<10 yr displaced)")
    ax = ax_mm(fig, 116, 102, 62, 38)
    positions = np.arange(5)
    width = 0.265
    ax.axhline(0, color=REF_GREY, lw=0.55, zorder=1)
    for path, offset in zip(SCENARIOS, (-0.16, 0.16)):
        color = PATHWAYS[path]
        by_age, (lo, median, hi) = ledger[path]
        running = np.r_[0, np.cumsum(by_age)]
        x = positions + offset
        ax.hlines(
            running[1:], x[:-1] + width / 2, x[1:] - width / 2,
            color=blend(color, 0.55), lw=0.55, zorder=2,
        )
        ax.bar(
            x, np.r_[by_age, running[-1]], bottom=np.r_[running[:-1], 0],
            width=width, color=[blend(color, 0.74)] * 4 + [color], zorder=3,
        )
        interval = ax.errorbar(
            x[-1], median, yerr=[[median - lo], [hi - median]],
            fmt="o", ms=2.8, mfc="white", mec=color, mew=0.55, color=color,
            capsize=1.45, capthick=0.58, elinewidth=0.58, zorder=4,
        )
        _, caps, whiskers = interval.lines
        for artist in (*caps, *whiskers):
            artist.set_path_effects([withStroke(linewidth=1.35, foreground="white")])
        ax.annotate(
            signed(median, 1), (x[-1], hi), xytext=(0, 3.0), textcoords="offset points",
            ha="center", va="bottom", color=color, fontsize=6.8,
        )
    ax.set(
        xlim=(-0.52, 4.60), xticks=positions,
        xticklabels=["<10 yr\nspared", "10–19 yr", "20–39 yr", "≥40 yr", "All-age\nnet"],
        ylim=(-4.8, 15.5), yticks=[-4, 0, 4, 8, 12],
        ylabel="Change in live wood removed (Pg C)",
    )
    ax.yaxis.label.set_size(6.9)
    ax.tick_params(axis="x", length=0, pad=2.6, labelsize=6.7)
    handles = [Patch(facecolor=PATHWAYS[path], label=path) for path in SCENARIOS]
    handles.append(
        Line2D([], [], color=INK, mfc="white", lw=0.58, marker="o", ms=2.8, label="Net median (5–95%)"),
    )
    placed_legend(fig, 116, 96.0, handles, align="left", spacing=1.15, length=1.2)


def fig05(summary, groups, profiles, ledger):
    fig = new_figure(163, width_mm=WIDTH_MM)
    draw_displacement(fig, summary, groups)
    draw_area_density(fig, profiles)
    draw_wood_ledger(fig, ledger)
    return fig


def balance_and_check(fig):
    """Centre the artwork vertically and audit text, axes and legends together."""
    def bounds():
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        artists = [*fig.texts, *fig.legends]
        boxes = [(str(artist), artist.get_window_extent(renderer)) for artist in artists if artist.get_visible()]
        boxes.extend(
            (f"Axes {i + 1}", ax.get_tightbbox(renderer))
            for i, ax in enumerate(fig.axes) if ax.get_visible()
        )
        return boxes

    set_multiline_spacing(fig)
    content = Bbox.union([box for _, box in bounds()])
    dy = (fig.bbox.ymax - content.ymax - content.ymin) / (2 * fig.bbox.height)
    for ax in fig.axes:
        ax.set_position(ax.get_position().translated(0, dy))
    for text in fig.texts:
        x, y = text.get_position()
        text.set_position((x, y + dy))
    for legend in fig.legends:
        anchor = legend.get_bbox_to_anchor().transformed(fig.transFigure.inverted())
        legend.set_bbox_to_anchor(anchor.translated(0, dy), transform=fig.transFigure)
    bad = [
        name for name, box in bounds()
        if box.xmin < 1 or box.ymin < 1 or box.xmax > fig.bbox.xmax - 1 or box.ymax > fig.bbox.ymax - 1
    ]
    if bad:
        raise ValueError(f"Clipped figure elements: {bad}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT, help="Figure directory (default: %(default)s).")
    args = parser.parse_args()

    configure_style()
    summary, groups = source_groups()
    land = land_evidence(summary)
    profiles, ledger = displacement_evidence(groups)
    for stem, fig in (
        (FIGURE_4, fig04(summary, land)),
        (FIGURE_5, fig05(summary, groups, profiles, ledger)),
    ):
        balance_and_check(fig)
        clipped = save_pub_bundle(fig, args.out / stem, stem)
        if clipped:
            raise ValueError(f"{stem} has clipped text: {clipped}")
        print(f"{stem}: clipped == {clipped}")


if __name__ == "__main__":
    main()

