"""Draw the five-pathway, wood-load and retention Extended Data figures."""

from __future__ import annotations

import argparse
import os
from io import BytesIO
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import StrMethodFormatter
import numpy as np
import pandas as pd
from PIL import Image

from plot_fig01_fig02 import PRINT_FONT_SIZES, panel_header, set_multiline_spacing
from figure_style import (
    FRA_CLAY,
    INK,
    LIGHT,
    MUTED,
    PATHWAYS,
    REF_GREY,
    STATE_COLS,
    ax_mm,
    blend,
    flow_patch,
    new_figure,
    require_arial_and_apply_style,
    text_mm,
)

WORKSPACE = Path(__file__).resolve().parents[1]
SOURCE = Path(os.environ.get("OSCAR_FOREST_SOURCE_DATA", WORKSPACE / "source_data"))
MANAGEMENT = Path(os.environ.get("OSCAR_FOREST_MANAGEMENT_DATA", SOURCE / "management"))
OUTPUT = WORKSPACE / "figures"
WIDTH_MM = 183.0
PNG_DPI = 300
TIFF_DPI = 600
MEMBERS = 500
PROBABILITIES = (0.05, 0.5, 0.95)
PATHWAY_ORDER = ("H", "HL", "M", "VL", "LN")
OVERSHOOT = ("VL", "LN")
PATH_LINE = {"H": "-", "HL": (0, (3, 2)), "M": (0, (4, 1.5, 1, 1.5)),
             "VL": "-", "LN": (0, (5, 2))}
PATH_MARK = {"VL": "o", "LN": "^"}
WOOD_LOAD = {
    0.0: ("L1_m000", MUTED, (0, (3, 2))),
    0.15: ("L1_m015", PATHWAYS["M"], (0, (4, 1.5, 1, 1.5))),
    0.32: ("L1", PATHWAYS["VL"], "-"),
    0.50: ("L1_m050", FRA_CLAY, (0, (5, 2))),
}
DEFAULT_LOAD = 0.32
CUTOFFS = (10, 20, 30, 40)
THRESHOLD = 1.5
STATES = ("not_returned_by_2099", "returned_by_2099", "no_observed_overshoot")
STATE_COLORS = (STATE_COLS["not_returned"], STATE_COLS["returned"], STATE_COLS["never_above"])


def apply_style() -> None:
    require_arial_and_apply_style()
    mpl.rcParams.update({
        **PRINT_FONT_SIZES,
        "axes.labelpad": 2.2,
        "axes.linewidth": 0.55,
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "xtick.major.size": 2.45,
        "ytick.major.size": 2.45,
        "xtick.major.pad": 1.8,
        "ytick.major.pad": 1.8,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    })


def key(fig, x, top, handles, *, loc="upper center", columnspacing=1.2):
    """Place a shared legend using the same coordinates as the panels."""
    return fig.legend(
        handles=handles, loc=loc, ncol=len(handles),
        bbox_to_anchor=(x / WIDTH_MM, 1 - top / (fig.get_figheight() * 25.4)),
        bbox_transform=fig.transFigure, frameon=False, borderpad=0, borderaxespad=0,
        handlelength=1.7, handletextpad=0.55, columnspacing=columnspacing,
    )


def guide(ax, y=0, *, vertical=False):
    line = ax.axvline if vertical else ax.axhline
    line(y, color=MUTED, lw=0.55, ls=(0, (2, 2)), zorder=1)


def matched_groups(frame, keys, expected_keys, numeric_fields):
    """Keep the same original 500 parameter sets in every plotted condition."""
    groups = {key: group.sort_values("member_position") for key, group in frame.groupby(keys, sort=False)}
    if groups.keys() != set(expected_keys):
        raise ValueError(f"Unexpected ensemble groups for {keys}: {list(groups)}")
    reference = next(iter(groups.values()))["source_config"].to_numpy()
    for group_key, group in groups.items():
        ids = group["source_config"]
        if (
            not np.array_equal(group["member_position"], np.arange(MEMBERS))
            or ids.nunique() != MEMBERS
            or not np.array_equal(ids, reference)
            or not np.isfinite(group[numeric_fields].to_numpy(dtype=float)).all()
        ):
            raise ValueError(f"Incomplete or mismatched parameter sets for {group_key}")
    return groups


def check_summary(row, quantiles, *, bounds=("q05", "q95")):
    expected = row[[bounds[0], "median", bounds[1]]].to_numpy(dtype=float)
    if row["n"] != MEMBERS or not np.allclose(expected, quantiles, rtol=0, atol=1e-9):
        raise ValueError(f"Member quantiles disagree with the summary for {row.name}")


def layout_boxes(fig, renderer):
    boxes = [
        (txt.get_text(), txt.get_window_extent(renderer))
        for txt in fig.texts if txt.get_visible() and txt.get_text().strip()
    ]
    boxes.extend(("legend", legend.get_window_extent(renderer)) for legend in fig.legends if legend.get_visible())
    boxes.extend(("panel", ax.get_tightbbox(renderer)) for ax in fig.axes if ax.get_visible())
    return boxes


def export(fig, stem, output: Path):
    """Balance the fixed canvas, audit text bounds, and write editable vectors and RGB rasters."""
    set_multiline_spacing(fig)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = layout_boxes(fig, renderer)
    top = max(box.y1 for _, box in boxes)
    bottom = min(box.y0 for _, box in boxes)
    shift = (fig.bbox.height - top - bottom) / (2 * fig.bbox.height)
    for ax in fig.axes:
        ax.set_position(ax.get_position(original=True).translated(0, shift))
    for txt in fig.texts:
        txt.set_y(txt.get_position()[1] + shift)
    for legend in fig.legends:
        x, y, w, h = legend.get_bbox_to_anchor().transformed(fig.transFigure.inverted()).bounds
        legend.set_bbox_to_anchor((x, y + shift, w, h), transform=fig.transFigure)

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = layout_boxes(fig, renderer)
    boxes.extend(
        (txt.get_text(), txt.get_window_extent(renderer))
        for txt in fig.findobj(mpl.text.Text) if txt.get_visible() and txt.get_text().strip()
    )
    clipped = [
        label for label, box in boxes
        if box.x0 < 1 or box.y0 < 1 or box.x1 > fig.bbox.width - 1 or box.y1 > fig.bbox.height - 1
    ]
    if clipped != []:
        raise ValueError(f"{stem}: clipped = {clipped}")

    out = output / stem
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{stem}.svg")
    fig.savefig(out / f"{stem}.pdf")
    for suffix, dpi, options in (
        (".png", PNG_DPI, {}),
        (".tiff", TIFF_DPI, {"compression": "tiff_lzw"}),
    ):
        with BytesIO() as buffer:
            fig.savefig(buffer, format="png", dpi=dpi)
            buffer.seek(0)
            with Image.open(buffer) as rendered:
                rendered.convert("RGB").save(out / f"{stem}{suffix}", dpi=(dpi, dpi), **options)
    print(f"{stem}: clipped == {clipped}")
    plt.close(fig)


def ed03(output: Path) -> None:
    """Compare the five emissions-driven pathways and the two temperature scales."""
    time = pd.read_csv(SOURCE / "paired_pathway_timeseries.csv")
    members = pd.read_csv(SOURCE / "pathway_members.csv")
    summary = pd.read_csv(SOURCE / "pathway_summary.csv").set_index(["scenario", "metric"])
    temperature_fields = [
        f"dT_{period}_{scale}" for period in ("peak", "2099") for scale in ("aligned", "raw")
    ]
    groups = matched_groups(
        members, "scenario", PATHWAY_ORDER, [*temperature_fields, "dC_total_emis"],
    )
    fig = new_figure(164, width_mm=WIDTH_MM)
    key(fig, 91.5, 6, [
        Line2D([], [], color=PATHWAYS[path], ls=PATH_LINE[path], lw=1.2, label=path)
        for path in PATHWAY_ORDER
    ], columnspacing=1.85)
    panel_header(fig, 4, 16, "a", "Annual aligned warming difference")
    panel_header(fig, 94, 16, "b", "Cumulative net land uptake")
    panel_header(fig, 4, 98, "c", "Peak and 2099 warming differences")
    ax_temp = ax_mm(fig, 19, 24, 69, 55)
    ax_carbon = ax_mm(fig, 108, 24, 68, 55)
    ax_endpoint = ax_mm(fig, 19, 108, 157, 40)
    key(fig, 176, 98.2, [
        Line2D([], [], color=INK, marker="o", ms=3.6, ls="none", label="Aligned"),
        Line2D([], [], color=INK, marker="D", mfc="white", ms=3.1, ls="none", label="Raw OSCAR"),
    ], loc="upper right")

    for path in PATHWAY_ORDER:
        annual = time.loc[time["scenario"].eq(path)].sort_values("year")
        if not np.array_equal(annual["year"], np.arange(2022, 2100)) or not annual["n"].eq(MEMBERS).all():
            raise ValueError(f"Incomplete annual summaries for {path}")
        for ax, metric, member_field, summary_metric in (
            (ax_temp, "dT_aligned", "dT_2099_aligned", "dT_2099_aligned_K"),
            (ax_carbon, "dC_cum_emis_PgC", "dC_total_emis", "dC_2023_2099_emissions_PgC"),
        ):
            quantiles = annual[[f"{metric}_{stat}" for stat in ("q05", "median", "q95")]].to_numpy()
            if not np.isfinite(quantiles).all():
                raise ValueError(f"Non-finite annual {metric} in {path}")
            expected = np.quantile(groups[path][member_field], PROBABILITIES)
            check_summary(summary.loc[(path, summary_metric)], expected)
            np.testing.assert_allclose(quantiles[-1], expected, rtol=0, atol=1e-9)
            low, median, high = quantiles.T
            ax.fill_between(annual["year"], low, high, color=PATHWAYS[path], alpha=0.062, lw=0, zorder=2)
            ax.plot(annual["year"], median, color=PATHWAYS[path], ls=PATH_LINE[path], lw=1.2, zorder=3)

    years = (2022, 2040, 2060, 2080, 2099)
    for ax in (ax_temp, ax_carbon):
        guide(ax)
        ax.set(xlim=(2020, 2101), xticks=years, xlabel="Year")
    ax_temp.set(ylim=(-0.042, 0.008), yticks=(-0.04, -0.03, -0.02, -0.01, 0),
                ylabel="Age-dependent − age-invariant (°C)")
    ax_carbon.set(ylim=(-3, 16.4), yticks=(-2, 0, 4, 8, 12, 16), ylabel="Age-dependent − age-invariant (Pg C)")
    ax_temp.yaxis.set_major_formatter(StrMethodFormatter("{x:.2f}"))

    centers = (np.arange(5), 6.1 + np.arange(5))
    for period, xs in zip(("peak", "2099"), centers):
        for path, x in zip(PATHWAY_ORDER, xs):
            color = PATHWAYS[path]
            for scale, offset, marker, fill, size in (
                ("aligned", -0.16, "o", color, 3.5),
                ("raw", 0.16, "D", "white", 3.1),
            ):
                field = f"dT_{period}_{scale}"
                low, mid, high = np.quantile(groups[path][field], PROBABILITIES)
                check_summary(summary.loc[(path, f"{field}_K")], (low, mid, high))
                ax_endpoint.errorbar(
                    x + offset, mid, yerr=[[mid - low], [high - mid]],
                    color=color, fmt=marker, ms=size, mfc=fill, mec=color, mew=0.7,
                    elinewidth=0.75, capsize=1.5, capthick=0.65, zorder=3,
                )
    guide(ax_endpoint)
    ax_endpoint.set(
        xlim=(-0.6, 10.7), ylim=(-0.047, 0.021),
        yticks=(-0.04, -0.02, 0, 0.02), ylabel="Age-dependent − age-invariant (°C)",
    )
    ax_endpoint.set_xticks(np.concatenate(centers), labels=PATHWAY_ORDER * 2)
    for label, path in zip(ax_endpoint.get_xticklabels(), PATHWAY_ORDER * 2):
        label.set(color=PATHWAYS[path], fontweight="bold")
    ax_endpoint.yaxis.set_major_formatter(StrMethodFormatter("{x:.2f}"))
    for label, xs in zip(("Peak warming", "2099 warming"), centers):
        ax_endpoint.text(xs.mean(), -0.185, label, transform=ax_endpoint.get_xaxis_transform(),
                         ha="center", va="top", fontsize=7.0)
    export(fig, "ed03_all_five_pathways", output)


def draw_stand_sensitivity(fig, stand):
    panel_header(fig, 4, 5, "a", "Uptake after stand establishment")
    key(fig, 176, 5.2, [
        Line2D([], [], color=color, ls=ls, lw=1.3 if load == DEFAULT_LOAD else 1.0,
               label=("m = 0" if load == 0 else f"{load:.2f}"))
        for load, (_, color, ls) in WOOD_LOAD.items()
    ], loc="upper right")
    ax = ax_mm(fig, 19, 13, 157, 62)
    zoom = ax_mm(fig, 126, 53.8, 41, 16.3)
    text_mm(fig, 126, 50.7, "NPP ratio", fontsize=6.9)
    guide(ax)
    guide(zoom, 1)
    global_stand = stand.loc[stand["group"].eq("Global")].set_index(["experiment", "metric"]).sort_index()
    for load, (experiment, color, ls) in WOOD_LOAD.items():
        uptake = global_stand.loc[(experiment, "delta_cumulative_net_uptake_MgC_ha")].sort_values("relative_year")
        npp = global_stand.loc[(experiment, "g_ratio_vs_off")].sort_values("relative_year")
        for curve in (uptake, npp):
            if (
                not np.array_equal(curve["relative_year"], np.arange(1, 101))
                or not curve["n"].eq(MEMBERS).all()
                or not np.isfinite(curve["median"]).all()
            ):
                raise ValueError(f"Incomplete single-stand curve for m={load}")
        ages = np.r_[0, uptake["relative_year"]]
        median = np.r_[0, uptake["median"]]
        lw = 1.35 if load == DEFAULT_LOAD else 1.0
        ax.plot(ages, median, color=color, ls=ls, lw=lw, zorder=3)
        zoom.plot(npp["relative_year"], npp["median"], color=color, ls=ls, lw=lw, zorder=3)
        first_positive = np.flatnonzero(median > 0)
        if first_positive.size:
            i = first_positive[0]
            crossing = np.interp(0, median[i - 1:i + 1], ages[i - 1:i + 1])
            ax.plot(crossing, 0, "o", mfc=color, mec="white", mew=0.55, ms=3.9, zorder=4)
            dx = -3.5 if load == DEFAULT_LOAD else 3.5
            dy = -3.7 if load == 0.50 else 4.8
            ax.annotate(f"{int(ages[i])} yr", (crossing, 0), xytext=(dx, dy),
                        textcoords="offset points", fontsize=6.9,
                        ha="right" if dx < 0 else "left", va="top" if dy < 0 else "bottom")
        else:
            ax.annotate("No parity by 100 yr", (100, median[-1]), xytext=(-3, -9),
                        textcoords="offset points", fontsize=6.9, ha="right", va="top")
    ax.set(
        xlim=(0, 100), ylim=(-39, 25), xticks=(0, 25, 50, 75, 100), yticks=(-30, -20, -10, 0, 10, 20),
        xlabel="Years since establishment", ylabel=r"Cumulative uptake difference (Mg C ha$^{-1}$)",
    )
    zoom.set(xlim=(0, 100), ylim=(0, 1.34), xticks=(0, 50, 100), yticks=(0, 1))
    zoom.tick_params(labelsize=6.5, pad=1.5, length=1.8)
    zoom.spines[["top", "right"]].set_visible(True)
    for spine in zoom.spines.values():
        spine.set(color=REF_GREY, linewidth=0.55)


def draw_warming_distributions(ax, groups, summary, field):
    guide(ax)
    for path, offset, side, ls in (
        ("VL", -0.019, "low", "-"),
        ("LN", 0.019, "high", (0, (3, 2))),
    ):
        color = PATHWAYS[path]
        positions = np.array(list(WOOD_LOAD)) + offset
        medians = []
        for load, x in zip(WOOD_LOAD, positions):
            data = groups[path, load][field].to_numpy()
            violin = ax.violinplot(
                data, positions=[x], widths=0.069, side=side, showextrema=False, bw_method="scott",
            )
            for body in violin["bodies"]:
                default = load == DEFAULT_LOAD
                body.set(
                    alpha=1, facecolor=blend(color, 0.21 if default else 0.10),
                    edgecolor=blend(color, 0.77 if default else 0.50),
                    linewidth=0.55 if default else 0.4, zorder=2,
                )
            low, mid, high = np.quantile(data, PROBABILITIES)
            check_summary(summary.loc[(path, load, field)], (low, mid, high))
            ax.vlines(x, low, high, color=color, lw=0.65, zorder=3)
            medians.append(mid)
        ax.plot(positions, medians, color=color, marker=PATH_MARK[path], ls=ls, lw=0.95,
                ms=3.6, mec="white", mew=0.55, zorder=4)
    ax.set(xlim=(-0.082, 0.582), ylim=(-0.106, 0.063), yticks=(-0.10, -0.05, 0, 0.05),
           ylabel="Age-dependent − age-invariant (°C)")
    ax.set_xticks(list(WOOD_LOAD), labels=("0", "0.15", "0.32\n(default)", "0.50"))
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.2f}"))


def ed04(output: Path) -> None:
    """Show the stand-scale range and both global warming distributions across wood loads."""
    stand = pd.read_csv(SOURCE / "idealized_zone_and_global_curves.csv")
    members = pd.read_csv(SOURCE / "wood_load_members.csv")
    summary = pd.read_csv(SOURCE / "wood_load_summary.csv").set_index(["scenario", "m", "metric"])
    expected = [(path, load) for path in OVERSHOOT for load in WOOD_LOAD]
    groups = matched_groups(members, ["scenario", "m"], expected, ["dT_peak_K", "dT_2099_K"])
    fig = new_figure(165, width_mm=WIDTH_MM)
    draw_stand_sensitivity(fig, stand)
    panel_header(fig, 4, 91, "b", "Peak warming sensitivity")
    panel_header(fig, 94, 91, "c", "2099 warming sensitivity")
    key(fig, 176, 91.2, [
        Line2D([], [], ls=ls, color=PATHWAYS[path], marker=PATH_MARK[path], lw=0.95, ms=3.4, label=path)
        for path, ls in (("VL", "-"), ("LN", (0, (3, 2))))
    ], loc="upper right")
    draw_warming_distributions(ax_mm(fig, 19, 99, 69, 52), groups, summary, "dT_peak_K")
    draw_warming_distributions(ax_mm(fig, 108, 99, 68, 52), groups, summary, "dT_2099_K")
    text_mm(fig, 91.5, 161, "Wood maintenance load, m", fontsize=7.0, ha="center")
    export(fig, "ed04_m_sensitivity", output)


def management_quantiles(group, group_key, metric, summary_metric, interactions, summary):
    fields = [f"{arm}_effect_{metric}" for arm in ("H0", "H1")]
    interaction = f"interaction_{metric}"
    np.testing.assert_allclose(group[interaction], group[fields[1]] - group[fields[0]], rtol=0, atol=1e-10)
    check_summary(interactions.loc[(*group_key, interaction)],
                  np.quantile(group[interaction], PROBABILITIES), bounds=("p05", "p95"))
    quantiles = np.quantile(group[fields], PROBABILITIES, axis=0).T
    for arm, field, stats in zip(("H0", "H1"), fields, quantiles):
        check_summary(interactions.loc[(*group_key, field)], stats, bounds=("p05", "p95"))
        check_summary(summary.loc[(*group_key, arm, summary_metric)], stats, bounds=("p05", "p95"))
    # Convert signed policy changes to positive cooling and harvest loss.
    return -quantiles[:, ::-1]


def bar_interval(ax, x, stats):
    low, median, high = stats
    ax.errorbar(
        x, median, yerr=[[median - low], [high - median]], fmt="none", color=INK,
        elinewidth=0.58, capsize=1.2, capthick=0.55, zorder=4,
    )


def draw_management_effects(fig, groups, interactions, summary):
    panel_header(fig, 4, 15, "a", "Peak cooling attribution")
    panel_header(fig, 100, 15, "b", "Secondary forest harvest loss")
    key(fig, 91.5, 5.5, [
        Patch(fc=PATHWAYS[path], ec="none", label=path)
        for path in OVERSHOOT
    ], columnspacing=1.85)
    hatch = "////"
    key(fig, 18, 21, [
        Patch(fc=INK, ec="none", label="Age-invariant baseline"),
        Patch(fc=blend(INK, 0.28), ec=blend(INK, 0.73), lw=0, hatch=hatch,
              label="Age-dependent NPP interaction"),
    ], loc="upper left")
    production_styles = ((0.23, "Age-invariant NPP"), (1.0, "Age-dependent NPP"))
    key(fig, 112, 21, [
        Patch(fc=blend(INK, strength), ec=INK, lw=0.5, label=label)
        for strength, label in production_styles
    ], loc="upper left")
    text_mm(fig, 18, 26.2, "Share of members with added cooling", fontsize=6.8, color=MUTED)
    cooling = ax_mm(fig, 18, 32, 71, 44)
    harvest = ax_mm(fig, 112, 32, 64, 44)
    # Keep the percentages clear of the adjacent horizontal gridlines and error caps.
    label_offset_pt = {("LN", 10): 1.5, ("VL", 20): 8.0, ("LN", 20): 0.8, ("LN", 40): 6.8}
    for center, cutoff in enumerate(CUTOFFS):
        for path, path_offset in zip(OVERSHOOT, (-0.224, 0.224)):
            color = PATHWAYS[path]
            group_key = (path, cutoff)
            group = groups[group_key]
            x = center + path_offset
            invariant, dependent = management_quantiles(
                group, group_key, "peak_aligned_K", "delta_peak_aligned_K", interactions, summary,
            )
            baseline = invariant[1]
            # The cap joins the two medians so the stack reaches the median with age-dependent NPP.
            cooling.bar(x, baseline, width=0.36, color=color, lw=0, zorder=3)
            cooling.bar(x, dependent[1] - baseline, bottom=baseline, width=0.36,
                        color=blend(color, 0.28), edgecolor=blend(color, 0.73), lw=0, hatch=hatch, zorder=3)
            bar_interval(cooling, x, dependent)
            extra_cooling = 100 * group["interaction_peak_aligned_K"].lt(0).mean()
            cooling.annotate(
                f"{extra_cooling:.1f}%", (x, dependent[2]),
                xytext=(0, label_offset_pt.get((path, cutoff), 2.2)), textcoords="offset points",
                ha="center", va="bottom", color=color, fontsize=6.8,
            )

            losses = management_quantiles(
                group, group_key, "Q_delivered_pct", "delta_Q_delivered_pct", interactions, summary,
            )
            for offset, (strength, _), stats in zip((-0.091, 0.091), production_styles, losses):
                harvest.bar(x + offset, stats[1], width=0.158, color=blend(color, strength),
                            edgecolor=color, lw=0.5, zorder=3)
                bar_interval(harvest, x + offset, stats)
    for ax in (cooling, harvest):
        ax.set(xlim=(-0.52, 3.52), xlabel="Age cutoff (yr)")
        ax.set_xticks(range(len(CUTOFFS)), labels=[f"<{cutoff}" for cutoff in CUTOFFS])
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=LIGHT, lw=0.4)
    cooling.set(ylim=(0, 0.22), yticks=(0, 0.05, 0.10, 0.15, 0.20), ylabel="Peak cooling (°C)")
    cooling.yaxis.set_major_formatter(StrMethodFormatter("{x:.2f}"))
    harvest.set(ylim=(0, 35), yticks=(0, 10, 20, 30), ylabel="Harvest loss (% of baseline)")


def draw_return_scatter(fig, at_40):
    panel_header(fig, 4, 92, "c", "Paired warming in 2099")
    main = ax_mm(fig, 18, 100, 60, 60)
    zoom = ax_mm(fig, 24, 102.0, 23.5, 23.5)
    text_mm(fig, 24, 98.2, "Near 1.5 °C", fontsize=6.9)
    main_lims = (0.8, 3.9)
    zoom_lims = (1.25, 1.75)
    baseline = "baseline_T2099_K"
    policy = "policy_T2099_K"
    gained = at_40[baseline].gt(THRESHOLD) & at_40[policy].le(THRESHOLD)
    if (
        not at_40[[baseline, policy]].apply(lambda col: col.between(*main_lims)).all().all()
        or not at_40.loc[gained, [baseline, policy]].apply(lambda col: col.between(*zoom_lims)).all().all()
    ):
        raise ValueError("The scatter limits should contain all points and the inset should contain all new crossings")
    for ax, limits, ticks in (
        (main, main_lims, (1, 1.5, 2, 2.5, 3, 3.5)),
        (zoom, zoom_lims, (1.3, 1.5, 1.7)),
    ):
        ax.plot(limits, limits, color=REF_GREY, lw=0.55, ls=(0, (3, 2)), zorder=1)
        guide(ax, THRESHOLD)
        for path in OVERSHOOT:
            ordinary = at_40.loc[at_40["scenario"].eq(path) & ~gained]
            ax.scatter(ordinary[baseline], ordinary[policy], s=8, facecolors="none",
                       edgecolors=PATHWAYS[path], lw=0.33, alpha=0.62, zorder=2)
        for path in OVERSHOOT:
            new = at_40.loc[at_40["scenario"].eq(path) & gained]
            ax.scatter(new[baseline], new[policy], s=9.2, facecolors=PATHWAYS[path],
                       edgecolors="white", lw=0.44, zorder=4)
        ax.set(xlim=limits, ylim=limits, xticks=ticks, yticks=ticks, aspect="equal")
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    main.set(xlabel="Baseline warming (°C)", ylabel="Warming with <40 yr cutoff (°C)")
    main.vlines(THRESHOLD, main_lims[0], 2.25, color=MUTED, lw=0.55, ls=(0, (2, 2)), zorder=1)
    guide(zoom, THRESHOLD, vertical=True)
    main.add_patch(Rectangle((zoom_lims[0], zoom_lims[0]), np.ptp(zoom_lims), np.ptp(zoom_lims),
                             fill=False, ec=REF_GREY, lw=0.55, zorder=3))
    zoom.add_patch(Rectangle((THRESHOLD, zoom_lims[0]), zoom_lims[1] - THRESHOLD, THRESHOLD - zoom_lims[0],
                             facecolor="#E4F0ED", alpha=0.6, lw=0, zorder=0))
    zoom.spines[["top", "right"]].set_visible(True)
    for spine in zoom.spines.values():
        spine.set(color=REF_GREY, linewidth=0.55)
    zoom.tick_params(labelsize=6.5, length=1.8, pad=1.5)
    main.legend(handles=[
        Line2D([], [], marker="o", ls="none", color=INK, mec="white", ms=3.5, label="Newly ≤1.5 °C"),
    ], loc="lower right", borderaxespad=0.55, handlelength=0.8, handletextpad=0.5, fontsize=6.8)


def draw_alluvial(ax, states, positions, path):
    """Use one member ordering at each column to preserve all three-way transitions."""
    codes = {state: i for i, state in enumerate(STATES)}
    tracks = {tuple(codes[state] for state in key): count for key, count in states.value_counts().items()}
    gap = 0.025
    scale = (1 - 2 * gap) / len(states)
    half_width = 0.019
    intervals = []
    for stage, order in enumerate(((0, 1, 2), (1, 0, 2), (2, 1, 0))):
        cursor = 0.0
        segments = {}
        for state, color in enumerate(STATE_COLORS):
            lower = cursor
            for track in sorted(tracks, key=lambda k: tuple(k[i] for i in order)):
                if track[stage] == state:
                    upper = cursor + tracks[track] * scale
                    segments[track] = (cursor, upper)
                    cursor = upper
            ax.add_patch(Rectangle((positions[stage] - half_width, lower), 2 * half_width,
                                   cursor - lower, facecolor=color, edgecolor="none", zorder=4))
            cursor += gap
        intervals.append(segments)

    for stage in range(2):
        for track in tracks:
            origin, destination = track[stage:stage + 2]
            newly_returned = (origin, destination) == (0, 1)
            flow_patch(
                ax, positions[stage] + half_width, positions[stage + 1] - half_width,
                *intervals[stage][track], *intervals[stage + 1][track],
                STATE_COLS["gained"] if newly_returned else STATE_COLORS[destination],
                alpha=0.84 if newly_returned else 0.39, ctrl_frac=0.28,
            )
    ax.text(positions[1], 1.27, path, fontsize=7.0, fontweight="bold", ha="center", va="top")
    for x, column in zip(positions, states):
        share = 100 * states[column].ne(STATES[0]).mean()
        ax.text(x, 1.075, column, ha="center", va="bottom", fontsize=6.8)
        ax.text(x, -0.065, f"{share:.1f}%", ha="center", va="top", fontsize=6.9)


def draw_return_states(fig, retention):
    panel_header(fig, 100, 92, "d", "1.5 °C status in 2099")
    ax = ax_mm(fig, 100, 111, 76, 42)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()
    for path, positions in (("VL", (0.057, 0.212, 0.367)), ("LN", (0.633, 0.788, 0.943))):
        at_20 = retention[path, 20]
        at_40 = retention[path, 40]
        if not np.array_equal(at_20["baseline_state"], at_40["baseline_state"]):
            raise ValueError(f"{path} baseline states disagree across cutoffs")
        states = pd.DataFrame({
            "Baseline": at_40["baseline_state"].to_numpy(),
            "<20 yr": at_20["policy_state"].to_numpy(),
            "<40 yr": at_40["policy_state"].to_numpy(),
        })
        if not states.isin(STATES).all().all():
            raise ValueError(f"Unknown threshold state in {path}")
        draw_alluvial(ax, states, positions, path)
    text_mm(fig, 138, 160, "At or below 1.5 °C in 2099", fontsize=6.9, ha="center")
    key(fig, 138, 165, [
        Patch(fc=color, ec="none", label=label)
        for color, label in zip(STATE_COLORS[::-1], ("Never exceeded", "Returned", "Still above"))
    ], columnspacing=0.95)


def ed05(output: Path) -> None:
    """Compare clearing effects within each production mode and track threshold states."""
    fields = [
        f"{prefix}_{metric}"
        for prefix in ("H0_effect", "H1_effect", "interaction")
        for metric in ("peak_aligned_K", "Q_delivered_pct")
    ]
    group_keys = ["scenario", "cutoff_years"]
    members = pd.read_csv(MANAGEMENT / "cancel_interaction_members.csv.gz",
                          usecols=[*group_keys, "member_position", "source_config", *fields])
    interactions = pd.read_csv(MANAGEMENT / "cancel_interaction_summary.csv").set_index([*group_keys, "metric"])
    summary = pd.read_csv(MANAGEMENT / "summary.csv")
    summary = summary.loc[summary["policy"].eq("Cancel")].set_index([*group_keys, "production", "metric"])
    expected = [(path, cutoff) for path in OVERSHOOT for cutoff in CUTOFFS]
    groups = matched_groups(members, group_keys, expected, fields)
    retention = pd.read_csv(SOURCE / "retention_members.csv")
    retention = matched_groups(
        retention.loc[retention["production"].eq("on") & retention["cutoff_years"].isin([20, 40])],
        group_keys, [(path, cutoff) for path in OVERSHOOT for cutoff in (20, 40)],
        ["baseline_T2099_K", "policy_T2099_K"],
    )
    for group_key, condition in retention.items():
        np.testing.assert_array_equal(condition["source_config"], groups[group_key]["source_config"])
        for arm in ("baseline", "policy"):
            np.testing.assert_array_equal(
                condition[f"{arm}_state"].eq(STATES[0]), condition[f"{arm}_T2099_K"].gt(THRESHOLD),
            )
    fig = new_figure(168, width_mm=WIDTH_MM)
    draw_management_effects(fig, groups, interactions, summary)
    draw_return_scatter(fig, pd.concat([retention[path, 40] for path in OVERSHOOT], ignore_index=True))
    draw_return_states(fig, retention)
    export(fig, "ed05_retention_attribution_and_return", output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ed05-only", action="store_true", help="Export only Extended Data Fig. 5.")
    parser.add_argument("--out", type=Path, default=OUTPUT, help="Figure directory (default: %(default)s).")
    args = parser.parse_args()

    apply_style()
    if not args.ed05_only:
        ed03(args.out)
        ed04(args.out)
    ed05(args.out)


if __name__ == "__main__":
    main()
