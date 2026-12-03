"""Shared typography, colours, layout and export for the figure set."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, PathPatch
from matplotlib.path import Path as MplPath
from PIL import Image

WIDTH_MM = 180.0
MM_TO_INCH = 1.0 / 25.4
RASTER_DPI = 300
MAIN_TIFF_DPI = 600

# Core neutrals
INK = "#253039"
MUTED = "#52616A"
LIGHT = "#DCE1E4"
REF_GREY = "#AAB3B8"
ZEBRA = "#F5F6F7"

# CMIP7 pathways
PATHWAYS = {
    "H": "#8C6D5A",
    "HL": "#92934E",
    "M": "#667C91",
    "VL": "#146E7C",
    "LN": "#805C8A",
}

# Restrained warm-to-cool demographic spectrum
TERRACOTTA = "#C77F4D"
RUST = "#B76C55"
SAND = "#E2BE83"
SAGE = "#A9C9B1"
TEAL_MID = "#609E9D"
SEA_TEAL = "#3F8886"
DEEP_SLATE = "#355F70"
STONE = "#D6DBDF"

# Climate zones
ZONE_COLS = {
    "Tropical/Subtropical": "#2A7B7B",
    "Temperate": "#C2884E",
    "Boreal": "#667C91",
    "Global": "#253039",
}

# Observational benchmarks
MODEL_BLUE = "#33658A"
GAMI_GREEN = "#47766C"
FRA_CLAY = "#AD7046"

# 1.5 degC overshoot return states
STATE_COLS = {
    "never_above": "#C9D0D4",
    "returned": "#3F8886",
    "not_returned": "#D1AA73",
    "gained": "#146E7C",
    "lost": "#B76C55",
}

# Schematic semantic tones
SCHEM_FOREST = "#316F78"
SCHEM_EARTH = "#A07855"
SCHEM_CLIMATE = "#7D668A"


def make_density_cmap() -> LinearSegmentedColormap:
    cmap = LinearSegmentedColormap.from_list("ensemble_share", ["#E1E7E8", "#658A94", "#153B4C"], N=256)
    cmap.set_bad((1.0, 1.0, 1.0, 0.0))
    return cmap


def make_diverging_cmap() -> LinearSegmentedColormap:
    cmap = LinearSegmentedColormap.from_list("signed_flux", ["#B87B56", "#F8F8F6", "#2E7880"], N=256)
    cmap.set_bad((1.0, 1.0, 1.0, 0.0))
    return cmap


def require_arial_and_apply_style() -> None:
    """Require system Arial font and apply restrained Nature double-column typography."""
    for style, weight in (("normal", "normal"), ("normal", "bold"), ("italic", "normal"), ("italic", "bold")):
        fm.findfont(fm.FontProperties(family="Arial", style=style, weight=weight), fallback_to_default=False)

    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "mathtext.sf": "Arial",
        "mathtext.tt": "Arial",
        "mathtext.cal": "Arial",
        "mathtext.fallback": None,
        "axes.unicode_minus": True,
        "font.size": 7,
        "axes.labelsize": 7,
        "axes.titlesize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "legend.title_fontsize": 7,
        "axes.linewidth": 0.6,
        "axes.labelpad": 3.4,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.major.pad": 2.3,
        "ytick.major.pad": 2.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelcolor": INK,
        "text.color": INK,
        "axes.edgecolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "hatch.linewidth": 0.45,
    })


def new_figure(height_mm: float, width_mm: float = WIDTH_MM) -> mpl.figure.Figure:
    """Create a figure with exact physical millimeter dimensions."""
    return plt.figure(figsize=(width_mm * MM_TO_INCH, height_mm * MM_TO_INCH), dpi=RASTER_DPI)


def ax_mm(fig: mpl.figure.Figure, x: float, top: float, w: float, h: float) -> mpl.axes.Axes:
    """Place an axes using physical millimeter coordinates anchored at top-left."""
    fig_w = fig.get_figwidth() * 25.4
    fig_h = fig.get_figheight() * 25.4
    return fig.add_axes([x / fig_w, 1.0 - (top + h) / fig_h, w / fig_w, h / fig_h])


def text_mm(fig: mpl.figure.Figure, x: float, top: float, value: str, **kwargs) -> mpl.text.Text:
    """Place figure text using physical millimeter coordinates anchored at top-left."""
    fig_w = fig.get_figwidth() * 25.4
    fig_h = fig.get_figheight() * 25.4
    kwargs.setdefault("va", "top")
    return fig.text(x / fig_w, 1.0 - top / fig_h, value, **kwargs)


def panel_hdr(fig: mpl.figure.Figure, x: float, top: float, letter: str, title: str) -> None:
    """Draw a Nature 8-pt bold lowercase panel letter and 7-pt unbolded short heading."""
    text_mm(fig, x, top, letter, fontsize=8.0, fontweight="bold", color=INK)
    if title:
        text_mm(fig, x + 4.4, top + 0.12, title, fontsize=7.0, fontweight="normal", color=INK)


def blend(color: str, amount: float) -> tuple[float, float, float]:
    """Mix a hex color toward white by fraction (1 - amount)."""
    rgb = np.asarray(mpl.colors.to_rgb(color))
    return tuple(1.0 - amount * (1.0 - rgb))


def flow_patch(
    ax: mpl.axes.Axes,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z0: float,
    z1: float,
    color: str,
    alpha: float,
    ctrl_frac: float = 0.36,
) -> None:
    """Draw a smooth cubic Bezier Sankey ribbon connecting [y0, y1] at x0 to [z0, z1] at x1."""
    dx = (x1 - x0) * ctrl_frac
    vertices = [
        (x0, y0), (x0 + dx, y0), (x1 - dx, z0), (x1, z0),
        (x1, z1), (x1 - dx, z1), (x0 + dx, y1), (x0, y1), (x0, y0),
    ]
    codes = (
        [MplPath.MOVETO]
        + [MplPath.CURVE4] * 3
        + [MplPath.LINETO]
        + [MplPath.CURVE4] * 3
        + [MplPath.CLOSEPOLY]
    )
    ax.add_patch(PathPatch(MplPath(vertices, codes), facecolor=color, edgecolor="none", alpha=alpha, zorder=2))


def pastel_box(
    ax: mpl.axes.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str = "",
    fill: str = "#EDF1F2",
    edge: str = "none",
    size: float = 7,
    radius: float = 1.2,
    lw: float = 0.55,
    color: str = INK,
    fontweight: str = "normal",
    alpha: float = 1.0,
    zorder: int = 3,
) -> FancyBboxPatch:
    """Draw a clean Nov-11 borderless or fine-edged rounded pastel card."""
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        facecolor=fill, edgecolor=edge, linewidth=lw, alpha=alpha, zorder=zorder,
    )
    ax.add_patch(patch)
    if text:
        ax.text(
            x + w / 2.0, y + h / 2.0, text, fontsize=size, color=color,
            ha="center", va="center", fontweight=fontweight, linespacing=1.25, zorder=zorder + 1,
        )
    return patch


def route_arrow(
    ax: mpl.axes.Axes,
    points: list[tuple[float, float]],
    color: str = INK,
    width: float = 0.8,
    dashed: bool = False,
    arrow: bool = True,
    mutation_scale: float = 7.0,
    zorder: int = 2,
) -> FancyArrowPatch:
    """Draw a clean orthogonal/polyline path with optional crisp arrowhead."""
    path = MplPath(points, [MplPath.MOVETO] + [MplPath.LINETO] * (len(points) - 1))
    artist = FancyArrowPatch(
        path=path,
        arrowstyle="-|>" if arrow else "-",
        mutation_scale=mutation_scale,
        linewidth=width,
        color=color,
        linestyle=(0, (3, 2)) if dashed else "-",
        zorder=zorder,
    )
    ax.add_patch(artist)
    return artist


def save_pub_bundle(fig: mpl.figure.Figure, out_dir: Path, stem: str) -> list[str]:
    """Audit canvas bounds and export editable vectors and RGB rasters."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    w_px, h_px = fig.bbox.width, fig.bbox.height
    clipped: list[str] = []
    for txt in fig.findobj(mpl.text.Text):
        if not txt.get_visible() or not txt.get_text().strip():
            continue
        bb = txt.get_window_extent(renderer=renderer)
        if bb.x0 < 1.0 or bb.y0 < 1.0 or bb.x1 > w_px - 1.0 or bb.y1 > h_px - 1.0:
            clipped.append(f"{txt.get_text()!r} at ({bb.x0:.1f},{bb.y0:.1f})-({bb.x1:.1f},{bb.y1:.1f}) vs ({w_px:.1f},{h_px:.1f})")

    fig.savefig(out_dir / f"{stem}.svg")
    fig.savefig(out_dir / f"{stem}.pdf")
    fig.savefig(out_dir / f"{stem}.png", dpi=RASTER_DPI)
    tiff_dpi = RASTER_DPI if stem.startswith("ed") else MAIN_TIFF_DPI
    with BytesIO() as buffer:
        fig.savefig(buffer, format="png", dpi=tiff_dpi)
        buffer.seek(0)
        with Image.open(buffer) as bitmap:
            bitmap.convert("RGB").save(
                out_dir / f"{stem}.tiff", dpi=(tiff_dpi, tiff_dpi), compression="tiff_lzw",
            )
    plt.close(fig)
    return clipped
