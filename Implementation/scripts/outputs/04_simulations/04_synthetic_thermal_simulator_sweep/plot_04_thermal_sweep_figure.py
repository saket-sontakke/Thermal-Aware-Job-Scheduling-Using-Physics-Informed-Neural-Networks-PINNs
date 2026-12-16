#!/usr/bin/env python3
"""Create a compact thermal-outcomes figure for the 04 sweep.

Place this file in the experiment output directory and run:
    python plot_04_thermal_sweep_figure.py

Required files in the same directory:
    03_all_cells.csv
    metadata.json

Output:
    paper_figures/figure_01_thermal_outcomes.pdf
    paper_figures/figure_01_thermal_outcomes.png  (preview)

The figure contains four panels in one double-column figure:
    (a) Peak die temperature, 20% cooling-coefficient scale
    (b) Peak die temperature, 100% cooling-coefficient scale
    (c) Mean per-job temperature, 20% cooling-coefficient scale
    (d) Mean per-job temperature, 100% cooling-coefficient scale

All four panels use the same 50--92 C vertical scale so that thermal
levels can be compared directly across both metrics and cooling conditions.
Both threshold reference lines are drawn in every panel. In the mean-temperature
panels they are reference levels only, not mean-temperature threshold events.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator, FormatStrFormatter

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "paper_figures"
CSV_PATH = BASE_DIR / "03_all_cells.csv"
METADATA_PATH = BASE_DIR / "metadata.json"

# STANDARD preserves FIFO job order and uses lowest-index first-fit placement.
POLICIES = ("STANDARD", "THERMAL_AWARE")
COOLING_LEVELS = (20, 100)
THROTTLE_C = 87.0
SHUTDOWN_C = 90.0

STYLE = {
    "STANDARD": {
        "label": "Standard (FCFS)",
        "color": "#0072B2",
        "linestyle": "-",
        "marker": "o",
    },
    "THERMAL_AWARE": {
        "label": "Thermal-aware",
        "color": "#D55E00",
        "linestyle": "--",
        "marker": "s",
    },
}


def configure_matplotlib() -> None:
    """Use compact serif typography and fonts embedded in the PDF."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.2,
        "axes.linewidth": 0.75,
        "lines.linewidth": 1.55,
        "lines.markersize": 4.2,
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 400,
        "axes.unicode_minus": False,
    })


def load_data() -> tuple[pd.DataFrame, dict, list[int]]:
    missing = [p.name for p in (CSV_PATH, METADATA_PATH) if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing required file(s): " + ", ".join(missing)
            + f"\nExpected both files in: {BASE_DIR}"
        )

    df = pd.read_csv(CSV_PATH)
    with METADATA_PATH.open("r", encoding="utf-8") as f:
        metadata = json.load(f)

    required = {
        "nodes", "cooling_pct", "mode", "n_jobs",
        "peak_die_C", "mean_job_temp_C",
    }
    missing_cols = sorted(required - set(df.columns))
    if missing_cols:
        raise ValueError(f"03_all_cells.csv is missing columns: {missing_cols}")

    for col in ("nodes", "cooling_pct", "n_jobs", "peak_die_C", "mean_job_temp_C"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
        if df[col].isna().any():
            raise ValueError(f"Column {col!r} contains invalid or missing values")

    df["mode"] = df["mode"].astype(str).str.strip().str.upper()
    unexpected = sorted(set(df["mode"]) - set(POLICIES))
    if unexpected:
        raise ValueError(f"Unexpected scheduler mode(s): {unexpected}")

    if df.duplicated(["nodes", "cooling_pct", "mode"]).any():
        raise ValueError("Duplicate (nodes, cooling_pct, mode) rows found")

    nodes = sorted(int(x) for x in df["nodes"].unique())
    cooling = sorted(int(x) for x in df["cooling_pct"].unique())
    if cooling != list(COOLING_LEVELS):
        raise ValueError(
            f"Expected cooling levels {list(COOLING_LEVELS)}, found {cooling}"
        )
    if len(nodes) < 2 or any(n <= 0 for n in nodes):
        raise ValueError(f"Invalid node-count values: {nodes}")

    expected_pairs = {(n, c, p) for n in nodes for c in COOLING_LEVELS for p in POLICIES}
    actual_pairs = set(
        (int(r.nodes), int(r.cooling_pct), r.mode)
        for r in df[["nodes", "cooling_pct", "mode"]].itertuples(index=False)
    )
    if actual_pairs != expected_pairs:
        missing_pairs = sorted(expected_pairs - actual_pairs)
        extra_pairs = sorted(actual_pairs - expected_pairs)
        raise ValueError(
            f"Sweep coverage mismatch. Missing={missing_pairs}; extra={extra_pairs}"
        )

    config = metadata.get("System_Configuration", {})
    if config:
        metadata_nodes = sorted(int(x) for x in config.get("sweep_nodes", nodes))
        if metadata_nodes != nodes:
            raise ValueError(
                f"Node counts disagree with metadata: CSV={nodes}, JSON={metadata_nodes}"
            )
        metadata_cooling = sorted(
            int(x) for x in config.get("sweep_cooling_pct", COOLING_LEVELS)
        )
        if metadata_cooling != list(COOLING_LEVELS):
            raise ValueError(
                "Cooling levels in metadata do not match the expected 20% and 100%"
            )

    return df.sort_values(["cooling_pct", "nodes", "mode"]), metadata, nodes


def select_metric(df: pd.DataFrame, cooling: int, policy: str, column: str) -> pd.DataFrame:
    part = df[(df["cooling_pct"] == cooling) & (df["mode"] == policy)]
    return part.sort_values("nodes")


def plot_policy(ax: plt.Axes, df: pd.DataFrame, cooling: int, metric: str) -> None:
    for policy in POLICIES:
        part = select_metric(df, cooling, policy, metric)
        style = STYLE[policy]
        ax.plot(
            part["nodes"].to_numpy(dtype=int),
            part[metric].to_numpy(dtype=float),
            color=style["color"],
            linestyle=style["linestyle"],
            marker=style["marker"],
            markerfacecolor="white",
            markeredgecolor=style["color"],
            markeredgewidth=1.0,
            zorder=3,
        )


def main() -> int:
    configure_matplotlib()
    df, metadata, nodes = load_data()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Figure width is approximately 7.16 inches.
    # All panels share identical x/y scales, while tick numbers remain visible
    # on every panel. Axis-title text is kept only on the left and bottom edges.
    fig, axes = plt.subplots(
        2, 2,
        figsize=(7.16, 4.65),
        sharex="col",
        sharey=True,
        gridspec_kw={"height_ratios": [1, 1], "wspace": 0.24, "hspace": 0.19},
    )

    metrics = [
        ("peak_die_C", "Peak die temperature ($^\\circ$C)"),
        ("mean_job_temp_C", "Mean per-job temperature ($^\\circ$C)"),
    ]

    for row, (metric, ylabel) in enumerate(metrics):
        for col, cooling in enumerate(COOLING_LEVELS):
            ax = axes[row, col]
            plot_policy(ax, df, cooling, metric)
            ax.set_xscale("log", base=2)
            ax.set_xticks(nodes)
            ax.set_xticklabels([str(n) for n in nodes])
            ax.set_xlim(min(nodes) * 0.78, max(nodes) * 1.25)
            ax.grid(True, which="major", color="#D9D9D9", linewidth=0.55,
                    linestyle="-", alpha=0.85, zorder=0)
            ax.set_axisbelow(True)
            # Keep numeric tick labels visible on all four panels, even though
            # the axes are shared. This repeats numbers without repeating
            # axis-title text.
            ax.tick_params(direction="out", pad=2.5,
                           axis="both", labelbottom=True, labelleft=True)

            # Column headings are shown once, not repeated for both rows.
            if row == 0:
                ax.set_title(
                    f"{cooling}% cooling-coefficient scale",
                    pad=6,
                    fontweight="normal",
                )

            # Only left panels need repeated row labels; y scales are shared.
            if col == 0:
                ax.set_ylabel(ylabel, labelpad=5)
            else:
                ax.set_ylabel("")

            # Axis-title text is shown only on the bottom row; x tick numbers
            # remain enabled on both rows.
            if row == 1:
                ax.set_xlabel("Number of nodes", labelpad=3)
            else:
                ax.set_xlabel("")

            panel = chr(ord("a") + row * 2 + col)
            # Panel identifiers are placed in the lower-left corner, away
            # from the upper temperature traces and threshold reference lines.
            ax.text(
                0.025, 0.055, f"({panel})",
                transform=ax.transAxes,
                ha="left", va="bottom",
                fontsize=8, fontweight="bold",
            )

            # Draw both simulator reference thresholds in every panel.
            # In panels (c) and (d), these are reference levels only because
            # the plotted quantity is a per-job mean, not instantaneous die T.
            ax.axhline(
                THROTTLE_C, color="#444444", linestyle="-.",
                linewidth=1.0, zorder=2,
            )
            ax.axhline(
                SHUTDOWN_C, color="#444444", linestyle=":",
                linewidth=1.0, zorder=2,
            )

    # Use one fixed vertical scale for every panel. This makes the four
    # panels directly comparable and avoids giving either metric a visually
    # exaggerated scale. The lower bound retains all observed mean values;
    # the upper bound leaves room above the 90 C simulator shutdown line.
    common_y_limits = (50.0, 92.0)
    for ax in axes.flat:
        ax.set_ylim(*common_y_limits)
        ax.yaxis.set_major_locator(MultipleLocator(5.0))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.0f"))

    # One compact shared legend for both policies and simulator thresholds.
    legend_handles = [
        Line2D([0], [0], color=STYLE["STANDARD"]["color"],
               linestyle=STYLE["STANDARD"]["linestyle"],
               marker=STYLE["STANDARD"]["marker"], markerfacecolor="white",
               markeredgecolor=STYLE["STANDARD"]["color"],
               label=STYLE["STANDARD"]["label"]),
        Line2D([0], [0], color=STYLE["THERMAL_AWARE"]["color"],
               linestyle=STYLE["THERMAL_AWARE"]["linestyle"],
               marker=STYLE["THERMAL_AWARE"]["marker"], markerfacecolor="white",
               markeredgecolor=STYLE["THERMAL_AWARE"]["color"],
               label=STYLE["THERMAL_AWARE"]["label"]),
        Line2D([0], [0], color="#444444", linestyle="-.",
               label="Simulator throttle threshold (87$^\\circ$C)"),
        Line2D([0], [0], color="#444444", linestyle=":",
               label="Simulator shutdown threshold (90$^\\circ$C)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=4,
        alignment="center",
        frameon=False,
        handlelength=2.1,
        columnspacing=1.25,
        handletextpad=0.45,
    )

    # No embedded headline or explanatory footer; add context in the document caption.
    fig.subplots_adjust(left=0.105, right=0.99, bottom=0.13, top=0.84)

    pdf_path = OUTPUT_DIR / "figure_01_thermal_outcomes.pdf"
    png_path = OUTPUT_DIR / "figure_01_thermal_outcomes.png"
    metadata_pdf = {
        "Title": "Thermal outcomes across cluster sizes",
        "Subject": "Synthetic thermal-aware scheduling sweep",
        "Creator": Path(__file__).name,
    }
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", metadata=metadata_pdf)
    fig.savefig(png_path, format="png", dpi=400, bbox_inches="tight")
    plt.close(fig)

    print("\nCreated thermal-outcomes figure:")
    print(f"  PDF: {pdf_path}")
    print(f"  PNG: {png_path}")
    print(f"  Node counts: {nodes}")
    print(f"  Cooling scales: {list(COOLING_LEVELS)}")
    print("  Layout: 2 x 2 panels; common x/y scales across all panels")
    print("  Numeric x/y tick labels and both threshold reference lines appear in all panels")
    print("  In mean-temperature panels, thresholds are reference levels only")
    print("  Note: thresholds are simulator settings, not independently validated hardware limits.")

    if metadata.get("System_Configuration", {}).get("n_jobs"):
        print(f"  Jobs per policy/configuration: {metadata['System_Configuration']['n_jobs']}")

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
