"""Plotting utilities for post-processing ABM simulation results."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns
from scipy import stats
from pathlib import Path

from simventurebench.protocol.ventilation import CO2_SCORING_LIMIT


# ── Constants ─────────────────────────────────────────────────────────────────

_BAND_ALPHA = 0.18
_BAND_LABEL = {
    "std":  "± 1 std",
    "95ci": "95 % CI",
    "iqr":  "IQR 25–75 %",
}


# ── Setup ─────────────────────────────────────────────────────────────────────

def configure_plots():
    """Apply project-wide matplotlib / seaborn theme."""
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)
    plt.rcParams.update({
        "figure.dpi":   150,
        "savefig.dpi":  300,
        "savefig.bbox": "tight",
        "font.family":  "sans-serif",
    })


# ── Statistics ────────────────────────────────────────────────────────────────

def room_stats(df, room, ci_type="std"):
    """Return (mean, lo, hi) across days for one room.

    Args:
        df:      DataFrame with MultiIndex (room, day) × minute columns.
        room:    Room ID to extract.
        ci_type: "std" | "95ci" | "iqr"
    """
    data = df.xs(room, level="room").astype(float)
    mean = data.mean(axis=0)

    if ci_type == "std":
        delta = data.std(axis=0)
        return mean, mean - delta, mean + delta

    if ci_type == "95ci":
        sem   = pd.Series(stats.sem(data.values, axis=0), index=mean.index)
        delta = 1.96 * sem
        return mean, mean - delta, mean + delta

    if ci_type == "iqr":
        return mean, data.quantile(0.25, axis=0), data.quantile(0.75, axis=0)

    raise ValueError(f"Unknown ci_type {ci_type!r}. Use 'std', '95ci', or 'iqr'.")


def smooth(series, window):
    """Centred rolling mean; window ≤ 1 returns series unchanged."""
    if window <= 1:
        return series
    return series.rolling(window, center=True, min_periods=1).mean()


# ── Tick formatter ────────────────────────────────────────────────────────────

def minute_to_hhmm(x, pos):
    """Tick formatter: minute-of-day → 'HH:MM'."""
    h, m = divmod(int(x), 60)
    return f"{h:02d}:{m:02d}"


# ── Plotting ──────────────────────────────────────────────────────────────────

def plot_room(
    room,
    runs,
    show_actions=True,
    show_people=True,
    show_band=True,
    ci_type="std",
    smooth_window=0,
    x_min=None,
    x_max=None,
    export_path=None,
):
    """Overlay one or more runs for a single room.

    Stacked panels: CO₂ (tall) on top, then optionally ventilation ACH and
    occupancy count, all sharing a time-of-day x-axis.

    Args:
        room:          Room ID (must exist in every run).
        runs:          dict  label → (co2_df, actions_df, people_df).
        show_actions:  Include ventilation panel.
        show_people:   Include occupancy panel.
        show_band:     Draw shaded confidence/variability band.
        ci_type:       Band style – "std" | "95ci" | "iqr".
        smooth_window: Centred rolling-mean window in minutes; 0/1 = off.
        x_min:         First minute to display (None = start of data).
        x_max:         Last minute to display (None = end of data).
        export_path:   Save path (.pdf/.svg/.png); None = inline only.

    Returns:
        matplotlib Figure.
    """
    for label, (co2_df, _, _) in runs.items():
        available = co2_df.index.get_level_values("room").unique().tolist()
        if room not in available:
            raise ValueError(
                f"Room {room} not found in run '{label}'. "
                f"Available rooms: {available}"
            )
    common_cols = None
    for _, (co2_df, _, _) in runs.items():
        common_cols = co2_df.columns if common_cols is None else common_cols.intersection(co2_df.columns)
    all_minutes  = sorted(common_cols.tolist())
    minutes_plot = [
        m for m in all_minutes
        if (x_min is None or m >= x_min) and (x_max is None or m <= x_max)
    ]

    ref_co2 = next(iter(runs.values()))[0]

    panels        = ["co2"] + (["actions"] if show_actions else []) + (["people"] if show_people else [])
    height_ratios = [3] + [1] * (len(panels) - 1)

    fig, axes = plt.subplots(
        len(panels), 1,
        figsize=(12, 2.5 * len(panels)),
        sharex=True,
        gridspec_kw={"height_ratios": height_ratios},
        constrained_layout=True,
    )
    if len(panels) == 1:
        axes = [axes]

    colors     = sns.color_palette("colorblind", n_colors=max(len(runs), 1))
    run_colors = dict(zip(runs.keys(), colors))
    n_days     = ref_co2.index.get_level_values("day").unique().size
    band_label = _BAND_LABEL[ci_type]
    smooth_note = f", {smooth_window}-min smooth" if smooth_window > 1 else ""

    def _plot_series(ax, df, label):
        color = run_colors[label]
        mean, lo, hi = room_stats(df, room, ci_type)
        # Smooth before slicing so the rolling window is unbiased at boundaries.
        mean = smooth(mean, smooth_window)[minutes_plot]
        lo   = smooth(lo,   smooth_window)[minutes_plot]
        hi   = smooth(hi,   smooth_window)[minutes_plot]
        ax.plot(minutes_plot, mean, color=color, linewidth=1.5, label=label)
        if show_band:
            ax.fill_between(minutes_plot, lo, hi, color=color, alpha=_BAND_ALPHA)

    legend_kw = dict(fontsize=8, loc="upper left", framealpha=0.9)

    ax = axes[0]
    for label, (co2_df, _, _) in runs.items():
        _plot_series(ax, co2_df, label)
    ax.axhline(CO2_SCORING_LIMIT, color="crimson", linewidth=0.8, linestyle="--",
               label=f"{CO2_SCORING_LIMIT:.0f} ppm")
    ax.set_ylabel("CO₂ [ppm]")
    ax.legend(**legend_kw, title=f"shading: {band_label}" if show_band else None)
    ax.set_title(
        f"Room {room}  –  {n_days} day{'s' if n_days > 1 else ''}{smooth_note}",
        fontsize=11,
    )

    if show_actions:
        ax = axes[panels.index("actions")]
        for label, (_, actions_df, _) in runs.items():
            _plot_series(ax, actions_df, label)
        ax.set_ylabel("Ventilation [ACH]")
        ax.set_ylim(0, 4.2)
        ax.legend(**legend_kw)

    if show_people:
        ax = axes[panels.index("people")]
        max_people = max(
            people_df.xs(room, level="room").values.max()
            for _, _, people_df in runs.values()
        )
        for label, (_, _, people_df) in runs.items():
            _plot_series(ax, people_df, label)
        ax.set_ylabel("People [count]")
        ax.set_ylim(0, max_people * 1.05)
        ax.legend(**legend_kw)

    ax_bot = axes[-1]
    ax_bot.set_xlabel("Time of day")
    ax_bot.xaxis.set_major_locator(ticker.MultipleLocator(120))
    ax_bot.xaxis.set_major_formatter(ticker.FuncFormatter(minute_to_hhmm))
    ax_bot.set_xlim(minutes_plot[0], minutes_plot[-1])

    if export_path:
        Path(export_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(export_path)
        print(f"Saved → {export_path}")

    plt.show()
    return fig
