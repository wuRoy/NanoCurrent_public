"""Plotting helpers for current traces, histograms, and event scatter plots."""

from typing import Optional, Sequence, Tuple, Union

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


def plot_histogram(
    data: Union[Sequence[float], np.ndarray],
    bins: int = 1000,
    xlim: Tuple[float, float] = (-20, 250),
    ylim: Tuple[float, float] = (0, 10000000),
    log_x: bool = False,
    normalize: bool = False,
    xlabel: str = "Clamp Current (pA)",
    title: str = "Histogram",
) -> None:
    """Plot a histogram of the provided data, optionally in log10(x).

    Useful both for reading off current levels (a histogram of the filtered
    current shows one peak per level) and for inspecting dwell-time distributions.

    Args:
        data: Sequence of numeric values.
        bins: Number of histogram bins.
        xlim: X-axis range (applied to raw x, or to log10(x) when ``log_x``).
        ylim: Y-axis range.
        log_x: If True, plot the histogram of ``log10(x)`` using positive values only.
        normalize: If True, weight each count by ``1 / N`` so bars sum to 1.
        xlabel: X-axis label.
        title: Plot title.

    Raises:
        ValueError: If ``log_x`` is set but there are no positive values, or if
            ``normalize`` is set but the data is empty.
    """
    x = np.asarray(data)

    if log_x:
        x_pos = x[x > 0]
        if x_pos.size == 0:
            raise ValueError("No positive values to plot on a log-x histogram.")
        x_plot = np.log10(x_pos)
    else:
        x_plot = x

    if normalize:
        if x_plot.size == 0:
            raise ValueError("No values to normalize.")
        weights = np.ones(x_plot.size, dtype=float) / float(x_plot.size)
    else:
        weights = None

    plt.hist(x_plot, bins=bins, weights=weights)
    plt.xlabel(xlabel)
    plt.ylabel("Fraction of Total" if normalize else "Count")
    plt.xlim(xlim)
    plt.ylim(ylim)
    plt.title(title + (" (log10 x)" if log_x else ""))
    plt.show()


def plot_signal(
    current: np.ndarray,
    sampling_rate: int = 50000,
    xlim: Optional[tuple] = None,
    ylim: Optional[tuple] = None,
    time_bar_s: float = 1.0,
    current_bar_pA: float = 10.0,
    padding_frac: float = 0.02,
    show_scale_bars: bool = True,
    bar_outside: bool = True,
) -> None:
    """Plot a current trace with clean axes and optional scale bars.

    The plot hides the frame/ticks for a publication-style look and instead draws
    a horizontal time scale bar and a vertical current scale bar.

    Args:
        current: 1D array of current values (pA). May also be a level-index trace.
        sampling_rate: Sampling rate in Hz (used to convert samples to seconds).
        xlim: Optional sample-index limits ``(i0, i1)``; converted to time.
        ylim: Optional y-axis limits (pA).
        time_bar_s: Length of the time scale bar in seconds.
        current_bar_pA: Length of the current scale bar in pA.
        padding_frac: Padding fraction used when placing bars inside the axes.
        show_scale_bars: If False, draw no scale bars.
        bar_outside: If True, place bars just outside the axes; otherwise inside.
    """
    t = np.arange(current.shape[0]) / float(sampling_rate)

    tx_lim = (
        (xlim[0] / float(sampling_rate), xlim[1] / float(sampling_rate))
        if xlim is not None
        else (t[0], t[-1])
    )

    fig, ax = plt.subplots(figsize=(15, 2.5))
    ax.plot(t, current, color="blue", lw=0.5)

    ax.set_xlim(tx_lim)
    if ylim is not None:
        ax.set_ylim(ylim)

    # Clean look: remove frame and ticks.
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_title("")

    if show_scale_bars:
        if bar_outside:
            # Axes coordinates (0..1) just outside the plot; clip_on=False keeps them visible.
            tb_len_ax = time_bar_s / (ax.get_xlim()[1] - ax.get_xlim()[0])
            tb_y = -0.06  # 6% below axis
            tb_x0 = 0.05
            tb_x1 = tb_x0 + tb_len_ax
            ax.plot([tb_x0, tb_x1], [tb_y, tb_y], transform=ax.transAxes, color="black", lw=2, clip_on=False)
            ax.text((tb_x0 + tb_x1) / 2, tb_y - 0.03, f"{time_bar_s:.3g} s",
                    transform=ax.transAxes, ha="center", va="top", fontsize=10)

            cb_len_ax = current_bar_pA / (ax.get_ylim()[1] - ax.get_ylim()[0])
            cb_x = -0.03  # 3% left of axis
            cb_y0 = 0.08
            cb_y1 = cb_y0 + cb_len_ax
            ax.plot([cb_x, cb_x], [cb_y0, cb_y1], transform=ax.transAxes, color="black", lw=2, clip_on=False)
            ax.text(cb_x - 0.02, (cb_y0 + cb_y1) / 2, f"{current_bar_pA:.3g} pA",
                    transform=ax.transAxes, ha="right", va="center", fontsize=10, rotation=90)
        else:
            # Inside placement using data coordinates with padding.
            x0, x1 = ax.get_xlim()
            y0, y1 = ax.get_ylim()
            x_pad = padding_frac * (x1 - x0)
            y_pad = padding_frac * (y1 - y0)

            tb_start = x0 + x_pad
            tb_end = tb_start + time_bar_s
            y_bar = y0 + y_pad
            ax.plot([tb_start, tb_end], [y_bar, y_bar], color="black", lw=2)
            ax.text((tb_start + tb_end) / 2, y_bar - 0.02 * (y1 - y0), f"{time_bar_s:.3g} s",
                    ha="center", va="top", fontsize=10)

            x_bar = x0 + x_pad
            ax.plot([x_bar, x_bar], [y_bar, y_bar + current_bar_pA], color="black", lw=2)
            ax.text(x_bar + 0.01 * (x1 - x0), y_bar + current_bar_pA / 2, f"{current_bar_pA:.3g} pA",
                    ha="left", va="center", fontsize=10, rotation=90)

    fig.tight_layout()
    plt.show()


def plot_event_scatter(
    events_df: pd.DataFrame,
    xlim: Optional[Tuple[float, float]] = None,
    ylim: Optional[Tuple[float, float]] = (0, 1.2),
    log_x: bool = False,
    alpha: float = 0.5,
    s: float = 10,
    color: str = "steelblue",
) -> None:
    """Scatter plot of event duration (x) vs normalized mean current (y).

    Args:
        events_df: DataFrame with at least ``duration_ms`` and
            ``normalized_mean_current`` columns (e.g. from
            :func:`nanocurrent.processing.normalize_events_by_baseline`).
        xlim: ``(min, max)`` for the x-axis. Auto if None.
        ylim: ``(min, max)`` for the y-axis.
        log_x: If True, use a log scale on the x-axis.
        alpha: Marker transparency.
        s: Marker size.
        color: Marker color.
    """
    x = events_df["duration_ms"]
    y = events_df["normalized_mean_current"]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(x, y, alpha=alpha, s=s, color=color, linewidths=0)

    if log_x:
        ax.set_xscale("log")
    if xlim is not None:
        ax.set_xlim(xlim)
    if ylim is not None:
        ax.set_ylim(ylim)

    ax.set_xlabel("Duration (ms)")
    ax.set_ylabel("Normalized Current (I/I₀)")
    ax.set_title("Event Duration vs Normalized Current")
    plt.tight_layout()
    plt.show()
