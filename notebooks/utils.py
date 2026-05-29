import pyabf
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
import plotly.graph_objects as go
import scipy.signal as signal
import pandas as pd
import dash
from dash import dcc, html
from dash.dependencies import Input, Output
import plotly.express as px
import numpy as np
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture
from scipy.ndimage import gaussian_filter1d
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from typing import List, Tuple, Optional, Sequence, Union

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

    Args:
        data: Sequence of numeric values.
        bins: Number of histogram bins.
        xlim: X-axis range (applied to raw x or log10(x) depending on log_x).
        ylim: Y-axis range.
        log_x: If True, plot histogram of log10(x) (positive x only).
        normalize: If True, normalize each bin as count / total number of data points.
    """
    x = np.asarray(data)

    if log_x:
        x_pos = x[x > 0]
        if x_pos.size == 0:
            raise ValueError("No positive values to plot on a log-x histogram.")
        x_plot = np.log10(x_pos)
        plt.hist(x_plot, bins=bins)
        plt.xlabel(xlabel)
    else:
        x_plot = x
    if normalize:
        if x_plot.size == 0:
            raise ValueError("No values to normalize.")
        weights = np.ones(x_plot.size, dtype=float) / float(x_plot.size)
    else:
        weights = None

    plt.hist(x_plot, bins=bins, weights=weights)

    plt.ylabel("Fraction of Total" if normalize else "Count")
    plt.xlim(xlim)
    plt.ylim(ylim)
    plt.title(title + (" (ln x)" if log_x else ""))
    plt.show()

def select_signal_by_time(
    signal: np.ndarray,
    start_time: float,
    end_time: float,
    sample_rate: float,
    time_unit: str = "ms",
) -> Tuple[np.ndarray, int, int]:
    """
    Return the signal segment between start_time and end_time.

    Args:
      signal: 1D array.
      start_time: Start time (in ms or s per time_unit).
      end_time: End time (in ms or s per time_unit).
      sample_rate: Sampling frequency in Hz.
      time_unit: 'ms' or 's' for provided times.

    Returns:
      (segment, start_idx, end_idx) where indices are inclusive.

    Notes:
      - Clips to valid bounds [0, len(signal)-1].
      - If start_time > end_time, they are swapped.
    """
    if time_unit not in ("ms", "s"):
        raise ValueError("time_unit must be 'ms' or 's'")
    if sample_rate <= 0:
        raise ValueError("sample_rate must be > 0")

    # Normalize to seconds
    sr = float(sample_rate)
    t0 = float(start_time)
    t1 = float(end_time)
    if time_unit == "ms":
        t0 /= 1000.0
        t1 /= 1000.0
    if t0 > t1:
        t0, t1 = t1, t0

    # Convert to sample indices (inclusive end)
    start_idx = int(np.floor(t0 * sr))
    end_idx = int(np.floor(t1 * sr))
    n = len(signal)

    # Clip to bounds
    start_idx = max(0, min(start_idx, n - 1))
    end_idx = max(0, min(end_idx, n - 1))
    if end_idx < start_idx:
        end_idx = start_idx

    segment = signal[start_idx:end_idx + 1]
    return segment, start_idx, end_idx


def expand_single_events_to_sequences(single_events_df: pd.DataFrame) -> pd.DataFrame:
    """
    Transform single-level events into sequential segments:
      - baseline segment (level=0) with baseline_ms immediately before the event
      - event segment (level=<event level>) with duration_ms

    Required columns in single_events_df:
      'start_idx','end_idx','start_ms','end_ms','duration_ms','baseline_ms','levels'  # levels is a list

    Returns:
      DataFrame with columns:
        ['event_row','segment_order','segment_type','level','start_ms','end_ms','duration_ms']
    """
    required = {"start_idx","end_idx","start_ms","end_ms","duration_ms","baseline_ms","levels"}
    missing = required - set(single_events_df.columns)
    if missing:
        raise ValueError(f"single_events_df missing columns: {sorted(missing)}")

    rows = []
    for i, ev in single_events_df.reset_index(drop=True).iterrows():
        start_ms = float(ev["start_ms"])
        end_ms = float(ev["end_ms"])
        duration_ms = float(ev["duration_ms"])
        baseline_ms = float(ev["baseline_ms"])
        lv_list = ev["levels"]

        # levels must be a list with one element for single events
        if isinstance(lv_list, (list, tuple)) and len(lv_list) >= 1:
            level = int(lv_list[0])
        else:
            raise ValueError(f"Row {i}: 'levels' must be a list with one element for single events")

        # Baseline segment, only if gap > 0
        if baseline_ms > 0:
            baseline_start_ms = max(0.0, start_ms - baseline_ms)
            rows.append({
                "event_row": i,
                "segment_order": 0,
                "segment_type": "baseline",
                "level": 0,
                "start_ms": baseline_start_ms,
                "end_ms": start_ms,
                "duration_ms": baseline_ms,
            })

        # Event segment
        rows.append({
            "event_row": i,
            "segment_order": 1,
            "segment_type": "event",
            "level": level,
            "start_ms": start_ms,
            "end_ms": end_ms,
            "duration_ms": duration_ms,
        })

    return pd.DataFrame(rows, columns=[
        "event_row","segment_order","segment_type","level","start_ms","end_ms","duration_ms"
    ])

def read_abf(abf_file: str) -> Tuple[np.ndarray, np.ndarray, float]:
    """Read an ABF file and return current, voltage, and sample rate.

    Args:
        abf_file: Path to the ABF file.
    Returns:
        Tuple[np.ndarray, np.ndarray, float]: current_pA, voltage_mV, sample_rate_hz
    """
    abf = pyabf.ABF(abf_file)
    current_pA = abf.sweepY
    volt_mV = abf.sweepC
    sample_rate = abf.dataRate
    return current_pA, volt_mV, sample_rate

def plot_signal(
    time_array: np.ndarray,
    sampling_rate: int = 50000,
    xlim: tuple = None,
    ylim: tuple = None,
    time_bar_s: float = 1.0,
    current_bar_pA: float = 10.0,
    padding_frac: float = 0.02,
    show_scale_bars: bool = True,
    bar_outside: bool = True,
) -> None:
    """
    Plot the current trace; optionally show scale bars placed inside or outside.

    Args:
        time_array: 1D array of current values in pA.
        sampling_rate: Sampling rate in Hz.
        xlim: Optional sample-index limits (int, int); converted to time.
        ylim: Optional y limits (pA).
        time_bar_s: Length of time scale bar in seconds.
        current_bar_pA: Length of current scale bar in pA.
        padding_frac: Padding fraction for inside placement.
        show_scale_bars: If False, skip drawing bars.
        bar_outside: If True, draw bars just outside the axes in the figure margin.
    """
    t = np.arange(time_array.shape[0]) / float(sampling_rate)

    tx_lim = (xlim[0] / float(sampling_rate), xlim[1] / float(sampling_rate)) if xlim is not None else (t[0], t[-1])

    fig, ax = plt.subplots(figsize=(15, 2.5))
    ax.plot(t, time_array, color="blue", lw=0.5)

    ax.set_xlim(tx_lim)
    if ylim is not None:
        ax.set_ylim(ylim)

    # Clean look: remove frame/ticks
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_title("")

    if show_scale_bars:
        if bar_outside:
            # Use axes coordinates (0..1) just outside the plot; clip_off so it’s visible
            # Time bar: along x, below the axis
            tb_len_ax = time_bar_s / (ax.get_xlim()[1] - ax.get_xlim()[0])
            tb_y = -0.06  # 6% below axis
            tb_x0 = 0.05
            tb_x1 = tb_x0 + tb_len_ax
            ax.plot([tb_x0, tb_x1], [tb_y, tb_y], transform=ax.transAxes, color="black", lw=2, clip_on=False)
            ax.text((tb_x0 + tb_x1)/2, tb_y - 0.03, f"{time_bar_s:.3g} s",
                    transform=ax.transAxes, ha="center", va="top", fontsize=10)

            # Current bar: vertical at left, outside the axis
            cb_len_ax = current_bar_pA / (ax.get_ylim()[1] - ax.get_ylim()[0])
            cb_x = -0.03  # 3% left of axis
            cb_y0 = 0.08
            cb_y1 = cb_y0 + cb_len_ax
            ax.plot([cb_x, cb_x], [cb_y0, cb_y1], transform=ax.transAxes, color="black", lw=2, clip_on=False)
            ax.text(cb_x - 0.02, (cb_y0 + cb_y1)/2, f"{current_bar_pA:.3g} pA",
                    transform=ax.transAxes, ha="right", va="center", fontsize=10, rotation=90)
        else:
            # Inside placement using data coords with padding
            x0, x1 = ax.get_xlim()
            y0, y1 = ax.get_ylim()
            x_pad = padding_frac * (x1 - x0)
            y_pad = padding_frac * (y1 - y0)

            # Time bar (bottom-left inside)
            tb_start = x0 + x_pad
            tb_end = tb_start + time_bar_s
            y_bar = y0 + y_pad
            ax.plot([tb_start, tb_end], [y_bar, y_bar], color="black", lw=2)
            ax.text((tb_start + tb_end) / 2, y_bar - 0.02 * (y1 - y0), f"{time_bar_s:.3g} s",
                    ha="center", va="top", fontsize=10)

            # Current bar (left-bottom inside)
            x_bar = x0 + x_pad
            ax.plot([x_bar, x_bar], [y_bar, y_bar + current_bar_pA], color="black", lw=2)
            ax.text(x_bar + 0.01 * (x1 - x0), y_bar + current_bar_pA / 2, f"{current_bar_pA:.3g} pA",
                    ha="left", va="center", fontsize=10, rotation=90)

    fig.tight_layout()
    plt.show()

def interactive_plot_signal(
    time_array: np.ndarray,
    sampling_rate: int = 50000,
) -> None:
    """Create an interactive plot of the current trace using plotly.

    Args:
        time_array: 1D array of current values in pA.
        sampling_rate: Sampling rate in Hz.
    """
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=np.arange(time_array.shape[0]) / sampling_rate, y=time_array, mode='lines', name='Current Trace'))
    fig.update_layout(
        title="Interactive Current Trace",
        xaxis_title="Time (s)",
        yaxis_title="Current (pA)",
        hovermode='x unified'
    )
    fig.show()
    
def bessel_filter(
    signal_data: np.ndarray,
    sample_rate: int,
    cutoff_freq: float,
    filter_order: int = 4,
) -> np.ndarray:
    """Apply a low-pass Bessel filter with -3 dB cutoff at cutoff_freq (Hz)."""
    x = np.asarray(signal_data, dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError("signal_data contains NaN/Inf.")
    if not (0 < cutoff_freq < 0.5 * sample_rate):
        raise ValueError(f"cutoff_freq must be in (0, {0.5*sample_rate}) Hz.")

    # Prefer passing fs so cutoff is in Hz; norm='mag' => -3 dB at cutoff
    sos = signal.bessel(
        filter_order,
        cutoff_freq,
        btype="low",
        analog=False,
        output="sos",
        norm="mag",
        fs=sample_rate,
    )

    y = signal.sosfiltfilt(sos, x)
    return y
    
def plot_histogram(
    data: Union[Sequence[float], np.ndarray],
    bins: int = 1000,
    xlim: Tuple[float, float] = (-20, 250),
    ylim: Tuple[float, float] = (0, 10000000),
    log_x: bool = False,
    xlabel: str = "Clamp Current (pA)",
    normalize: bool = False,
) -> None:
    """Plot a histogram of the provided data, optionally in log10(x).

    Args:
        data: Sequence of numeric values.
        bins: Number of histogram bins.
        xlim: X-axis range (applied to raw x or log10(x) depending on log_x).
        ylim: Y-axis range.
        log_x: If True, plot histogram of log10(x) (positive x only).
        normalize: If True, normalize each bin as count / total number of data points.
    """
    x = np.asarray(data)

    if log_x:
        x_pos = x[x > 0]
        if x_pos.size == 0:
            raise ValueError("No positive values to plot on a log-x histogram.")
        x_plot = np.log10(x_pos)
        plt.xlabel("log10(Value)")
    else:
        x_plot = x
        plt.xlabel(xlabel)

    if normalize:
        if x_plot.size == 0:
            raise ValueError("No values to normalize.")
        weights = np.ones(x_plot.size, dtype=float) / float(x_plot.size)
    else:
        weights = None

    plt.hist(x_plot, bins=bins, weights=weights)

    plt.ylabel("Fraction of Total" if normalize else "Count")
    plt.xlim(xlim)
    plt.ylim(ylim)
    plt.title("Histogram" + (" (log10 x)" if log_x else ""))
    plt.show()
    
    
def autodetect_gaussian_peaks(
    data: np.ndarray,
    max_components: int = 8,
    clip_range: Optional[Tuple[float, float]] = None,
    criterion: str = "bic",
    random_state: int = 0,
    plot: bool = False,
    bins: int = 200,
) -> Tuple[np.ndarray, GaussianMixture, int]:
    """
    Fit a GaussianMixture to 1D data, selecting component count by BIC/AIC.

    Args:
        data: 1D array.
        max_components: Upper bound on components to test (starts from 1).
        clip_range: (low, high) to keep only values inside before fitting.
        criterion: 'bic' or 'aic'.
        random_state: Reproducible seed.
        plot: If True, plot histogram + mixture PDF + component means.
        bins: Histogram bins for plotting.

    Returns:
        (means_sorted, best_model, n_components_selected)
    """
    x = np.asarray(data, dtype=np.float64)
    if clip_range is not None:
        lo, hi = clip_range
        x = x[(x >= lo) & (x <= hi)]
    if x.size < 50:
        raise ValueError("Not enough data after clipping to fit mixture.")
    x_reshaped = x.reshape(-1, 1)

    best_score = np.inf
    best_model = None
    best_k = 1

    for k in range(1, max_components + 1):
        gm = GaussianMixture(
            n_components=k,
            covariance_type="full",
            random_state=random_state
        )
        gm.fit(x_reshaped)
        score = gm.bic(x_reshaped) if criterion == "bic" else gm.aic(x_reshaped)
        if score < best_score:
            best_score = score
            best_model = gm
            best_k = k

    means = best_model.means_.ravel()
    means_sorted = np.sort(means)
    
    if plot:
        plt.figure(figsize=(8, 4))
        counts, edges, _ = plt.hist(x, bins=bins, density=True, alpha=0.4, color="gray")
        xs = np.linspace(edges[0], edges[-1], 2000)
        pdf = np.exp(best_model.score_samples(xs.reshape(-1, 1)))
        plt.plot(xs, pdf, "k", lw=2, label="Mixture PDF")
        # individual component PDFs
        weights = best_model.weights_
        covs = best_model.covariances_.ravel()
        for m, w, c in zip(means, weights, covs):
            comp_pdf = w * (1/np.sqrt(2*np.pi*c)) * np.exp(-(xs - m)**2/(2*c))
            plt.plot(xs, comp_pdf, "--", lw=1)
            plt.axvline(m, color="r", ls="--", alpha=0.6)
        plt.title(f"GMM (k={best_k}, criterion={criterion}, score={best_score:.1f})")
        plt.xlabel("Value")
        plt.ylabel("Density")
        plt.legend()
        plt.tight_layout()
        plt.show()

    return means_sorted, best_model, best_k

# assign levels to each data point given the list of level
# if the data point is closer to a level among all the levels, assign it to the index of that level

def assign_levels(
    data: Union[Sequence[float], np.ndarray],
    levels: Sequence[float],
) -> np.ndarray:
    """
    Assign each data point to the index of the nearest level.

    Args:
        data: 1D array of values to classify.
        levels: List/array of level centers (e.g., peak means).

    Returns:
        np.ndarray of shape (len(data),) with integer indices in [0, len(levels)-1].
    """
    x = np.asarray(data, dtype=np.float64).ravel()
    lv = np.asarray(levels, dtype=np.float64).ravel()
    if lv.size == 0:
        raise ValueError("levels must be non-empty")

    # Compute absolute distance to each level for all points: shape (n_points, n_levels)
    dists = np.abs(x[:, None] - lv[None, :])
    # Argmin across levels gives nearest level index
    idx = np.argmin(dists, axis=1)
    return idx

def separate_level_events(
    level_array: Union[Sequence[int], np.ndarray],
    baseline_value: int = 0,
) -> Tuple[List[List[int]], List[List[int]]]:
    """
    Split contiguous non-baseline segments into single-level vs multi-level events.

    Event: maximal contiguous span where values != baseline_value.
    Returns:
        single_level_events: [start_idx, end_idx, level] (only one level inside)
        multi_level_events: [start_idx, end_idx, level1, level2, ...] (>=2 distinct levels)
    """
    arr = np.asarray(level_array, dtype=int)
    n = arr.size
    singles: List[List[int]] = []
    multis: List[List[int]] = []
    i = 0
    while i < n:
        if arr[i] == baseline_value:
            i += 1
            continue
        start = i
        levels_seen = []
        while i < n and arr[i] != baseline_value:
            lv = arr[i]
            if not levels_seen or lv != levels_seen[-1]:
                levels_seen.append(lv)
            i += 1
        end = i - 1
        unique_levels = list(dict.fromkeys(levels_seen))  # preserve order
        if len(unique_levels) == 1:
            singles.append([start, end, unique_levels[0]])
        else:
            multis.append([start, end] + unique_levels)
    return singles, multis

def annotate_events_with_baselines(
    level_array: Union[Sequence[int], np.ndarray],
    baseline_value: int = 0,
    sample_rate: Optional[float] = None,
) -> List[dict]:
    """
    For each non-baseline event, compute the consecutive baseline (zero) samples
    immediately before it, and annotate event timing in ms (if sample_rate given).

    Returns a list of dicts:
      {
        'start_idx','end_idx','levels','kind',
        'baseline_samples', 'baseline_start_idx', 'baseline_end_idx', ['baseline_ms'],
        ['start_ms','end_ms','duration_ms']
      }
    """
    arr = np.asarray(level_array, dtype=int)
    singles, multis = separate_level_events(arr, baseline_value=baseline_value)

    events: List[dict] = []
    for s, e, lv in singles:
        events.append({"start_idx": s, "end_idx": e, "levels": [int(lv)], "kind": "single"})
    for ev in multis:
        s, e = ev[0], ev[1]
        levels = [int(x) for x in ev[2:]]
        events.append({"start_idx": s, "end_idx": e, "levels": levels, "kind": "multi"})

    events.sort(key=lambda d: d["start_idx"])

    sr = float(sample_rate) if (sample_rate is not None and sample_rate > 0) else None

    for ev in events:
        # zero-gap just before event
        i = ev["start_idx"] - 1
        cnt = 0
        while i >= 0 and arr[i] == baseline_value:
            cnt += 1
            i -= 1
        ev["baseline_samples"] = cnt
        # zero gap indices: from (i+1) to (start_idx - 1)
        if cnt > 0:
            ev["baseline_start_idx"] = i + 1
            ev["baseline_end_idx"] = ev["start_idx"] - 1
        else:
            ev["baseline_start_idx"] = None
            ev["baseline_end_idx"] = None
        if sr is not None:
            ev["baseline_ms"] = (cnt / sr) * 1000.0
            ev["start_ms"] = (ev["start_idx"] / sr) * 1000.0
            ev["end_ms"] = (ev["end_idx"] / sr) * 1000.0
            ev["duration_ms"] = ((ev["end_idx"] - ev["start_idx"] + 1) / sr) * 1000.0

    return events


def normalize_events_by_baseline(
    events: Union[List[dict], "pd.DataFrame"],
    current_array: Union[Sequence[float], np.ndarray],
) -> Tuple[Union[List[dict], "pd.DataFrame"], np.ndarray]:
    """
    Normalize each event's current by the mean current of its preceding baseline segment.

    For each event dict (from annotate_events_with_baselines), computes the mean of
    current_array[baseline_start_idx : baseline_end_idx + 1] and divides the event's
    current values by that mean, yielding I/I0 ratios.

    Adds to each event dict:
      - 'baseline_mean'            : mean current of the baseline segment (float)
      - 'event_current'            : raw current values for the event (np.ndarray)
      - 'normalized_current'       : event_current / baseline_mean (np.ndarray)
      - 'normalized_mean_current'  : mean of normalized_current (float)

    Events with no baseline (baseline_start_idx is None) will have baseline_mean=NaN
    and normalized values filled with NaN.

    Args:
        events:        List of event dicts from annotate_events_with_baselines.
        current_array: 1D array of raw current values (same length as the level array).

    Returns:
        Tuple of:
          - The same events (list of dicts or DataFrame, matching input type), each
            augmented with the four new fields.
          - full_normalized_trace: np.ndarray of same length as current_array, with NaN
            everywhere except event segments, which are filled with their normalized values.
    """
    return_df = isinstance(events, pd.DataFrame)
    records: List[dict] = events.to_dict(orient="records") if return_df else list(events)
    arr = np.asarray(current_array, dtype=float)
    full_normalized_trace = np.full(arr.shape, np.nan, dtype=float)

    for ev in records:
        s, e = int(ev["start_idx"]), int(ev["end_idx"])
        event_current = arr[s : e + 1]

        bs = ev.get("baseline_start_idx")
        be = ev.get("baseline_end_idx")
        if bs is not None and be is not None and not (isinstance(bs, float) and np.isnan(bs)):
            baseline_mean = float(np.mean(arr[int(bs) : int(be) + 1]))
        else:
            baseline_mean = float("nan")

        normalized = event_current / baseline_mean

        ev["baseline_mean"] = baseline_mean
        ev["event_current"] = event_current
        ev["normalized_current"] = normalized
        ev["normalized_mean_current"] = float(np.nanmean(normalized))

        full_normalized_trace[s : e + 1] = normalized

    result = pd.DataFrame(records) if return_df else records
    return result, full_normalized_trace


def plot_event_scatter(
    events_df: "pd.DataFrame",
    xlim: Optional[Tuple[float, float]] = None,
    ylim: Optional[Tuple[float, float]] = (0, 1.2),
    log_x: bool = False,
    alpha: float = 0.5,
    s: float = 10,
    color: str = "steelblue",
) -> None:
    """
    Scatter plot of event duration_ms (x) vs normalized_mean_current (y).

    Args:
        events_df:  DataFrame with at least 'duration_ms' and 'normalized_mean_current'.
        xlim:       (min, max) for x-axis. Auto if None.
        ylim:       (min, max) for y-axis. Defaults to (0, 1.2).
        log_x:      If True, use log scale on x-axis.
        alpha:      Marker transparency.
        s:          Marker size.
        color:      Marker color.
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
    ax.set_ylabel("Normalized Current (I/I\u2080)")
    ax.set_title("Event Duration vs Normalized Current")
    plt.tight_layout()
    plt.show()


###########