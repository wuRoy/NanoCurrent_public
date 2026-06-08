"""Signal processing: filtering, level assignment, and event detection.

The analysis pipeline operates on a 1D ionic-current trace:

1. :func:`bessel_filter` low-pass filters the raw current.
2. :func:`assign_levels` discretises each sample to the nearest current level
   (the baseline/open-pore level is assigned index 0).
3. :func:`annotate_events_with_baselines` groups contiguous non-baseline samples
   into blockage *events* and measures the baseline gap preceding each one.
4. :func:`normalize_events_by_baseline` divides each event's current by its
   preceding baseline mean to give an ``I/I0`` ratio.

:func:`select_signal_by_time` is a convenience for slicing a trace by time.
"""

from typing import List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import scipy.signal as signal


def bessel_filter(
    signal_data: np.ndarray,
    sample_rate: int,
    cutoff_freq: float,
    filter_order: int = 4,
) -> np.ndarray:
    """Apply a zero-phase low-pass Bessel filter to a signal.

    Uses second-order sections with ``norm="mag"`` so the cutoff frequency is the
    -3 dB point, and :func:`scipy.signal.sosfiltfilt` for zero phase distortion.

    Args:
        signal_data: 1D current trace.
        sample_rate: Sampling rate in Hz.
        cutoff_freq: -3 dB cutoff frequency in Hz. Must be in ``(0, sample_rate/2)``.
        filter_order: Bessel filter order.

    Returns:
        The filtered signal as a float64 array of the same length.

    Raises:
        ValueError: If ``signal_data`` contains NaN/Inf, or ``cutoff_freq`` is
            outside ``(0, sample_rate/2)``.
    """
    x = np.asarray(signal_data, dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError("signal_data contains NaN/Inf.")
    if not (0 < cutoff_freq < 0.5 * sample_rate):
        raise ValueError(f"cutoff_freq must be in (0, {0.5 * sample_rate}) Hz.")

    sos = signal.bessel(
        filter_order,
        cutoff_freq,
        btype="low",
        analog=False,
        output="sos",
        norm="mag",
        fs=sample_rate,
    )
    return signal.sosfiltfilt(sos, x)


def select_signal_by_time(
    signal: np.ndarray,
    start_time: float,
    end_time: float,
    sample_rate: float,
    time_unit: str = "ms",
) -> Tuple[np.ndarray, int, int]:
    """Return the signal segment between ``start_time`` and ``end_time``.

    Args:
        signal: 1D array.
        start_time: Start time (in ``time_unit``).
        end_time: End time (in ``time_unit``).
        sample_rate: Sampling frequency in Hz.
        time_unit: ``"ms"`` or ``"s"`` for the provided times.

    Returns:
        Tuple of ``(segment, start_idx, end_idx)`` with inclusive indices.

    Notes:
        - Indices are clipped to valid bounds ``[0, len(signal) - 1]``.
        - If ``start_time > end_time`` the two are swapped.

    Raises:
        ValueError: If ``time_unit`` is not ``"ms"``/``"s"`` or ``sample_rate <= 0``.
    """
    if time_unit not in ("ms", "s"):
        raise ValueError("time_unit must be 'ms' or 's'")
    if sample_rate <= 0:
        raise ValueError("sample_rate must be > 0")

    sr = float(sample_rate)
    t0 = float(start_time)
    t1 = float(end_time)
    if time_unit == "ms":
        t0 /= 1000.0
        t1 /= 1000.0
    if t0 > t1:
        t0, t1 = t1, t0

    start_idx = int(np.floor(t0 * sr))
    end_idx = int(np.floor(t1 * sr))
    n = len(signal)

    start_idx = max(0, min(start_idx, n - 1))
    end_idx = max(0, min(end_idx, n - 1))
    if end_idx < start_idx:
        end_idx = start_idx

    segment = signal[start_idx:end_idx + 1]
    return segment, start_idx, end_idx


def assign_levels(
    data: Union[Sequence[float], np.ndarray],
    levels: Sequence[float],
) -> np.ndarray:
    """Assign each data point to the index of the nearest level.

    Typically the level centres are read off a current histogram (e.g. the
    open-pore baseline plus one or more blockage levels). Whichever level is
    listed first becomes index 0; place the baseline current first so it maps to
    the ``baseline_value=0`` used by the event-detection functions.

    Args:
        data: 1D array of values to classify.
        levels: Level centres (e.g. histogram peak means).

    Returns:
        Integer array, same length as ``data``, of nearest-level indices in
        ``[0, len(levels) - 1]``.

    Raises:
        ValueError: If ``levels`` is empty.
    """
    x = np.asarray(data, dtype=np.float64).ravel()
    lv = np.asarray(levels, dtype=np.float64).ravel()
    if lv.size == 0:
        raise ValueError("levels must be non-empty")

    # Absolute distance to each level for all points: shape (n_points, n_levels)
    dists = np.abs(x[:, None] - lv[None, :])
    return np.argmin(dists, axis=1)


def separate_level_events(
    level_array: Union[Sequence[int], np.ndarray],
    baseline_value: int = 0,
) -> Tuple[List[List[int]], List[List[int]]]:
    """Split contiguous non-baseline spans into single- vs multi-level events.

    An *event* is a maximal contiguous run of samples whose level index differs
    from ``baseline_value``.

    Args:
        level_array: Integer level indices (e.g. output of :func:`assign_levels`).
        baseline_value: Level index treated as the baseline/open-pore state.

    Returns:
        Tuple ``(single_level_events, multi_level_events)`` where

        - each single-level event is ``[start_idx, end_idx, level]`` (one level
          inside the span),
        - each multi-level event is ``[start_idx, end_idx, level1, level2, ...]``
          (>= 2 distinct levels), with end indices inclusive.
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
    """Detect events and measure the baseline gap immediately preceding each.

    Wraps :func:`separate_level_events` and, for every event, counts the run of
    consecutive baseline samples directly before it (the "off" dwell). If
    ``sample_rate`` is given, timings are also reported in milliseconds.

    Args:
        level_array: Integer level indices (e.g. output of :func:`assign_levels`).
        baseline_value: Level index treated as the baseline/open-pore state.
        sample_rate: Sampling rate in Hz. If provided, ``*_ms`` fields are added.

    Returns:
        A list of event dicts, sorted by ``start_idx``, each with:

        - ``start_idx``, ``end_idx``: inclusive sample bounds of the event,
        - ``levels``: list of level indices in the event,
        - ``kind``: ``"single"`` or ``"multi"``,
        - ``baseline_samples``: number of baseline samples preceding the event,
        - ``baseline_start_idx``, ``baseline_end_idx``: bounds of that baseline
          gap (``None`` if there is no preceding baseline),
        - and, when ``sample_rate`` is given, ``baseline_ms``, ``start_ms``,
          ``end_ms`` and ``duration_ms``.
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
        # Count the run of baseline samples just before the event.
        i = ev["start_idx"] - 1
        cnt = 0
        while i >= 0 and arr[i] == baseline_value:
            cnt += 1
            i -= 1
        ev["baseline_samples"] = cnt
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
    events: Union[List[dict], pd.DataFrame],
    current_array: Union[Sequence[float], np.ndarray],
) -> Tuple[Union[List[dict], pd.DataFrame], np.ndarray]:
    """Normalize each event's current by its preceding baseline mean (``I/I0``).

    For each event (from :func:`annotate_events_with_baselines`), computes the
    mean current over its baseline gap and divides the event's current values by
    that mean.

    Args:
        events: Event records (list of dicts or a DataFrame of them).
        current_array: 1D raw current trace, same length as the level array used
            to produce ``events``.

    Returns:
        Tuple ``(events, full_normalized_trace)`` where ``events`` matches the
        input type and gains four fields per event:

        - ``baseline_mean``: mean current of the baseline gap (NaN if none),
        - ``event_current``: raw current values of the event (array),
        - ``normalized_current``: ``event_current / baseline_mean`` (array),
        - ``normalized_mean_current``: mean of ``normalized_current`` (float);

        and ``full_normalized_trace`` is an array the length of ``current_array``,
        NaN everywhere except at event samples, which hold their normalized values.
    """
    return_df = isinstance(events, pd.DataFrame)
    records: List[dict] = events.to_dict(orient="records") if return_df else list(events)
    arr = np.asarray(current_array, dtype=float)
    full_normalized_trace = np.full(arr.shape, np.nan, dtype=float)

    for ev in records:
        s, e = int(ev["start_idx"]), int(ev["end_idx"])
        event_current = arr[s:e + 1]

        bs = ev.get("baseline_start_idx")
        be = ev.get("baseline_end_idx")
        if bs is not None and be is not None and not (isinstance(bs, float) and np.isnan(bs)):
            baseline_mean = float(np.mean(arr[int(bs):int(be) + 1]))
        else:
            baseline_mean = float("nan")

        normalized = event_current / baseline_mean

        ev["baseline_mean"] = baseline_mean
        ev["event_current"] = event_current
        ev["normalized_current"] = normalized
        ev["normalized_mean_current"] = float(np.nanmean(normalized))

        full_normalized_trace[s:e + 1] = normalized

    result = pd.DataFrame(records) if return_df else records
    return result, full_normalized_trace
