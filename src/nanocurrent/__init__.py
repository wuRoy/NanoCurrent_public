"""NanoCurrent: nanopore ionic-current signal analysis.

Public API for the event-detection and dwell-time-kinetics workflow used in
``notebooks/C8_ald_analysis.ipynb``:

    from nanocurrent import (
        read_abf, bessel_filter, select_signal_by_time,
        assign_levels, annotate_events_with_baselines,
        normalize_events_by_baseline, generate_kinetic_report,
        plot_signal, plot_histogram, plot_event_scatter,
    )

The experimental variational-autoencoder code lives in ``nanocurrent.learning``
and is not part of this pipeline (requires the optional ``learning`` extras).
"""

from .io import read_abf
from .processing import (
    annotate_events_with_baselines,
    assign_levels,
    bessel_filter,
    normalize_events_by_baseline,
    select_signal_by_time,
    separate_level_events,
)
from .kinetics import exponential_pdf, fit_exponential, generate_kinetic_report
from .plotting import plot_event_scatter, plot_histogram, plot_signal

__version__ = "0.1.0"

__all__ = [
    "read_abf",
    "bessel_filter",
    "select_signal_by_time",
    "assign_levels",
    "separate_level_events",
    "annotate_events_with_baselines",
    "normalize_events_by_baseline",
    "exponential_pdf",
    "fit_exponential",
    "generate_kinetic_report",
    "plot_signal",
    "plot_histogram",
    "plot_event_scatter",
]
