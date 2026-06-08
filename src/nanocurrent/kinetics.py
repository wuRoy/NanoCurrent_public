"""Dwell-time kinetics: fit event durations to exponential distributions.

A two-state (open/closed) nanopore sensor produces two families of dwell times:
the "OFF" times (baseline gaps between events) and the "ON" times (event
durations). Fitting each to a single exponential gives the mean lifetimes and,
from them, the rate constants and an equilibrium / dissociation constant.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from IPython.display import display, Markdown


def exponential_pdf(t, tau):
    """Normalized exponential PDF ``(1/tau) * exp(-t/tau)``."""
    return (1 / tau) * np.exp(-t / tau)


def fit_exponential(data):
    """Fit a 1D sample to an exponential distribution.

    Histograms the data (density-normalized) and fits :func:`exponential_pdf` to
    recover the time constant ``tau``. Falls back to the sample mean if the fit
    fails to converge.

    Args:
        data: 1D array of dwell times.

    Returns:
        Tuple ``(tau, tau_error)``. On fit failure, ``(mean(data), 0.0)``.
    """
    counts, bins = np.histogram(data, bins="auto", density=True)
    bin_centers = (bins[:-1] + bins[1:]) / 2

    # Initial guess: sample mean.
    p0 = [np.mean(data)]

    try:
        popt, pcov = curve_fit(exponential_pdf, bin_centers, counts, p0=p0)
        tau = popt[0]
        error = np.sqrt(np.diag(pcov))[0]
        return tau, error
    except RuntimeError:
        return np.mean(data), 0.0


def generate_kinetic_report(df_off, df_on, col_name="dwell_time", concentration=None, time_unit="s"):
    """Compute and display a two-state dwell-time kinetic report.

    From the OFF-state and ON-state dwell times this computes the mean lifetimes
    (tau), the rate constants (k = 1/tau), and a derived equilibrium constant
    (``K_eq``) or, when a ligand ``concentration`` is supplied, a dissociation
    constant (``Kd``). It renders histograms with exponential fits and a summary
    table (intended for use inside a Jupyter notebook).

    Args:
        df_off: DataFrame of State 0 (closed/OFF) dwell times.
        df_on: DataFrame of State 1 (open/ON) dwell times.
        col_name: Column holding the duration values in both frames.
        concentration: Optional ligand molar concentration. If given, ``k_on`` is
            made concentration-specific and ``Kd`` is reported instead of ``K_eq``.
        time_unit: Time unit label for the report (e.g. ``"s"``).

    Returns:
        None. Displays figures and a summary table as a side effect.
    """
    t_off = df_off[col_name].dropna().values
    t_on = df_on[col_name].dropna().values

    # Mean lifetimes (arithmetic mean = MLE for an exponential).
    tau_off_mean = np.mean(t_off)
    tau_on_mean = np.mean(t_on)

    # Rates (k = 1/tau): k_on derived from OFF times, k_off from ON times.
    k_on_obs = 1 / tau_off_mean
    k_off = 1 / tau_on_mean

    # Derived constants.
    if concentration:
        k_on_specific = k_on_obs / concentration  # M^-1 s^-1
        kd = k_off / k_on_specific
        metric_label = "Kd (Dissociation Const)"
        metric_val = f"{kd:.2e} M"
        kon_label = f"k_on (specific) [M^-1 {time_unit}^-1]"
        kon_val = f"{k_on_specific:.2e}"
    else:
        keq = k_on_obs / k_off
        metric_label = "K_eq (Equilibrium)"
        metric_val = f"{keq:.4f}"
        kon_label = f"k_on (observed) [{time_unit}^-1]"
        kon_val = f"{k_on_obs:.4f}"

    # Summary table.
    results_data = {
        "Metric": [
            "Count (N)",
            f"Mean Dwell Time (Tau) [{time_unit}]",
            f"Rate Constant (k) [{time_unit}^-1]",
            " ",
        ],
        "State 0 (OFF)": [
            len(t_off),
            f"{tau_off_mean:.4f}",
            f"{k_on_obs:.4f} (This is k_on_obs)",
            " ",
        ],
        "State 1 (ON)": [
            len(t_on),
            f"{tau_on_mean:.4f}",
            f"{k_off:.4f} (This is k_off)",
            " ",
        ],
    }
    df_res = pd.DataFrame(results_data)

    # Visualization.
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Two-State Dwell Time Analysis", fontsize=16)

    def plot_state(ax, data, tau, color, title):
        n, bins, patches = ax.hist(data, bins=30, density=True, alpha=0.5, color=color, label="Raw Data")
        x_fit = np.linspace(0, max(bins), 100)
        y_fit = exponential_pdf(x_fit, tau)
        ax.plot(x_fit, y_fit, "k--", linewidth=2, label=f"Exp Fit ($\\tau$={tau:.3f})")
        ax.set_title(title)
        ax.set_xlabel(f"Dwell Time ({time_unit})")
        ax.set_ylabel("Probability Density")
        ax.legend()
        ax.grid(True, alpha=0.3)

    # Fit taus for plotting (independent of the arithmetic mean used for k).
    tau_off_fit, _ = fit_exponential(t_off)
    tau_on_fit, _ = fit_exponential(t_on)

    plot_state(axes[0], t_off, tau_off_fit, "red", "State 0 (OFF) Dwell Times")
    plot_state(axes[1], t_on, tau_on_fit, "green", "State 1 (ON) Dwell Times")

    plt.tight_layout()
    plt.show()

    display(Markdown("### Kinetic Parameters Summary"))
    display(df_res)
    display(Markdown(f"**Final Calculated {metric_label}:** {metric_val}"))
    if concentration:
        display(Markdown(f"**{kon_label}:** {kon_val}"))
