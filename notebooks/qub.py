import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from IPython.display import display, Markdown

# --- 1. Define Helper Math Functions ---
def exponential_pdf(t, tau):
    """Normalized Exponential Probability Density Function: (1/tau) * exp(-t/tau)"""
    return (1/tau) * np.exp(-t/tau)

def fit_exponential(data):
    """
    Fits data to an exponential distribution to find Tau.
    Returns: (tau_fitted, tau_error)
    """
    # Create histogram data for fitting
    counts, bins = np.histogram(data, bins='auto', density=True)
    bin_centers = (bins[:-1] + bins[1:]) / 2
    
    # Initial guess: Mean of data
    p0 = [np.mean(data)]
    
    try:
        # Fit curve
        popt, pcov = curve_fit(exponential_pdf, bin_centers, counts, p0=p0)
        tau = popt[0]
        error = np.sqrt(np.diag(pcov))[0]
        return tau, error
    except RuntimeError:
        return np.mean(data), 0.0

# --- 2. Main Analysis Function ---
def generate_kinetic_report(df_off, df_on, col_name='dwell_time', concentration=None, time_unit='s'):
    """
    Takes two dataframes (OFF events and ON events) and generates a kinetic report.
    
    Parameters:
    - df_off: DataFrame containing dwell times for State 0 (Closed/OFF)
    - df_on:  DataFrame containing dwell times for State 1 (Open/ON)
    - col_name: The name of the column containing the duration data
    - concentration: (Float) Molar concentration of ligand (optional)
    """
    
    # Extract arrays
    t_off = df_off[col_name].dropna().values
    t_on = df_on[col_name].dropna().values
    
    # --- CALCULATIONS ---
    # 1. Mean Lifetime (Tau)
    # We use the Arithmetic Mean (MLE) for calculation, but Fit for visualization
    tau_off_mean = np.mean(t_off)
    tau_on_mean = np.mean(t_on)
    
    # 2. Rates (k = 1/tau)
    # k_on is derived from the OFF dwell times (rate of leaving OFF state)
    k_on_obs = 1 / tau_off_mean
    
    # k_off is derived from the ON dwell times (rate of leaving ON state)
    k_off = 1 / tau_on_mean
    
    # 3. Derived Constants
    if concentration:
        k_on_specific = k_on_obs / concentration # M^-1 s^-1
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

    # --- REPORT GENERATION ---
    
    # Create Summary DataFrame
    results_data = {
        "Metric": [
            "Count (N)", 
            f"Mean Dwell Time (Tau) [{time_unit}]", 
            f"Rate Constant (k) [{time_unit}^-1]",
            " "
        ],
        "State 0 (OFF)": [
            len(t_off), 
            f"{tau_off_mean:.4f}", 
            f"{k_on_obs:.4f} (This is k_on_obs)",
            " "
        ],
        "State 1 (ON)": [
            len(t_on), 
            f"{tau_on_mean:.4f}", 
            f"{k_off:.4f} (This is k_off)",
            " "
        ]
    }
    df_res = pd.DataFrame(results_data)
    
    # --- VISUALIZATION ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Two-State Dwell Time Analysis", fontsize=16)
    
    # Plot Function
    def plot_state(ax, data, tau, color, title):
        # Histogram
        n, bins, patches = ax.hist(data, bins=30, density=True, alpha=0.5, color=color, label='Raw Data')
        # Exponential Fit
        x_fit = np.linspace(0, max(bins), 100)
        y_fit = exponential_pdf(x_fit, tau)
        ax.plot(x_fit, y_fit, 'k--', linewidth=2, label=f'Exp Fit ($\\tau$={tau:.3f})')
        
        ax.set_title(title)
        ax.set_xlabel(f"Dwell Time ({time_unit})")
        ax.set_ylabel("Probability Density")
        ax.legend()
        ax.grid(True, alpha=0.3)

    # Calculate Fit for plotting (Independent of arithmetic mean used for calc)
    tau_off_fit, _ = fit_exponential(t_off)
    tau_on_fit, _ = fit_exponential(t_on)

    plot_state(axes[0], t_off, tau_off_fit, 'red', "State 0 (OFF) Dwell Times")
    plot_state(axes[1], t_on, tau_on_fit, 'green', "State 1 (ON) Dwell Times")
    
    # --- OUTPUT ---
    plt.tight_layout()
    plt.show()
    
    display(Markdown("### Kinetic Parameters Summary"))
    display(df_res)
    display(Markdown(f"**Final Calculated {metric_label}:** {metric_val}"))
    if concentration:
         display(Markdown(f"**{kon_label}:** {kon_val}"))