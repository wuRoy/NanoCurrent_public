import numpy as np
from tqdm import tqdm
from utils import bessel_filter, combine_abfs, fit_gaussian, rolling_ball_filter, plot_time_distribution


def batch_processing(abfs: dict, filtering_freq=4000, threshold=175):

    current_pA, voltage_mV, time_ms, sample_rate = conbine_abfs(abfs)
    print(current_pA.shape)
        # if the voltage is lower than 0.5, set the current to 300
    for i in tqdm(range(time_ms.shape[0]), desc='filtering negative voltage'):
        if voltage_mV[i] < 0.5:
            current_pA[i] = 300

    # Apply a low-pass filter to the signal
    lowpass_filtered_signal = bessel_filter(current_pA, sample_rate, filtering_freq, 4)
    # Plot the histogram of the filtered signal
    plot_histogram(lowpass_filtered_signal, bins=2000, xlim=(-20, 250), ylim=(0, 3000000))
    # ask user to input the threshold if the threshold is not exist
    openpore_current = fit_gaussian(current_pA)
    residual_current_pA = current_pA/openpore_current
    print(f'The open pore current is {openpore_current}')
    # Perform a rolling ball operation to detect events
    boolean_sequence = rolling_ball_filter(lowpass_filtered_signal, cutoff=threshold, width=2)
    # Plot the distribution of the lengths of consecutive True values and their corresponding time intervals
    start_end_filtered = plot_time_distribution(boolean_sequence, time_ms)
    # Pick up the events
    events = pick_up_events(start_end_filtered, residual_current_pA)
    return events