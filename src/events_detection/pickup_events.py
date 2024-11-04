import numpy as np
from tqdm import tqdm
from events_detection.utils import (
    bessel_filter, 
    conbine_abfs, 
    fit_gaussian, 
    binary_filter, 
    summarize_time_distribution, 
    pick_up_events, 
    plot_histogram
    )


def batch_processing(abfs: dict, filtering_freq=4000, threshold=175):

    extracted_data = conbine_abfs(abfs)
    print(extracted_data['current_pA'].shape)
        # if the voltage is lower than 0.5, set the current to 300
    for i in tqdm(range(extracted_data['time_ms'].shape[0]), desc='filtering negative voltage'):
        if extracted_data['voltage_mV'][i] < 0.5:
            extracted_data['current_pA'][i] = 300

    # Apply a low-pass filter to the signal
    lowpass_filtered_signal = bessel_filter(
        extracted_data['current_pA'],
        extracted_data['sampling_rate'],
        filtering_freq
        )
    # Plot the histogram of the filtered signal
    plot_histogram(
        lowpass_filtered_signal,
        bins=2000,
        xlim=(-20, 250),
        ylim=(0, 3000000)
        )
    
    # get the open pore current and normalize the current
    openpore_current = fit_gaussian(extracted_data['current_pA'])
    residual_current_pA = extracted_data['current_pA']/openpore_current
    print(f'The open pore current is {openpore_current}')
    # Pick up the datapoints that are below the threshold
    boolean_sequence = binary_filter(lowpass_filtered_signal, cutoff=threshold, width=2)
    # Plot the distribution of the lengths of consecutive True values and their corresponding time intervals
    start_end_filtered = summarize_time_distribution(boolean_sequence, extracted_data['time_ms'])
    # Summarize the events as a dataframe
    events = pick_up_events(start_end_filtered, residual_current_pA)
    return events