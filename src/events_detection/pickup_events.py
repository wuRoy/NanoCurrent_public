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
from scipy.ndimage import gaussian_filter1d
import pandas as pd

def pick_paddling(df: pd.DataFrame, denoise = False, sampling_rate=50000, lower_cutoff=2, upper_cutoff=40):
    """
    Extract features from the given DataFrame.

    Parameters:
    df (pd.DataFrame): The input DataFrame.
    lower_cutoff (float): The lower cutoff value for the length of events.
    upper_cutoff (float): The upper cutoff value for the length of events.

    Returns:
    pd.DataFrame: The DataFrame with extracted features.
    """
    # Filter the DataFrame based on the length of the events
    df = df[(df['length'] > lower_cutoff) & (df['length'] < upper_cutoff)]
    
    # Extract the data to analyze without the index
    data_to_analyze = df['data_to_analyze'].to_list()
    
    # apply gaussian filter to the data
    if denoise:
        for i in range(len(data_to_analyze)):
            data_to_analyze[i] = gaussian_filter1d(data_to_analyze[i], sigma=1)
    # paddle 0 to the data to make them the same length
    data_to_analyze = [np.pad(data, (0, int((sampling_rate/1000)*upper_cutoff)-len(data)), 'constant', constant_values=1) for data in data_to_analyze]

    df['data_to_analyze'] = data_to_analyze

    return df

def batch_processing(abfs: dict, filtering_freq=4000, threshold=175, return_filtered_signal=False):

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
    filtered_residue = bessel_filter(residual_current_pA, extracted_data['sampling_rate'], 4000)
    # Plot the distribution of the lengths of consecutive True values and their corresponding time intervals
    start_end_filtered = summarize_time_distribution(boolean_sequence, extracted_data['time_ms'])
    # Summarize the events as a dataframe
    if return_filtered_signal:
        events = pick_up_events(start_end_filtered, filtered_residue, extracted_data['identities'])
    else:
        events = pick_up_events(start_end_filtered, residual_current_pA, extracted_data['identities'])
    # todo: change the way to calculate the open pore current
    return events