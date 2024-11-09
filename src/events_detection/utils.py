import scipy.signal as signal
import numpy as np
import matplotlib.pyplot as plt
import pyabf
from sklearn.mixture import GaussianMixture
import pandas as pd
from tqdm import tqdm
import plotly.graph_objects as go

def binary_filter(data, cutoff, width):
    """
    Perform a rolling ball operation on the data to pick out the events
    
    Parameters:
    data (list or np.array): The input data.
    cutoff (float): The cutoff value.
    width (int): The width of the rolling window.
    
    Returns:
    list: A list of boolean values indicating whether all values within the window are below the cutoff.
    """
    data = np.array(data)
    result = []
    n = data.shape[0]
    
    # Iterate over the data with a sliding window
    for i in tqdm(range(n), desc="Processing"):
        # Define the window range
        start = i
        end = min(i + width, n)
        
        # Check if all values in the window are below the cutoff
        if np.all(data[start:end] < cutoff):
            result.append(True)
        else:
            result.append(False)
    
    # Pad the end with False values if necessary
    if len(result) < n:
        result.extend([False] * (n - len(result)))
    
    return np.array(result)


def bessel_filter(signal_data, sample_rate, cutoff_freq, filter_order=8):
    """
    Apply a Bessel filter to the given signal data.

    Parameters:
    signal_data (np.array): The input signal data to be filtered.
    sample_rate (float): The sample rate of the signal in Hz.
    cutoff_freq (float): The cutoff frequency of the filter in Hz.
    filter_order (int): The order of the Bessel filter.

    Returns:
    np.array: The filtered signal.
    """
    # Design Bessel filter
    b, a = signal.bessel(filter_order, cutoff_freq / (0.5 * sample_rate), btype='low', analog=False)
    
    # Apply the filter
    filtered_signal = signal.filtfilt(b, a, signal_data)
    
    return filtered_signal

def plot_histogram(
        data,
        bins=1000,
        xlim=(-20, 250),
        ylim=(0, 10000000),
        xlabel = 'Clamp Current (pA)',
        ylabel = 'Count',
        title="Histogram"):
    plt.hist(data, bins=bins)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.xlim(xlim)
    plt.ylim(ylim)
    plt.title(title)
    plt.show()

def conbine_abfs(abf_files_dict:dict):
    '''
        take the dictionary of abf files and return the combined current, voltage and time and labels
        return the combined data as a dictionary
    '''

    all_current_pA = []
    all_voltage_mV = []
    all_identities = []
    for abf_files in abf_files_dict:
        print(abf_files)
        for abf_file in abf_files_dict[abf_files]:
            print(f"Loading: {abf_file}")
            abf = pyabf.ABF(abf_file)
            current_pA = abf.sweepY
            volt_mV = abf.sweepC
            identity = np.array(abf_files)
            # label the identity of the data
            identity = np.repeat(identity, current_pA.shape[0])
            all_current_pA.extend(current_pA)
            all_voltage_mV.extend(volt_mV)
            all_identities.extend(identity)
    all_current_pA = np.array(all_current_pA)
    all_voltage_mV = np.array(all_voltage_mV)
    all_time_ms = np.arange(all_current_pA.shape[0]) * (1/abf.dataRate*1000)
    all_identities = np.array(all_identities)
    extracted_data = {
        'current_pA':all_current_pA,
        'voltage_mV':all_voltage_mV,
        'time_ms':all_time_ms,
        'identities':all_identities,
        'sampling_rate':abf.dataRate
    }
    return extracted_data


def fit_gaussian(data, n_components=1,filter=True,xlim=(-20, 250)):
    # keep the data between 150 to 250
    if filter:
        data = data[data < 240]
        data = data[data > 160]
    gmm = GaussianMixture(n_components=n_components)
    gmm.fit(data.reshape(-1, 1))
    # Create a histogram of the data
    plt.figure(figsize=(10, 6))
    count, bins, ignored = plt.hist(data, bins=81, density=True, alpha=0.6, color='g')

    # Create a Gaussian Mixture Model fit line
    x = np.linspace(min(data), max(data), 10000)
    logprob = gmm.score_samples(x.reshape(-1, 1))
    pdf = np.exp(logprob)
    plt.plot(x, pdf, 'k', linewidth=2)
    #plt.figure(figsize=(10, 6))
    # Customize the plot
    plt.title('Histogram of Lowpass Data with Gaussian Mixture Model Fit')
    plt.xlabel('Value')
    plt.ylabel('Density')
    plt.xlim(xlim)
    #plt.ylim(0, 0.5)
    # Show the plot
    plt.show()
    means = gmm.means_
    # remove means with value higher than 250
    means = means[means < 250]
    #print(means)
    #print(gmm.covariances_)
    return means.max()

def counting_event_time(boolean_sequence, time_array):
    """
    Calculate the distribution of the lengths of consecutive True values and their corresponding time intervals.
    
    Parameters:
    boolean_array (np.array): An array of boolean values.
    time_array (np.array): An array of time values corresponding to the boolean array.
    
    Returns:
    list: A list of lengths of consecutive True values.
    list: A list of time intervals corresponding to the lengths.
    """
    start_end_times = []
    time_intervals = []
    is_previous_true = False
    
    for i in range(boolean_sequence.shape[0]):
        if boolean_sequence[i] and (not is_previous_true):
            # Start a new event
            start_time = time_array[i]
            start_idx = i
            is_previous_true = True
            continue
        if (not boolean_sequence[i]) and is_previous_true:
            # End the current event
            end_time = time_array[i]
            end_idx = i 
            time_intervals.append(end_time - start_time)
            start_end_times.append((start_idx, end_idx,end_time - start_time))
            is_previous_true = False
        

    return start_end_times, time_intervals

def summarize_time_distribution(boolean_array, time_array, lower_cutoff = 1, top_percentile = 0.95):
    """
    Plot the distribution of the lengths of consecutive True values and their corresponding time intervals.
    
    Parameters:
    boolean_array (np.array): An array of boolean values.
    time_array (np.array): An array of time values corresponding to the boolean array.
    """
    start_end, time_intervals = counting_event_time(boolean_array, time_array)
    time_intervals = np.array(time_intervals)
    
    # Print the number of events
    print('The number of events (including spikes) is:', time_intervals.shape[0])  
    time_intervals = time_intervals[time_intervals > lower_cutoff]
    # rank the time intervals and find the 95% percentile
    time_intervals = np.sort(time_intervals)
    print(f'The {top_percentile}% percentile of the time intervals is {time_intervals[int(time_intervals.shape[0]*top_percentile)].round(2)} ms')
    upper_cutoff = time_intervals[int(time_intervals.shape[0]*top_percentile)].round(2)
    # Remove values that are too large

    time_intervals = time_intervals[time_intervals < upper_cutoff]
    print(f'The number of events more than {lower_cutoff} ms and lower than {upper_cutoff} ms is:', time_intervals.shape[0])
    log_time_intervals = np.log10(time_intervals)

    # Create a Plotly figure
    fig = go.Figure()
    
    # Add the histogram plot for time intervals
    fig.add_trace(go.Histogram(x=time_intervals, nbinsx=500, name='Histogram'))

    # Update layout to set background to white, set axis titles, and add a title
    fig.update_layout(
        title="Duration Distribution of Events after Filtering",
        xaxis_title="t (ms)",
        yaxis_title="Count"
    )
    
    # Show the plot
    fig.show()
    start_end = np.array(start_end, dtype=np.float64)
    return start_end


def pick_up_events(start_end_filtered, unfiltered_signal, identities):
    # create a pandas dataframe contains start,end, average current, RMSD, and the raw data as the column name
    data = []
    for i in range(start_end_filtered.shape[0]):
        start_idx = int(start_end_filtered[i,0])
        end_idx = int(start_end_filtered[i,1])
        length = start_end_filtered[i,2]
        interval = end_idx - start_idx
        start_point = start_idx-int(0.2*interval)
        end_point = end_idx+int(0.2*interval)
        idendity = identities[start_idx+10]
        signal_to_show = unfiltered_signal[start_point:end_point]
        signal_to_analyze = unfiltered_signal[start_idx:end_idx]
        if_bi_level = bi_level_detector(signal_to_analyze)
        data.append([start_idx, end_idx, length, np.mean(signal_to_analyze), np.std(signal_to_analyze), signal_to_show, signal_to_analyze, if_bi_level, idendity])
    df = pd.DataFrame(data, columns=['start_idx','end_idx','length','mean','std','data_to_show','data_to_analyze','if_bi_level','identity'])
    return df

def bi_level_detector(data, threshold=5):
    """
    Check if the values in the array keep dropping or increasing for x elements.
    
    Parameters:
    data (list or np.array): The input data.
    x (int): The number of elements to check for a continuous increase or decrease.
    
    Returns:
    bool: True if there is a sequence of x elements that are either strictly increasing or strictly decreasing, False otherwise.
    """
    data = np.array(data)
    n = data.shape[0]
    slope_count = 0
    for i in range(n - threshold + 1):
        window = data[i:i + threshold]
        if np.all(np.diff(window) > 0) or np.all(np.diff(window) < 0):
            slope_count += 1
    if slope_count > 2:        
        return True
    else:
        return False


