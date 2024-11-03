import scipy.signal as signal
import numpy as np
import matplotlib.pyplot as plt
import pyabf
from sklearn.mixture import GaussianMixture
import pandas as pd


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

def plot_histogram(data, bins=1000, xlim=(-20, 250), ylim=(0, 10000000)):
    plt.hist(data, bins=bins)
    plt.xlabel("Clamp Current (pA)")
    plt.ylabel('Count')
    plt.xlim(xlim)
    plt.ylim(ylim)
    plt.title("Histogram")
    plt.show()

def conbine_abfs(abf_files):
    all_current_pA = []
    all_voltage_mV = []
    for abf_file in abf_files:
        abf = pyabf.ABF(abf_file)
        current_pA = abf.sweepY
        volt_mV = abf.sweepC
        all_current_pA.extend(current_pA)
        all_voltage_mV.extend(volt_mV)
    all_current_pA = np.array(all_current_pA)
    all_voltage_mV = np.array(all_voltage_mV)
    all_time_ms = np.arange(all_current_pA.shape[0]) * (1/abf.dataRate*1000)
    return all_current_pA, all_voltage_mV, all_time_ms, abf.dataRate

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
    print(means)
    print(gmm.covariances_)
    return means.max()

def pick_up_events(start_end_filtered, unfiltered_signal):
    # create a pandas dataframe contains start,end, average current, RMSD, and the raw data as the column name
    data = []
    for i in range(start_end_filtered.shape[0]):
        start_idx = int(start_end_filtered[i,0])
        end_idx = int(start_end_filtered[i,1])
        length = start_end_filtered[i,2]
        interval = end_idx - start_idx
        start_point = start_idx-int(0.2*interval)
        end_point = end_idx+int(0.2*interval)
        signal_to_show = unfiltered_signal[start_point:end_point]
        signal_to_analyze = unfiltered_signal[start_idx:end_idx]
        if_bi_level = bi_level_detector(signal_to_analyze)
        data.append([start_idx, end_idx, length, np.mean(signal_to_analyze), np.std(signal_to_analyze), signal_to_show, signal_to_analyze, if_bi_level])
    df = pd.DataFrame(data, columns=['start_idx','end_idx','length','mean','std','data_to_show','data_to_analyze','if_bi_level'])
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


