"""Reading raw nanopore recordings from disk."""

from typing import Tuple

import numpy as np
import pyabf


def read_abf(abf_file: str) -> Tuple[np.ndarray, np.ndarray, float]:
    """Read an Axon Binary Format (ABF) recording.

    Args:
        abf_file: Path to the ``.abf`` file.

    Returns:
        Tuple of ``(current_pA, voltage_mV, sample_rate_hz)`` where

        - ``current_pA`` is the recorded ionic current trace (1D array, pA),
        - ``voltage_mV`` is the command voltage trace (1D array, mV),
        - ``sample_rate_hz`` is the sampling rate in Hz.
    """
    abf = pyabf.ABF(abf_file)
    current_pA = abf.sweepY
    voltage_mV = abf.sweepC
    sample_rate = abf.dataRate
    return current_pA, voltage_mV, sample_rate
