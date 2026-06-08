"""Dataset wrapper feeding event waveforms to the VAE."""

import torch
from torch.utils.data import Dataset


class SignalDataset(Dataset):
    """PyTorch dataset over event waveforms stored in a DataFrame.

    Each row must provide a ``data_to_analyze`` field (a 1D sequence of current
    samples, typically zero-padded to a fixed length) and an ``identity`` label.

    Args:
        signals: DataFrame with ``data_to_analyze`` and ``identity`` columns.
        transform: Optional callable applied to each sample.
    """

    def __init__(self, signals, transform=None):
        self.signals = signals
        self.transform = transform

    def __len__(self):
        return len(self.signals)

    def __getitem__(self, idx):
        """Return ``(waveform_tensor[1, L], identity)`` for the given row index."""
        if torch.is_tensor(idx):
            idx = idx.tolist()

        data_to_analyze = torch.tensor(self.signals.iloc[idx]['data_to_analyze'], dtype=torch.float32)
        identity = self.signals.iloc[idx]['identity']
        # Add a channel dimension -> shape (1, L).
        data_to_analyze = data_to_analyze.unsqueeze(0)

        if self.transform:
            data_to_analyze = self.transform(data_to_analyze)

        return data_to_analyze, identity
