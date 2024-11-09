import torch
from torch.utils.data import Dataset
import pandas as pd

class SignalDataset(Dataset):
    def __init__(self, signals, transform=None):
        """
        Args:
            dataframe (pd.DataFrame): The DataFrame containing signal data.
            transform (callable, optional): Optional transform to be applied on a sample.
        """
        self.signals = signals
        self.transform = transform

    def __len__(self):
        return len(self.signals)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        # Extract data from the DataFrame for the given index

        data_to_analyze = torch.tensor(self.signals.iloc[idx]['data_to_analyze'], dtype=torch.float32)
        idendity = self.signals.iloc[idx]['identity']
        data_to_analyze = torch.tensor(data_to_analyze, dtype=torch.float32).unsqueeze(0)

        # Apply any optional transformations
        if self.transform:
            sample = self.transform(sample)

        return data_to_analyze, idendity
