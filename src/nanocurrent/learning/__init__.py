"""Experimental VAE models for unsupervised event-waveform embedding.

Optional module — requires the ``learning`` extras (``torch``,
``pytorch-lightning``). Not part of the C8 analysis pipeline. Imports are kept
lazy at the package boundary so importing :mod:`nanocurrent` never requires
torch; import the submodules directly when you need them::

    from nanocurrent.learning.autoencoder import VAE, VAE_nn
    from nanocurrent.learning.data import SignalDataset
    from nanocurrent.learning.train import train_vae
"""
