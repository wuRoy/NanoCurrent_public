"""Manual training loop for the plain-``nn`` VAE variant (:class:`VAE_nn`)."""

import torch
from torch import optim


def train_vae(model, dataloader, epochs=10, learning_rate=1e-3):
    """Train a :class:`~nanocurrent.learning.autoencoder.VAE_nn` in place.

    Uses Adam and the model's own ``vae_loss``. Seeds RNGs for reproducibility
    and moves the model/data to GPU when available.

    Args:
        model: A ``VAE_nn`` instance exposing ``vae_loss``.
        dataloader: Yields ``(data, label)`` batches; ``data`` has shape
            ``(batch, 1, L)``.
        epochs: Number of training epochs.
        learning_rate: Adam learning rate.
    """
    # Fix random seeds for reproducibility.
    torch.manual_seed(42)
    torch.cuda.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    model.train()
    for epoch in range(epochs):
        train_loss = 0
        for batch_idx, (data, _) in enumerate(dataloader):
            data = data.to(device)
            optimizer.zero_grad()
            recon_batch, mu, logvar = model(data)
            loss = model.vae_loss(recon_batch, data, mu, logvar)
            loss.backward()
            train_loss += loss.item()
            optimizer.step()

        print(f'Epoch {epoch + 1}, Loss: {train_loss / len(dataloader.dataset)}')
