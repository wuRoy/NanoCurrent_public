import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt

class Autoencoder(nn.Module):
    def __init__(self):
        super(Autoencoder, self).__init__()
        # Encoder
        self.encoder = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(2, padding=1),
            nn.Conv1d(32, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(2, padding=1)
        )

        # Decoder
        self.decoder = nn.Sequential(
            nn.Conv1d(16, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Upsample(scale_factor=2),
            nn.Conv1d(16, 32, kernel_size=3, padding=0),
            nn.ReLU(),
            nn.Upsample(scale_factor=2),
            nn.Conv1d(32, 1, kernel_size=3, padding=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        x = self.encoder(x)

        x = self.decoder(x)

        return x


# Define the VAE architecture
class VAE(nn.Module):
    def __init__(self, input_dim, latent_dim):
        super(VAE, self).__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(2, padding=1),
            nn.Conv1d(64, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(2, padding=1)
        )
        self.fc_mu = nn.Linear(16 * (input_dim // 4 + 1), latent_dim)
        self.fc_logvar = nn.Linear(16 * (input_dim // 4 + 1), latent_dim)
        self.fc_decode = nn.Linear(latent_dim, 16 * (input_dim // 4 + 1))
        self.decoder = nn.Sequential(
            nn.Conv1d(16, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Upsample(scale_factor=2),
            nn.Conv1d(16, 64, kernel_size=3, padding=0),
            nn.ReLU(),
            nn.Upsample(scale_factor=2),
            nn.Conv1d(64, 1, kernel_size=3, padding=1),
            nn.Sigmoid()
        )

    def encode(self, x):
        h = self.encoder(x)
        h = h.view(h.size(0), -1)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        h = self.fc_decode(z)
        h = h.view(h.size(0), 16, -1)
        return self.decoder(h)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar

# Define the loss function
def vae_loss(recon_x, x, mu, logvar):
    BCE = nn.functional.mse_loss(recon_x, x, reduction='sum')
    KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return BCE + KLD

# Prepare the data for PyTorch
training_data = training_data.reshape((training_data.shape[0], 1, training_data.shape[1]))
training_tensor = torch.tensor(training_data, dtype=torch.float32)
dataset = TensorDataset(training_tensor, training_tensor)
dataloader = DataLoader(dataset, batch_size=32, shuffle=True)

# Initialize the model, loss function, and optimizer
input_dim = training_data.shape[2]
latent_dim = 10
model = VAE(input_dim, latent_dim)
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Training loop
num_epochs = 150
for epoch in range(num_epochs):
    model.train()
    train_loss = 0
    for data in dataloader:
        inputs, _ = data
        optimizer.zero_grad()
        recon_batch, mu, logvar = model(inputs)
        loss = vae_loss(recon_batch, inputs, mu, logvar)
        loss.backward()
        train_loss += loss.item()
        optimizer.step()
    print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {train_loss / len(dataloader.dataset):.4f}')

# Save the trained model
torch.save(model.state_dict(), '1dcnn_vae.pth')

# Example usage: Reconstructing a signal
model.eval()
with torch.no_grad():
    reconstructed_signal, _, _ = model(training_tensor)
reconstructed_signal = reconstructed_signal.numpy()